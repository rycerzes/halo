"""Reverse relay between a remote sandbox and the node that runs the episode's broker.

The sandbox (a Modal Sandbox, outbound network blocked) cannot reach the node, but the node can reach the sandbox
through one inbound port (a Modal encrypted tunnel). So the node dials in and keeps a few idle connections parked
there; when a client in the sandbox connects to 127.0.0.1:<port>, the sandbox side hands it one parked connection,
names the route in a one-line header, and from then on both sides only copy bytes. Standard library only: the
sandbox side runs on the sandbox's interpreter.

Sandbox side:  python3 relay.py serve <listen port> <token file> [--ready=<file>] <route port>...
               (the ready file appears once the relay listens and the node has parked its first connection)
Node side:     Dialer(host, port, token, {route port: target}) where a target is a Unix socket path or host:port.
"""

import asyncio
import contextlib
import hmac
import ssl
import sys
from pathlib import Path

HELLO = b"PBRELAY "
"""A dialer's first line: HELLO + token. The sandbox side drops any connection that does not send it."""
PARK_TIMEOUT = 60.0
"""How long a sandbox client waits for a parked connection before it is closed."""


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def _splice(a: tuple, b: tuple) -> None:
    await asyncio.gather(_pipe(a[0], b[1]), _pipe(b[0], a[1]))


class SandboxSide:
    """Parks the node's connections and hands one to each local client, prefixed with the client's route."""

    def __init__(self, token: bytes, ready_file: str | None = None):
        self.token = token
        self.ready_file = ready_file
        self.parked: asyncio.Queue = asyncio.Queue()

    async def on_dial(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), 30)
        except (TimeoutError, ConnectionError):
            writer.close()
            return
        if not (line.startswith(HELLO) and hmac.compare_digest(line[len(HELLO) :].strip(), self.token)):
            writer.close()
            return
        await self.parked.put((reader, writer))
        if self.ready_file is not None:  # listening, and a connection is waiting: a client can now be served
            Path(self.ready_file).touch()
            self.ready_file = None

    async def _take(self) -> tuple | None:
        """The next parked connection that is still open, or None after PARK_TIMEOUT."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PARK_TIMEOUT
        while (left := deadline - loop.time()) > 0:
            try:
                reader, writer = await asyncio.wait_for(self.parked.get(), left)
            except TimeoutError:
                return None
            if not (reader.at_eof() or writer.is_closing()):
                return reader, writer
        return None

    def on_client(self, route: int):
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            node = await self._take()
            if node is None:
                writer.close()
                return
            node[1].write(f"{route}\n".encode())
            await _splice((reader, writer), node)

        return handle


async def serve_sandbox(listen_port: int, token: bytes, routes: list[int], ready_file: str | None = None) -> None:
    side = SandboxSide(token, ready_file)
    servers = [await asyncio.start_server(side.on_dial, "0.0.0.0", listen_port)]
    servers += [await asyncio.start_server(side.on_client(port), "127.0.0.1", port) for port in routes]
    await asyncio.gather(*(server.serve_forever() for server in servers))


async def _open_target(target: str) -> tuple:
    if target.startswith("/"):
        return await asyncio.open_unix_connection(target)
    host, _, port = target.rpartition(":")
    return await asyncio.open_connection(host, int(port))


class Dialer:
    """Node side: keeps `idle` connections parked in the sandbox; each one, once handed a route, opens that route's
    target and copies bytes until either end closes. Run `run()` as a task; cancel it to stop."""

    def __init__(self, host: str, port: int, token: bytes, routes: dict[int, str], idle: int = 8, tls: bool = True):
        self.host, self.port, self.token, self.routes, self.idle, self.tls = host, port, token, routes, idle, tls
        self.connections = 0
        self.failures = 0

    async def _one(self, ready: asyncio.Semaphore) -> None:
        context = ssl.create_default_context() if self.tls else None
        try:
            reader, writer = await asyncio.open_connection(
                self.host, self.port, ssl=context, server_hostname=self.host if self.tls else None
            )
            writer.write(HELLO + self.token + b"\n")
            await writer.drain()
            line = await reader.readline()
        except (OSError, ssl.SSLError):
            self.failures += 1
            await asyncio.sleep(1)
            ready.release()
            return
        ready.release()  # this connection is used (or dead): let the pool open a replacement
        if not line:
            await asyncio.sleep(0.2)  # closed while parked (refused token, tunnel timeout): don't spin
            return
        self.connections += 1
        target = self.routes.get(int(line))
        if target is None:
            writer.close()
            return
        try:
            upstream = await _open_target(target)
        except OSError:
            writer.close()
            return
        await _splice((reader, writer), upstream)

    async def run(self) -> None:
        ready = asyncio.Semaphore(self.idle)
        tasks: set[asyncio.Task] = set()
        try:
            while True:
                await ready.acquire()
                task = asyncio.create_task(self._one(ready))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        finally:
            for task in tasks:
                task.cancel()


if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:
    port, token_file, *rest = sys.argv[2:]
    ready = next((a.split("=", 1)[1] for a in rest if a.startswith("--ready=")), None)
    route_ports = [int(a) for a in rest if not a.startswith("--")]
    asyncio.run(serve_sandbox(int(port), Path(token_file).read_bytes().strip(), route_ports, ready))
