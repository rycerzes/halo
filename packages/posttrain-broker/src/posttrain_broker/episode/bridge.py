"""Forward TCP ports on 127.0.0.1 to Unix sockets: `python3 bridge.py 18610=/run/pb/tuft.sock ...`.

The sandbox has no network of its own (bwrap --unshare-net), so the agent's clients reach TuFT and the broker
through sockets bound into it; this process makes them reachable at the URLs the clients expect. Standard library
only, because it runs on the sandbox's interpreter.
"""

import asyncio
import sys


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


def _handler(socket_path: str):
    async def handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        try:
            upstream_reader, upstream_writer = await asyncio.open_unix_connection(socket_path)
        except OSError:
            client_writer.close()
            return
        await asyncio.gather(_pipe(client_reader, upstream_writer), _pipe(upstream_reader, client_writer))

    return handle


async def serve(routes: dict[int, str], host: str = "127.0.0.1") -> list[asyncio.Server]:
    """Start one listener per `port -> socket path` route and return the servers."""
    return [await asyncio.start_server(_handler(path), host, port) for port, path in routes.items()]


def parse_routes(args: list[str]) -> dict[int, str]:
    routes = {}
    for arg in args:
        port, _, path = arg.partition("=")
        routes[int(port)] = path
    return routes


async def _main(routes: dict[int, str]) -> None:
    servers = await serve(routes)
    await asyncio.gather(*(server.serve_forever() for server in servers))


if __name__ == "__main__":
    asyncio.run(_main(parse_routes(sys.argv[1:])))
