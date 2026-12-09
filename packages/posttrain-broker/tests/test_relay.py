import asyncio
import socket

from posttrain_broker.episode import relay


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_ready_file_appears_only_once_a_connection_is_parked_and_a_client_then_reaches_the_node(tmp_path):
    async def scenario() -> tuple[bool, bool, bytes]:
        async def echo(reader, writer):
            writer.write(b"node:" + await reader.readline())
            await writer.drain()
            writer.close()

        node_server = await asyncio.start_server(echo, "127.0.0.1", 0)
        node_port = node_server.sockets[0].getsockname()[1]
        listen, route = free_port(), free_port()
        ready = tmp_path / "relay-ready"
        sandbox = asyncio.create_task(relay.serve_sandbox(listen, b"tok", [route], str(ready)))
        await asyncio.sleep(0.2)
        before = ready.exists()  # listening, but nothing parked yet
        dialer = relay.Dialer("127.0.0.1", listen, b"tok", {route: f"127.0.0.1:{node_port}"}, idle=2, tls=False)
        dialing = asyncio.create_task(dialer.run())
        for _ in range(50):
            if ready.exists():
                break
            await asyncio.sleep(0.05)
        after = ready.exists()
        reader, writer = await asyncio.open_connection("127.0.0.1", route)
        writer.write(b"hello\n")
        await writer.drain()
        answer = await asyncio.wait_for(reader.read(), 5)
        writer.close()
        for task in (dialing, sandbox):
            task.cancel()
        await asyncio.gather(dialing, sandbox, return_exceptions=True)
        node_server.close()
        return before, after, answer

    before, after, answer = asyncio.run(scenario())
    assert not before and after
    assert answer == b"node:hello\n"


def test_a_wrong_token_never_marks_the_relay_ready(tmp_path):
    async def scenario() -> bool:
        listen = free_port()
        ready = tmp_path / "relay-ready"
        sandbox = asyncio.create_task(relay.serve_sandbox(listen, b"right", [free_port()], str(ready)))
        await asyncio.sleep(0.2)
        reader, writer = await asyncio.open_connection("127.0.0.1", listen)
        writer.write(relay.HELLO + b"wrong\n")
        await writer.drain()
        await asyncio.sleep(0.3)
        writer.close()
        sandbox.cancel()
        await asyncio.gather(sandbox, return_exceptions=True)
        return ready.exists()

    assert asyncio.run(scenario()) is False
