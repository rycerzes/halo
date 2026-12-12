"""Talk to the broker sidecar's control socket: `python3 -I pbctl.py start|status|finish [--socket PATH]`.

Standard library only: it runs on the task image's system Python, as root (the socket's folder is root's alone, so
the agent's commands, which run as an unprivileged user, cannot reach it). `finish` prints the episode result as JSON
and, with `--reward-json PATH`, writes the numbers Harbor reads as the reward.
"""

import argparse
import http.client
import json
import socket
import sys

SOCKET = "/run/pb-control/control.sock"


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("sidecar", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def call(method: str, route: str, path: str = SOCKET, timeout: float = 30) -> dict:
    connection = _UnixConnection(path, timeout)
    try:
        connection.request(method, route, body=b"" if method == "POST" else None)
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    value = json.loads(body or b"{}")
    if response.status != 200:
        raise RuntimeError(f"{method} {route}: {response.status} {value}")
    return value


def reward_numbers(result: dict) -> dict:
    """What Harbor reads from reward.json: numbers only, `reward` first."""
    numbers = {"reward": float(result.get("reward") or 0.0)}
    for key in ("uplift", "retention_penalty"):
        if isinstance(result.get(key), int | float):
            numbers[key] = float(result[key])
    numbers["submitted"] = 1.0 if result.get("submissions") else 0.0
    return numbers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["start", "status", "finish"])
    parser.add_argument("--socket", default=SOCKET)
    parser.add_argument("--timeout", type=float, default=1500, help="seconds (finish scores the hidden split)")
    parser.add_argument("--reward-json", default=None)
    parser.add_argument("--result-json", default=None)
    args = parser.parse_args(argv)
    if args.command == "status":
        sys.stdout.write(call("GET", "/status", args.socket, 30)["line"])
        return
    value = call("POST", f"/{args.command}", args.socket, args.timeout if args.command == "finish" else 30)
    if args.result_json:
        with open(args.result_json, "w") as out:
            json.dump(value, out, indent=1)
    if args.reward_json:
        with open(args.reward_json, "w") as out:
            json.dump(reward_numbers(value), out)
    sys.stdout.write(json.dumps(value if args.command == "start" else reward_numbers(value)) + "\n")


if __name__ == "__main__":
    main()
