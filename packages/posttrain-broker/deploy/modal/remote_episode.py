"""Spike, part 2: one episode in the remote layout. TuFT in a Modal GPU Sandbox (as remote_spike.py), the agent's
commands in a Modal Sandbox (`run.py --sandbox modal`), the broker and the episode runner on this machine.

    python deploy/modal/remote_episode.py --out DIR [--gpu L4] [-- run.py args]   # from packages/posttrain-broker

Default run.py args: the scripted-starter known-answer check on st_kind (hinted workspace), as docker-episode.md
ran it under plain Docker (uplift +0.293, submitted at 559 s on an L4). For a real agent pass e.g.
`-- --setting st_kind --agent-model openai/<model> --agent-provider nebius` with the provider's key in the
environment. Each run.py call's own output folder holds result.json and the workspace; this script adds
timings.json (TuFT start-up, episode wall time).
"""

import argparse
import datetime
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote_spike  # noqa: E402

DEFAULT_EPISODE = ["--setting", "st_kind", "--agent-model", "scripted-starter", "--workspace", "hinted"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--out", required=True)
    args, rest = parser.parse_known_args()
    rest = [a for a in rest if a != "--"] or DEFAULT_EPISODE
    started = datetime.datetime.now(datetime.UTC)
    out = Path(args.out) / f"remote-episode-{args.gpu.lower()}-{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    app = modal.App.lookup("pb-remote-spike", create_if_missing=True)
    cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)
    key = "tml-" + secrets.token_urlsafe(24)
    timings: dict = {"gpu": args.gpu, "episode_args": rest}
    tuft = None
    try:
        tuft, url, ready = remote_spike.start_tuft(app, args.gpu, key, cache)
        timings["tuft_ready_s"] = ready
        command = [
            sys.executable,
            "-W",
            "ignore",
            "-m",
            "posttrain_broker.episode.run",
            "--out",
            str(out / "episode"),
            "--tuft-url",
            url,
            "--sandbox",
            "modal",
            "--sandbox-python",
            "/opt/pb/sbx/bin/python",
            "--hf-home",
            "/opt/pb/hf",
            *rest,
        ]
        env = {**os.environ, "TUFT_API_KEY": key, "PB_MODAL_APP": "pb-remote-spike", "MSWEA_SILENT_STARTUP": "1"}
        env.setdefault("AGENT_API_KEY", "unused-" + secrets.token_hex(8))
        t = time.monotonic()
        with open(out / "episode.log", "w") as log:
            code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        timings["episode_s"] = time.monotonic() - t
        timings["exit"] = code
    finally:
        if tuft is not None:
            tuft.terminate()
        (out / "timings.json").write_text(json.dumps(timings, indent=2))
        print(json.dumps(timings, indent=2), f"\nwritten: {out}")  # noqa: T201


if __name__ == "__main__":
    main()
