"""Check, before any episode, that this node can run the eval; stop at the first failure and say what is missing.

    python -m posttrain_broker.episode.preflight --sandbox-python /opt/sbx/bin/python \\
        [--agent-model openai/<served name> --agent-api-base URL] [--tuft-url URL ...] [--skip vllm tuft]

In order: GPUs visible; a bwrap jail can mount its own /proc (mounting a clean one if the container needs it); the
sandbox checks of check_sandbox.py; the policy's vLLM server serves the expected model and answers a completion with
the key the agent will send (AGENT_API_KEY); each TuFT server answers;
public Hugging Face downloads work. One line per check. `evaluate.py` runs the same checks first.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from posttrain_broker.episode import check_sandbox
from posttrain_broker.episode.sandbox import ensure_full_proc

STEPS = ("gpus", "proc", "sandbox", "vllm", "tuft", "hub")
HUB = "https://huggingface.co"


class PreflightError(RuntimeError):
    """A check failed; the message says what is missing."""


@dataclass(frozen=True)
class Check:
    step: str
    name: str
    run: Callable[[], str]


def gpus() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError as error:
        raise PreflightError("nvidia-smi is not on PATH: run the container with --gpus all") from error
    rows = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if out.returncode != 0 or not rows:
        raise PreflightError(f"no GPU visible ({out.stderr.strip() or 'nvidia-smi listed none'})")
    names = sorted({row.split(",")[0].strip() for row in rows})
    driver = rows[0].split(",")[-1].strip()
    return f"{len(rows)}x {', '.join(names)}, driver {driver}"


def proc() -> str:
    try:
        return ensure_full_proc()
    except RuntimeError as error:
        raise PreflightError(str(error)) from error


def sandbox(sandbox_python: Path | None, kind: str = "bwrap") -> str:
    """The sandbox checks: the bwrap jail on this machine, or one Modal Sandbox as the remote layout starts it."""
    results = check_sandbox.run_modal_checks() if kind == "modal" else check_sandbox.run_checks(sandbox_python)
    failed = [f"{name} ({detail.strip()[-160:]})" for name, ok, detail in results if not ok]
    if failed:
        raise PreflightError(f"{len(failed)} of {len(results)} sandbox checks failed: " + "; ".join(failed))
    return f"{len(results)} of {len(results)} sandbox checks pass" + (" (Modal Sandbox)" if kind == "modal" else "")


def served_name(agent_model: str) -> str:
    """The name vLLM serves for a litellm model name: `openai/lightning` -> `lightning`."""
    return agent_model.split("/", 1)[1] if agent_model.startswith("openai/") else agent_model


def vllm(api_base: str, agent_model: str, client: httpx.Client, api_key: str | None = None) -> str:
    """The model is served; with `api_key` given (the agent's AGENT_API_KEY, "" when unset), one completion with it
    is answered too. The agent's litellm sends no request at all without a key, even to a vLLM that needs none, so
    every episode would fail at its first turn."""
    base = api_base.rstrip("/")
    try:
        response = client.get(f"{base}/models", timeout=30)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise PreflightError(f"vLLM at {api_base} does not answer: {error}") from error
    served = [model["id"] for model in response.json().get("data", [])]
    if served_name(agent_model) not in served:
        raise PreflightError(f"vLLM at {api_base} serves {served}, not {served_name(agent_model)!r}")
    if api_key is None:
        return f"{api_base} serves {served_name(agent_model)}"
    if not api_key:
        raise PreflightError(
            "AGENT_API_KEY is not set: the agent's litellm refuses to call the policy without a key. For a vLLM started"
            " without --api-key any value works (eval_node.sh sets one); otherwise pass the server's key"
        )
    try:
        client.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": served_name(agent_model), "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1},
            timeout=120,
        ).raise_for_status()
    except httpx.HTTPError as error:
        raise PreflightError(f"vLLM at {api_base} refused a completion with AGENT_API_KEY: {error}") from error
    return f"{api_base} serves {served_name(agent_model)} and answers with the agent's key"


def tuft(url: str, client: httpx.Client) -> str:
    try:
        client.get(f"{url.rstrip('/')}/api/v1/healthz", timeout=30).raise_for_status()
    except httpx.HTTPError as error:
        raise PreflightError(f"TuFT at {url} does not answer: {error}") from error
    return f"{url} answers"


def hub(base_model: str, client: httpx.Client) -> str:
    try:
        client.get(f"{HUB}/api/models/{base_model}", timeout=30).raise_for_status()
    except httpx.HTTPError as error:
        raise PreflightError(f"cannot reach the Hugging Face Hub for {base_model}: {error}") from error
    return f"{base_model} reachable on the Hub"


def build_checks(
    *,
    sandbox_python: Path | None,
    agent_model: str | None,
    agent_api_base: str | None,
    tuft_urls: list[str],
    agent_api_key: str | None = None,
    sandbox_kind: str = "bwrap",
    base_model: str,
    skip: set[str],
    client: httpx.Client,
) -> list[Check]:
    """The checks to run, in order. A step is left out when skipped or when its input is not given."""
    checks = [Check("gpus", "GPUs visible", gpus), Check("proc", "jail mounts /proc", proc)]
    if sandbox_kind == "modal":
        checks.append(Check("sandbox", "sandbox checks", lambda: sandbox(None, "modal")))
    elif sandbox_python is not None:
        checks.append(Check("sandbox", "sandbox checks", lambda: sandbox(sandbox_python)))
    if agent_model and agent_api_base:
        checks.append(Check("vllm", "policy served", lambda: vllm(agent_api_base, agent_model, client, agent_api_key)))
    for index, url in enumerate(tuft_urls):
        checks.append(Check("tuft", f"TuFT {index}", lambda url=url: tuft(url, client)))
    checks.append(Check("hub", "Hugging Face downloads", lambda: hub(base_model, client)))
    return [check for check in checks if check.step not in skip]


def run(checks: list[Check], emit: Callable[[str], None] = print) -> None:
    """Run the checks in order; on the first failure print what is missing and raise PreflightError."""
    for check in checks:
        try:
            detail = check.run()
        except PreflightError as error:
            emit(f"PREFLIGHT FAIL {check.name}: {error}")
            raise
        emit(f"PREFLIGHT ok   {check.name}: {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sandbox-python", type=Path, default=None)
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--agent-api-base", default=None)
    parser.add_argument("--tuft-url", nargs="*", default=[])
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    args = parser.parse_args()
    with httpx.Client() as client:
        checks = build_checks(
            sandbox_python=args.sandbox_python,
            agent_model=args.agent_model,
            agent_api_base=args.agent_api_base,
            tuft_urls=args.tuft_url,
            base_model=args.base_model,
            skip=set(args.skip),
            client=client,
        )
        try:
            run(checks)
        except PreflightError:
            sys.exit(2)


if __name__ == "__main__":
    main()
