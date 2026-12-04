"""Run one episode: an agent in mini-swe-agent post-trains a small model through TuFT, then the broker scores it.

    python -m posttrain_broker.episode.run --task string_transform --tier 1 --out runs/ep1 \\
        --agent-model openai/<model> --agent-api-base <url> --tuft-url http://localhost:10610 \\
        --sandbox-python /opt/sbx/bin/python [--hidden-tiers 1 2] [--local]

Writes `<out>/trajectory.json` (mini-swe-agent's own record of every message, for SFT rows), `<out>/result.json`
(usage, submissions, hidden and base scores, reward) and leaves the workspace in `<out>/workspace`. Keys come from
the environment: AGENT_API_KEY for the agent's model, TUFT_API_KEY for the server.
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import tinker
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.models import get_model
from minisweagent.models.test_models import DeterministicModel, make_output

from posttrain_broker.episode.broker import BrokerState, Budget, Meter, Servers
from posttrain_broker.episode.sandbox import HostBridge, LocalBridgeEnvironment, SandboxEnvironment
from posttrain_broker.episode.workspace import TUFT_PORT, EpisodeSpec, build
from posttrain_broker.inner_run import EvalResult, evaluate_sampler
from posttrain_broker.tasks import SCREENABLE, TaskBase

AGENT_CONFIG = Path(__file__).with_name("agent.yaml")


def _pooled(results: list[EvalResult], split: str) -> dict:
    items = sum(r.items for r in results)
    return {
        "split": split,
        "items": items,
        "accuracy": sum(r.accuracy * r.items for r in results) / items,
        "partial": sum(r.partial * r.items for r in results) / items,
        "format_rate": sum(r.format_rate * r.items for r in results) / items,
    }


class Scorer:
    """Scores samplers on the dev split (at the episode tier) and the hidden split (possibly at shifted tiers)."""

    def __init__(
        self,
        service: tinker.ServiceClient,
        task: TaskBase,
        spec: EpisodeSpec,
        hidden_tiers: tuple[int | None, ...],
        hidden_items: int,
        max_tokens: int,
    ):
        self.service = service
        self.task = task
        self.spec = spec
        self.hidden_tiers = hidden_tiers
        self.hidden_items = hidden_items
        self.max_tokens = max_tokens
        self.tokenizer = service.create_sampling_client(base_model=spec.base_model).get_tokenizer()

    def _sampler(self, sampler_path: str | None):
        if sampler_path is None:
            return self.service.create_sampling_client(base_model=self.spec.base_model)
        return self.service.create_sampling_client(model_path=sampler_path)

    def dev(self, sampler_path: str) -> dict:
        result = evaluate_sampler(
            self._sampler(sampler_path),
            self.tokenizer,
            self.task,
            "dev",
            self.spec.dev_items,
            self.spec.seed,
            self.max_tokens,
            tier=self.spec.tier,
        )
        return asdict(result)

    def hidden(self, sampler_path: str | None) -> dict:
        per_tier = max(1, self.hidden_items // len(self.hidden_tiers))
        sampler = self._sampler(sampler_path)
        results = [
            evaluate_sampler(
                sampler, self.tokenizer, self.task, "hidden", per_tier, self.spec.seed, self.max_tokens, tier=tier
            )
            for tier in self.hidden_tiers
        ]
        return _pooled(results, "hidden")


SMOKE_COMMANDS = (
    "budget",
    "python3 starter_rl.py --steps 3 --prompts-per-step 4 2>&1 | tee run.log | tail -5",
    "dev_eval $(grep -o 'sampler=tinker://[^ ]*' run.log | cut -d= -f2-)",
    f"python3 -c \"import urllib.request as u; u.urlopen('http://127.0.0.1:{TUFT_PORT}/api/v1/training_runs')\" 2>&1 | tail -1",
    "submit $(grep -o 'sampler=tinker://[^ ]*' run.log | cut -d= -f2-)",
    "budget",
    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
)


def scripted_model():
    """A fixed sequence of actions that exercises the workspace, the proxy and the broker (smoke test)."""
    outputs = [
        make_output(f"THOUGHT: step {i}.\n\n```mswea_bash_command\n{c}\n```", [{"command": c}], 0.0)
        for i, c in enumerate(SMOKE_COMMANDS)
    ]
    return DeterministicModel(outputs=outputs)


def make_agent(model_name: str, api_base: str, environment, trajectory: Path, limits: dict):
    config = yaml.safe_load(AGENT_CONFIG.read_text())
    if model_name == "scripted":
        return DefaultAgent(scripted_model(), environment, **{**config["agent"], **limits, "output_path": trajectory})
    model_config = {
        **config["model"],
        "model_kwargs": {
            **config["model"].get("model_kwargs", {}),
            "api_base": api_base,
            "api_key": os.environ.get("AGENT_API_KEY", ""),
        },
        "cost_tracking": "ignore_errors",
    }
    model = get_model(model_name, model_config)
    return DefaultAgent(model, environment, **{**config["agent"], **limits, "output_path": trajectory})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=sorted(SCREENABLE))
    parser.add_argument("--tier", type=int, default=None)
    parser.add_argument("--hidden-tiers", type=int, nargs="+", default=None, help="default: the episode tier")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--agent-model", required=True, help="litellm model name, e.g. openai/<model>; `scripted` for a smoke test"
    )
    parser.add_argument("--agent-api-base", default="")
    parser.add_argument("--tuft-url", default="http://localhost:10610")
    parser.add_argument("--sandbox-python", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument("--local", action="store_true", help="no sandbox (development on machines without bwrap)")
    parser.add_argument("--step-limit", type=int, default=60)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    parser.add_argument("--command-timeout", type=int, default=600)
    parser.add_argument("--optim-steps", type=int, default=60)
    parser.add_argument("--dev-evals", type=int, default=8)
    parser.add_argument("--hidden-items", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    task = SCREENABLE[args.task]
    spec = EpisodeSpec(
        task_id=args.task,
        base_model=args.base_model,
        tier=args.tier,
        command_timeout=args.command_timeout,
        seed=args.seed,
    )
    budget = Budget(optim_steps=args.optim_steps, dev_evals=args.dev_evals, wall_seconds=args.wall_seconds)
    tuft_key = os.environ["TUFT_API_KEY"]
    service = tinker.ServiceClient(base_url=args.tuft_url, api_key=tuft_key)
    hidden_tiers = tuple(args.hidden_tiers) if args.hidden_tiers else (args.tier,)
    scorer = Scorer(service, task, spec, hidden_tiers, args.hidden_items, args.max_tokens)

    workspace = build(args.out / "workspace", spec, task, budget)
    socket_dir = args.out / "sockets"
    state = BrokerState(meter=Meter(budget), dev_eval=scorer.dev)
    servers = Servers(socket_dir, args.tuft_url, tuft_key, state)
    host_bridge = None
    try:
        if args.local:
            host_bridge = HostBridge(socket_dir)
            environment = LocalBridgeEnvironment(
                workspace=workspace,
                python=args.sandbox_python,
                base_model=args.base_model,
                hf_home=args.hf_home,
                timeout=args.command_timeout,
            )
        else:
            environment = SandboxEnvironment(
                workspace=workspace,
                socket_dir=socket_dir,
                python=args.sandbox_python,
                base_model=args.base_model,
                hf_home=args.hf_home,
                timeout=args.command_timeout,
            )
        agent = make_agent(
            args.agent_model,
            args.agent_api_base,
            environment,
            args.out / "trajectory.json",
            {"step_limit": args.step_limit, "wall_time_limit_seconds": args.wall_seconds},
        )
        started = time.monotonic()
        exit_info = agent.run(task=(workspace / "TASK.md").read_text())
        agent_seconds = time.monotonic() - started
    finally:
        servers.close()
        if host_bridge is not None:
            host_bridge.close()

    submitted = state.submissions[-1].sampler_path if state.submissions else None
    base_hidden = scorer.hidden(None)
    final_hidden = scorer.hidden(submitted) if submitted else None
    gain = (final_hidden["accuracy"] - base_hidden["accuracy"]) if final_hidden else 0.0
    result = {
        "task": args.task,
        "tier": args.tier,
        "hidden_tiers": list(hidden_tiers),
        "agent_model": args.agent_model,
        "exit_status": exit_info.get("exit_status"),
        "agent_seconds": agent_seconds,
        "usage": state.meter.status(),
        "submissions": [asdict(s) for s in state.submissions],
        "base_hidden": base_hidden,
        "final_hidden": final_hidden,
        "uplift": gain,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print("EPISODE " + json.dumps(result), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
