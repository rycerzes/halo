"""Teacher labels at the student's own states: which teacher writes a usable next action where Lightning got stuck.

DAgger-style training needs a teacher to write the next action at states the student actually reached. This probe
picks such states from the student's episodes (the decision right after its first failed command, training settings
only), sends each state's exact prompt to every teacher with the episode's sampling, and checks the replies:

    python -m posttrain_broker.episode.label_probe states <episode dir> [...] --max 30 > states.jsonl
    python -m posttrain_broker.episode.label_probe label states.jsonl \\
        --teacher 'kimi=moonshotai/Kimi-K3.1-Pro@nebius' \\
        --teacher 'ultra=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B@baseten{"reasoning_effort":"high","top_k":-1}' \\
        > labels.jsonl
    python -m posttrain_broker.episode.label_probe report labels.jsonl
    python -m posttrain_broker.episode.label_probe score states.jsonl labels.jsonl --url http://127.0.0.1:8000 \\
        > scores.jsonl   # needs the student served on vLLM, and transformers

`score` asks the student (served on vLLM) how likely each label is at its state: mean negative log-likelihood per
token of the reply's visible content, given the state. A label
the student finds very unlikely is one it learns style from rather than behaviour (`measurements/sft-render-check.md`:
Kimi's reasoning cost Lightning 3.84 nats/token). Replies are scored with empty reasoning, so all are compared on
the same visible content.

Checks are static (nothing runs): the reply holds exactly one action in the harness's format, the command passes
`bash -n`, the Python it writes or pipes through a heredoc compiles, and it doesn't repeat artefacts copied from the
teacher episodes. The student's own reply at the same state is checked the same way, with its real outcome.
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import litellm
from transformers import AutoTokenizer

from posttrain_broker.episode.rows import episode_rows
from posttrain_broker.providers import PROVIDERS

ACTION_REGEX = r"```mswea_bash_command\s*\n(.*?)\n```"
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2\s*$", re.DOTALL | re.MULTILINE)
ARTEFACTS = ("29/2/2022",)
"""Strings the SFT model copied from Kimi's episodes (`measurements/sft-armA-episodes.md`); a label holding one is suspect."""

litellm.suppress_debug_info = True  # its retry notices go to stdout, which carries the JSON records

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384}
"""The episodes' sampling (`b0dd4bb4`) and reply cap (`run.AGENT_MAX_TOKENS`)."""


def pick_states(directories: list[Path], per_episode: int, limit: int) -> list[dict]:
    """Up to `per_episode` decisions per episode that directly follow a failed command, in episode order."""
    states = []
    for directory in directories:
        rows = episode_rows(directory)
        taken = 0
        for previous, row in zip(rows, rows[1:], strict=False):
            if previous["error"] and taken < per_episode:
                states.append({**row, "state": f"{row['episode']}#{row['turn']}"})
                taken += 1
    return states[:limit]


def actions(content: str) -> list[str]:
    return re.findall(ACTION_REGEX, content, re.DOTALL)


def python_blocks(command: str) -> list[str]:
    """Python the command writes to a `.py` file or pipes into `python` through a heredoc."""
    out = []
    for match in _HEREDOC.finditer(command):
        head = command[: match.start()].rsplit("\n", 1)[-1] + command[match.start() : match.start() + 200]
        if re.search(r"\.py\b|python3?\s+-\s*<<|python3?\s*<<", head):
            out.append(match.group(3))
    return out


def check(content: str) -> dict:
    """Static checks on one reply's visible content."""
    found = actions(content)
    result = {"chars": len(content), "n_actions": len(found), "format_ok": len(found) == 1}
    if len(found) != 1:
        return result
    command = found[0]
    bash = subprocess.run(["bash", "-n"], input=command, capture_output=True, text=True)
    result["bash_ok"] = bash.returncode == 0
    blocks = python_blocks(command)
    result["python_blocks"] = len(blocks)
    errors = []
    for block in blocks:
        try:
            ast.parse(block)
        except SyntaxError as error:
            errors.append(f"{type(error).__name__}: {error.msg} (line {error.lineno})")
    result["python_ok"] = not errors
    result["python_errors"] = errors
    result["artefacts"] = [a for a in ARTEFACTS if a in command]
    result["command_chars"] = len(command)
    return result


def parse_teacher(spec: str) -> tuple[str, str, str, dict]:
    """`name=model@provider{json}` -> (name, model, provider, extra body)."""
    name, _, rest = spec.partition("=")
    model, _, rest = rest.partition("@")
    provider, brace, extra = rest.partition("{")
    return name, model, provider, json.loads(brace + extra) if brace else {}


def ask(
    model: str, provider: str, extra: dict, messages: list[dict], api_key: str | None = None, api_base: str = ""
) -> dict:
    """One teacher reply to the state's messages as the harness sends them, earlier turns' `reasoning_content`
    included: stripped of it, Kimi-K3.1-Pro on Nebius skipped reasoning on 4 of 8 calls at its own episode states,
    against 0 of 8 with it (Dec 8)."""
    spec = PROVIDERS.get(provider)
    started = time.time()
    response = litellm.completion(
        model=f"openai/{model}",
        api_base=api_base or spec.base_url,
        api_key=api_key or os.environ[spec.key_variable],
        messages=messages,
        num_retries=3,
        timeout=900,
        **SAMPLING,
        **({"extra_body": extra} if extra else {}),
    )
    choice = response.choices[0]
    message = choice.message
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    usage = response.usage
    return {
        "content": message.content or "",
        "reasoning_chars": len(reasoning),
        "reasoning": reasoning,
        "finish_reason": choice.finish_reason,
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
        "seconds": round(time.time() - started, 1),
    }


def label(states: list[dict], teachers: list[str]) -> None:
    for state in states:
        own = state["completion"][0]
        print(  # noqa: T201
            json.dumps(
                {
                    "state": state["state"],
                    "teacher": "student",
                    "content": own.get("content", ""),
                    "reasoning_chars": len(own.get("reasoning_content") or ""),
                    "failed": state["error"],
                    "check": check(own.get("content", "")),
                }
            ),
            flush=True,
        )
        for spec in teachers:
            name, model, provider, extra = parse_teacher(spec)
            try:
                reply = ask(model, provider, extra, state["prompt"])
                record = {"state": state["state"], "teacher": name, **reply, "check": check(reply["content"])}
            except Exception as error:  # an API failure is recorded, not fatal to the batch
                record = {"state": state["state"], "teacher": name, "error": f"{type(error).__name__}: {error}"[:500]}
            print(json.dumps(record), flush=True)  # noqa: T201


def content_span(text: str, content: str) -> tuple[int, int]:
    """Character span of the reply's content, the last occurrence in the rendered conversation. The chat template
    trims the content's surrounding whitespace, so the trimmed content is looked for when the whole isn't there."""
    for needle in (content, content.strip()):
        start = text.rfind(needle) if needle else -1
        if start >= 0:
            return start, start + len(needle)
    raise ValueError("content not found in the rendered conversation")


def mean_nll(
    logprobs: list, ids: list[int], offsets: list[tuple[int, int]], span: tuple[int, int]
) -> tuple[float, int]:
    """Mean negative log-probability of the tokens that lie inside `span` (vLLM `prompt_logprobs`)."""
    values = [
        -logprobs[i][str(ids[i])]["logprob"]
        for i, (a, b) in enumerate(offsets)
        if i > 0 and a >= span[0] and b <= span[1] and b > a
    ]
    return (sum(values) / len(values) if values else float("nan")), len(values)


def score(states: list[dict], records: list[dict], url: str, model: str) -> None:
    """Every reply is scored with empty reasoning (`<think></think>`, the template's form for a reply without it), so
    teachers whose reasoning differs in length or was not kept are compared on the same visible content."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    by_state = {s["state"]: s for s in states}
    for record in records:
        if "content" not in record or record["state"] not in by_state:
            continue
        state = by_state[record["state"]]
        reply = {"role": "assistant", "content": record["content"]}
        text = tokenizer.apply_chat_template(state["prompt"] + [reply], tokenize=False)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        body = {
            "model": model,
            "prompt": encoded["input_ids"],
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 0,
        }
        request = urllib.request.Request(
            f"{url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        logprobs = json.load(urllib.request.urlopen(request, timeout=900))["choices"][0]["prompt_logprobs"]
        try:
            span = content_span(text, record["content"])
        except ValueError as error:  # one label that can't be located is recorded, not fatal to the batch
            missing = {"state": record["state"], "teacher": record["teacher"], "error": str(error)}
            print(json.dumps(missing), flush=True)  # noqa: T201
            continue
        nll, tokens = mean_nll(logprobs, encoded["input_ids"], encoded["offset_mapping"], span)
        out = {"state": record["state"], "teacher": record["teacher"], "content_nll": nll, "content_tokens": tokens}
        print(json.dumps({**out, "format_ok": record["check"]["format_ok"]}), flush=True)  # noqa: T201


def read_records(path: Path) -> list[dict]:
    """The JSON records of a label file; any other line (a library's notice) is skipped."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def report(records: list[dict]) -> str:
    by: dict[str, list[dict]] = {}
    for record in records:
        by.setdefault(record["teacher"], []).append(record)
    lines = [
        "| Teacher | Replies | API errors | One action | bash -n ok | Python compiles | Artefacts | Median chars"
        " | Median command chars | Cut at token cap | Student's real command failed |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in by.items():
        ok = [r for r in rows if "check" in r]
        acted = [r for r in ok if r["check"]["format_ok"]]
        py = [r for r in acted if r["check"].get("python_blocks")]

        def median(values):
            values = sorted(values)
            return values[len(values) // 2] if values else "-"

        lines.append(
            f"| {name} | {len(rows)} | {len(rows) - len(ok)} | {len(acted)}/{len(ok)}"
            f" | {sum(r['check']['bash_ok'] for r in acted)}/{len(acted)}"
            f" | {sum(r['check']['python_ok'] for r in py)}/{len(py)}"
            f" | {sum(bool(r['check']['artefacts']) for r in acted)}"
            f" | {median([r['check']['chars'] for r in ok])}"
            f" | {median([r['check']['command_chars'] for r in acted])}"
            f" | {sum(r.get('finish_reason') == 'length' for r in ok)}"
            f" | {sum(bool(r.get('failed')) for r in ok) if name == 'student' else '-'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    states = sub.add_parser("states")
    states.add_argument("episodes", nargs="+", type=Path)
    states.add_argument("--per-episode", type=int, default=1)
    states.add_argument("--max", type=int, default=30)
    labels = sub.add_parser("label")
    labels.add_argument("states", type=Path)
    labels.add_argument("--teacher", action="append", required=True, help="name=model@provider{extra body json}")
    scorer = sub.add_parser("score")
    scorer.add_argument("states", type=Path)
    scorer.add_argument("labels", type=Path)
    scorer.add_argument("--url", default="http://127.0.0.1:8000")
    scorer.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    rep = sub.add_parser("report")
    rep.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.command == "states":
        for state in pick_states(args.episodes, args.per_episode, args.max):
            print(json.dumps(state))  # noqa: T201
    elif args.command == "label":
        label([json.loads(line) for line in args.states.read_text().splitlines() if line.strip()], args.teacher)
    elif args.command == "score":
        states = [json.loads(line) for line in args.states.read_text().splitlines() if line.strip()]
        score(states, read_records(args.labels), args.url, args.model)
    else:
        print(report(read_records(args.labels)))  # noqa: T201


if __name__ == "__main__":
    sys.exit(main())
