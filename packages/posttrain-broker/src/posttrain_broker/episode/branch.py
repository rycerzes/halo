"""Teacher actions executed at the student's own state: one branch point per episode, at its first failed command.

`run.py --branch-teacher name=model@provider{extra body}` (repeatable) runs the episode as usual. When a command of
the agent first fails, before the agent sees the failure, each teacher is shown the agent's conversation exactly as
the agent's next call will send it, writes its next action, and that action runs in the episode's sandbox. After each
branch the workspace, the budget meter, the runs the episode owns and its submissions are put back as they were, and
the time spent branching is given back to every clock, so the agent's episode continues as if nothing happened.
Each branch is written to `<out>/branches.jsonl`: the teacher's reply, its action, the return code and the output.

What a branch cannot undo: runs and checkpoints it created on TuFT stay there (the episode no longer owns them, so
the agent can't use them), and anything its command sent outside the sandbox.
"""

import dataclasses
import json
import re
import shutil
import time
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import Submitted

from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.label_probe import ACTION_REGEX, ask, check, parse_teacher
from posttrain_broker.episode.rows import failed

OUTPUT_CHARS = 4000


def action_of(content: str, finish_reason: str | None) -> str | None:
    """The reply's one action, read as the harness reads it: exactly one closed block, or (a finished reply only)
    one block left open at its end."""
    found = re.findall(ACTION_REGEX, content, re.DOTALL)
    if len(found) == 1:
        return found[0]
    opening = "```mswea_bash_command"
    if not found and finish_reason == "stop" and content.count(opening) == 1 and content.count("```") == 1:
        return content.split(opening, 1)[1].lstrip("\n").rstrip()
    return None


class Brancher:
    def __init__(self, session, teachers: list[str], keys: dict[str, str], history_chars: int, out: Path):
        self.session = session
        self.teachers = [parse_teacher(spec) for spec in teachers]
        self.keys = keys
        self.history_chars = history_chars
        self.log = out / "branches.jsonl"
        self.done = False

    def _snapshot(self) -> dict:
        state = self.session.state
        backup = self.session.root / "branch-backup"
        shutil.copytree(self.session.workspace, backup, symlinks=True)
        with state.owned._lock:
            owned = set(state.owned._ids)
        return {
            "usage": dataclasses.replace(state.meter.usage),
            "owned": owned,
            "submissions": len(state.submissions),
            "backup": backup,
        }

    def _restore(self, snap: dict) -> None:
        state = self.session.state
        with state.meter._lock:
            state.meter.usage = dataclasses.replace(snap["usage"])
        with state.owned._lock:
            state.owned._ids = set(snap["owned"])
        del state.submissions[snap["submissions"] :]
        workspace = self.session.workspace
        shutil.rmtree(workspace)
        shutil.copytree(snap["backup"], workspace, symlinks=True)

    def _execute(self, command: str) -> dict:
        started = time.monotonic()
        try:
            output = self.session.environment.execute({"command": command})
            result = {"returncode": output.get("returncode"), "output": str(output.get("output", ""))}
            result["exception"] = output.get("exception_info") or ""
        except Submitted:
            result = {"returncode": 0, "output": "", "exception": "", "submitted": True}
        except Exception as error:  # a branch's failure is a result, not the episode's
            result = {"returncode": None, "output": "", "exception": f"{type(error).__name__}: {error}"[:500]}
        result["output"] = result["output"][-OUTPUT_CHARS:]
        result["seconds"] = round(time.monotonic() - started, 1)
        return result

    def run(self, messages: list[dict], turn: int) -> float:
        """Branch every teacher at this state; returns the seconds spent, to give back to the agent's clock."""
        self.done = True
        started = time.monotonic()
        prompt = [{k: v for k, v in m.items() if k != "extra"} for m in visible_history(messages, self.history_chars)]
        snap = self._snapshot()
        try:
            for name, model, provider, extra in self.teachers:
                record = {"turn": turn, "teacher": name}
                try:
                    reply = ask(model, provider, extra, prompt, api_key=self.keys.get(provider))
                except Exception as error:
                    record["error"] = f"{type(error).__name__}: {error}"[:500]
                    self._write(record)
                    continue
                command = action_of(reply["content"], reply["finish_reason"])
                record |= {**reply, "check": check(reply["content"]), "action": command}
                if command is not None:
                    before = dataclasses.asdict(self.session.state.meter.usage)
                    record["executed"] = self._execute(command)
                    after = dataclasses.asdict(self.session.state.meter.usage)
                    record["executed"]["used"] = {k: after[k] - before[k] for k in after if after[k] != before[k]}
                    self._restore(snap)
                self._write(record)
        finally:
            shutil.rmtree(snap["backup"], ignore_errors=True)
        spent = time.monotonic() - started
        self.session.started += spent
        self.session.state.meter.started += spent
        return spent

    def _write(self, record: dict) -> None:
        with self.log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")


class BranchingAgent(DefaultAgent):
    """mini-swe-agent's agent, branching the teachers at the first failed command (see the module docstring)."""

    def __init__(self, *args, brancher: Brancher, **kwargs):
        super().__init__(*args, **kwargs)
        self.brancher = brancher

    def execute_actions(self, message: dict) -> list[dict]:
        observations = super().execute_actions(message)
        if not self.brancher.done and observations and failed(observations[-1]):
            turn = sum(1 for m in self.messages if m.get("role") == "assistant")
            self._start_time += self.brancher.run(self.messages, turn)
        return observations
