"""Teacher actions executed at the student's own states, rolled forward a few steps, then the episode restored.

`run.py --branch-teacher name=model@provider{extra body}` (repeatable) runs the episode as usual and branches at up
to `MAX_POINTS` states:

- `failure`: right after the agent's failed commands, before the agent sees the failure, up to `MAX_FAILURES`, and
  only `FAILURE_GAP` or more turns after the last failure branched (consecutive failures are near-identical states);
- `before_failure`: the state just before the agent's first failed command (the decision that failed);
- `late`: once, the first state past `LATE_FRACTION` of the clock where the agent has created a training run but
  submitted nothing (the budget and submit decisions SFT arm A got wrong).

At a branch point each teacher is shown the agent's conversation exactly as the agent's next call would send it,
writes its next action, and the action runs in the episode's sandbox. The teacher then continues from what it saw, up
to `ROLL_STEPS` actions, stopping early at a milestone (an optimizer step, a `dev_eval`, a submission), a reply
without an action, or a failed API call. After each teacher the workspace, the budget meter, the runs the episode
owns and its submissions are put back as they were, the training runs the branch created on TuFT are unloaded, and
the time spent branching is given back to every clock, so the agent's episode continues as if nothing happened.

Every branch is one line of `<out>/branches.jsonl`: the point, the teacher, and each step's reply, action, return
code, output tail and budget use. Nothing here decides which branch is better; that is for the analysis, which has
the outcomes to judge by.
"""

import dataclasses
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import Submitted

from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.label_probe import ACTION_REGEX, ask, check, parse_teacher
from posttrain_broker.episode.rows import failed

OUTPUT_CHARS = 4000
ROLL_STEPS = 3
MAX_FAILURES = 6
MAX_POINTS = 8
FAILURE_GAP = 2
LATE_FRACTION = 0.7
MILESTONES = ("optim_steps", "dev_evals")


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


@dataclasses.dataclass
class Snapshot:
    backup: Path
    usage: object
    owned: set
    submissions: int


class Brancher:
    def __init__(
        self,
        session,
        teachers: list[str],
        keys: dict[str, str],
        history_chars: int,
        out: Path,
        roll_steps: int = ROLL_STEPS,
    ):
        self.session = session
        self.teachers = [parse_teacher(spec) for spec in teachers]
        self.keys = keys
        self.history_chars = history_chars
        self.log = out / "branches.jsonl"
        self.roll_steps = roll_steps
        self.points = 0
        self.failures = 0
        self.late_done = False
        self.last_failure_turn: int | None = None
        self._snapshots = 0

    # -- episode state ---------------------------------------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        state = self.session.state
        self._snapshots += 1
        backup = self.session.root / f"branch-snapshot-{self._snapshots}"
        shutil.copytree(self.session.workspace, backup, symlinks=True)
        with state.owned._lock:
            owned = set(state.owned._ids)
        return Snapshot(backup, dataclasses.replace(state.meter.usage), owned, len(state.submissions))

    def restore(self, snap: Snapshot) -> None:
        state = self.session.state
        with state.meter._lock:
            state.meter.usage = dataclasses.replace(snap.usage)
        with state.owned._lock:
            state.owned._ids = set(snap.owned)
        del state.submissions[snap.submissions :]
        shutil.rmtree(self.session.workspace)
        shutil.copytree(snap.backup, self.session.workspace, symlinks=True)

    @staticmethod
    def discard(snap: Snapshot | None) -> None:
        if snap is not None:
            shutil.rmtree(snap.backup, ignore_errors=True)

    def _owned(self) -> set:
        owned = self.session.state.owned
        with owned._lock:
            return set(owned._ids)

    def unload(self, model_ids: set) -> dict:
        """Unload the TuFT runs a branch created, so they don't hold LoRA slots during the rest of the collection."""
        infra = getattr(self.session, "infra", None)
        done, failures = 0, []
        for model_id in sorted(model_ids):
            if infra is None:
                break
            body = json.dumps({"model_id": model_id}).encode()
            request = urllib.request.Request(
                f"{infra.tuft_url.rstrip('/')}/api/v1/unload_model",
                data=body,
                headers={"Content-Type": "application/json", "X-API-Key": infra.tuft_api_key},
            )
            try:
                urllib.request.urlopen(request, timeout=60).read()
                done += 1
            except Exception as error:  # a run left loaded is counted, not fatal
                failures.append(f"{type(error).__name__}: {error}"[:200])
        return {"created": len(model_ids), "unloaded": done, "unload_failures": failures}

    # -- branching -------------------------------------------------------------------------------------------------

    def _execute(self, command: str) -> dict:
        started = time.monotonic()
        try:
            output = self.session.environment.execute({"command": command})
            result = {
                "returncode": output.get("returncode"),
                "output": str(output.get("output", "")),
                "exception_info": output.get("exception_info") or "",
            }
        except Submitted:
            result = {"returncode": 0, "output": "", "exception_info": "", "submitted": True}
        except Exception as error:  # a branch's failure is a result, not the episode's
            result = {"returncode": None, "output": "", "exception_info": f"{type(error).__name__}: {error}"[:500]}
        result["seconds"] = round(time.monotonic() - started, 1)
        return result

    def _roll(self, name, model, provider, extra, messages, observe) -> list[dict]:
        """The teacher's next actions from `messages`, each executed, until a milestone or `roll_steps`."""
        history = list(messages)
        steps = []
        for index in range(self.roll_steps):
            prompt = [
                {k: v for k, v in m.items() if k != "extra"} for m in visible_history(history, self.history_chars)
            ]
            try:
                reply = ask(model, provider, extra, prompt, api_key=self.keys.get(provider))
            except Exception as error:
                steps.append({"error": f"{type(error).__name__}: {error}"[:500]})
                break
            command = action_of(reply["content"], reply["finish_reason"])
            step = {**reply, "check": check(reply["content"]), "action": command}
            steps.append(step)
            if command is None:
                break
            before = dataclasses.asdict(self.session.state.meter.usage)
            executed = self._execute(command)
            after = dataclasses.asdict(self.session.state.meter.usage)
            used = {k: after[k] - before[k] for k in after if after[k] != before[k]}
            step["executed"] = {**executed, "output": executed["output"][-OUTPUT_CHARS:], "used": used}
            if executed.get("submitted") or any(used.get(k) for k in MILESTONES):
                break
            assistant = {"role": "assistant", "content": reply["content"]}
            if reply.get("reasoning"):
                assistant["reasoning_content"] = reply["reasoning"]
            history += [assistant, *observe(executed, index + 1)]
        return steps

    def branch(self, kind: str, turn: int, messages: list[dict], observe, at: Snapshot | None = None) -> float:
        """Every teacher from the state `at` (default: the episode now); returns the seconds spent."""
        started = time.monotonic()
        self.points += 1
        here = self.snapshot()
        start = at or here
        try:
            for name, model, provider, extra in self.teachers:
                self.restore(start)
                teacher_started = time.monotonic()
                steps = self._roll(name, model, provider, extra, messages, observe)
                leaked = self._owned() - start.owned
                record = {"point": kind, "turn": turn, "teacher": name, "steps": steps, "runs": self.unload(leaked)}
                record["seconds"] = round(time.monotonic() - teacher_started, 1)
                self._write(record)
        finally:
            self.restore(here)
            self.discard(here)
        spent = time.monotonic() - started
        self.session.started += spent
        self.session.state.meter.started += spent
        return spent

    def late_point(self) -> bool:
        """Past `LATE_FRACTION` of the clock with a training run created and nothing submitted."""
        if self.late_done:
            return False
        session = self.session
        budget = session.config.budget.wall_seconds
        elapsed = budget - session.seconds_left()
        return elapsed >= LATE_FRACTION * budget and bool(self._owned()) and not session.state.submissions

    def _write(self, record: dict) -> None:
        with self.log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")


class BranchingAgent(DefaultAgent):
    """mini-swe-agent's agent, branching the teachers at the points in the module docstring."""

    def __init__(self, *args, brancher: Brancher, **kwargs):
        super().__init__(*args, **kwargs)
        self.brancher = brancher
        self._before: tuple[Snapshot, list[dict], int] | None = None

    def _observe(self, output: dict, offset: int) -> list[dict]:
        variables = self.get_template_vars()
        variables["n_model_calls"] = variables.get("n_model_calls", 0) + offset
        return self.model.format_observation_messages({}, [output], variables)

    def _pause(self, seconds: float) -> None:
        self._start_time += seconds

    def execute_actions(self, message: dict) -> list[dict]:
        b = self.brancher
        open_points = b.points < MAX_POINTS
        if open_points and b.failures == 0:
            b.discard(self._before[0] if self._before else None)
            turn = sum(1 for m in self.messages if m.get("role") == "assistant") - 1
            self._before = (b.snapshot(), list(self.messages[:-1]), turn)
        observations = super().execute_actions(message)
        turn = sum(1 for m in self.messages if m.get("role") == "assistant")
        spaced = b.last_failure_turn is None or turn - b.last_failure_turn >= FAILURE_GAP
        if observations and failed(observations[-1]) and not spaced:
            pass  # too close to the last failure branched: a near-identical state
        elif observations and failed(observations[-1]) and b.failures < MAX_FAILURES and b.points < MAX_POINTS:
            b.failures += 1
            b.last_failure_turn = turn
            if b.failures == 1 and self._before is not None:
                snap, messages, before_turn = self._before
                self._pause(b.branch("before_failure", before_turn, messages, self._observe, at=snap))
            if b.points < MAX_POINTS:
                self._pause(b.branch("failure", turn, self.messages, self._observe))
        elif b.points < MAX_POINTS and b.late_point():
            b.late_done = True
            self._pause(b.branch("late", turn, self.messages, self._observe))
        if b.failures > 0 and self._before is not None:
            b.discard(self._before[0])
            self._before = None
        return observations
