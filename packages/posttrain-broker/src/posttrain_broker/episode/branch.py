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

`--launch-samples K` adds `launch` points, for PivotRL with an execution-verified reward: at the first
`MAX_LAUNCHES` actions that spend optimizer steps (training launches), the episode's own policy (its model, at its own
endpoint) samples K replies at the state just before the launch. Each runs in that state and rolls forward up to
`LAUNCH_ROLL_STEPS` actions, past optimizer steps, stopping at a `dev_eval` or a submission. If the roll evaluated
nothing, the last sampler it saved is evaluated by the harness, so every branch that trained ends with one `dev_eval`
report (`evaluation`): dev accuracy and control against untrained control, which give its net score. The episode is
then restored as for teachers.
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
LAUNCH_MILESTONES = ("dev_evals",)
LAUNCH_ROLL_STEPS = 4
MAX_LAUNCHES = 2
SELF = "self"  # the provider name of the episode's own policy in a launch branch
_SAMPLER = re.compile(r"tinker://[^\s'\"`)]+/sampler_weights/[^\s'\"`)]+")


def last_sampler(steps: list[dict]) -> str | None:
    """The last sampler path a branch's commands or outputs name, or None."""
    found = []
    for step in steps:
        found += _SAMPLER.findall(step.get("action") or "")
        found += _SAMPLER.findall((step.get("executed") or {}).get("output") or "")
    return found[-1].rstrip(".,;:") if found else None


def dev_report(output: str) -> dict | None:
    """The first `dev_eval` report (a JSON object with control numbers) in a command's output, or None."""
    decoder = json.JSONDecoder()
    for start in [i for i, c in enumerate(output) if c == "{"]:
        try:
            value, _ = decoder.raw_decode(output[start:])
        except ValueError:
            continue
        if isinstance(value, dict) and "control_accuracy" in value and "accuracy" in value:
            return {k: value.get(k) for k in ("accuracy", "control_accuracy", "control_base_accuracy")}
    return None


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
    launch_samples = 0
    launches = 0

    def __init__(
        self,
        session,
        teachers: list[str],
        keys: dict[str, str],
        history_chars: int,
        out: Path,
        roll_steps: int = ROLL_STEPS,
        launch_samples: int = 0,
        policy: tuple[str, str, str] | None = None,
    ):
        """`policy` is the episode's own model, endpoint and key, which `launch_samples` replies come from."""
        self.session = session
        self.teachers = [parse_teacher(spec) for spec in teachers]
        self.launch_samples = launch_samples
        self.policy = policy
        self.launches = 0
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

    def _roll(
        self, name, model, provider, extra, messages, observe, steps_max=None, milestones=MILESTONES
    ) -> list[dict]:
        """The teacher's next actions from `messages`, each executed, until a milestone or `roll_steps`."""
        history = list(messages)
        steps = []
        for index in range(steps_max or self.roll_steps):
            prompt = [
                {k: v for k, v in m.items() if k != "extra"} for m in visible_history(history, self.history_chars)
            ]
            try:
                if provider == SELF:
                    reply = ask(model, provider, extra, prompt, api_key=self.policy[2], api_base=self.policy[1])
                else:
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
            if executed.get("submitted") or any(used.get(k) for k in milestones):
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

    def launch(self, turn: int, messages: list[dict], observe, at: Snapshot) -> float:
        """`launch_samples` of the policy's own replies from the state `at`, each rolled to a `dev_eval` (the harness
        evaluates the last saved sampler if the roll did not); returns the seconds spent."""
        started = time.monotonic()
        self.launches += 1
        here = self.snapshot()
        try:
            for sample in range(self.launch_samples):
                self.restore(at)
                sample_started = time.monotonic()
                steps = self._roll(SELF, self.policy[0], SELF, {}, messages, observe, LAUNCH_ROLL_STEPS,
                                   LAUNCH_MILESTONES)  # fmt: skip
                evaluation = next(
                    (dev_report(s["executed"]["output"]) for s in reversed(steps)
                     if s.get("executed") and (s["executed"].get("used") or {}).get("dev_evals")),
                    None,
                )  # fmt: skip
                forced = None
                trained = any((s.get("executed") or {}).get("used", {}).get("optim_steps") for s in steps)
                if evaluation is None and trained and (sampler := last_sampler(steps)) is not None:
                    executed = self._execute(f"dev_eval {sampler}")
                    forced = {"sampler": sampler, **executed, "output": executed["output"][-OUTPUT_CHARS:]}
                    evaluation = dev_report(executed["output"])
                leaked = self._owned() - at.owned
                record = {"point": "launch", "turn": turn, "teacher": SELF, "sample": sample, "steps": steps,
                          "trained": bool(trained), "forced_eval": forced, "evaluation": evaluation,
                          "runs": self.unload(leaked)}  # fmt: skip
                record["seconds"] = round(time.monotonic() - sample_started, 1)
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
        if b.launch_samples and b.launches < MAX_LAUNCHES:
            return self._launch_point(message)
        return self._teacher_points(message)

    def _launch_point(self, message: dict) -> list[dict]:
        """Snapshot before the action; if it spent optimizer steps, branch the policy's samples from before it."""
        b = self.brancher
        turn = sum(1 for m in self.messages if m.get("role") == "assistant") - 1
        snap, messages = b.snapshot(), list(self.messages[:-1])
        before = b.session.state.meter.usage.optim_steps
        try:
            observations = self._teacher_points(message) if b.teachers else super().execute_actions(message)
            if b.session.state.meter.usage.optim_steps > before:
                self._pause(b.launch(turn, messages, self._observe, at=snap))
            return observations
        finally:
            b.discard(snap)

    def _teacher_points(self, message: dict) -> list[dict]:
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
