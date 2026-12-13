"""The episode env as Harbor tasks, runnable through OpenEnv's `harbor_env` (handoff `sourasish-harbor-env.md`).

Beside the judged path, not instead of it: `evaluate.py` and `deploy/judge/eval_modal.sh` stay what the judges run.
Everything here reuses the episode code unchanged:

- `sidecar.py` runs `EpisodeSession` (workspace, metered TuFT proxy, broker API, scorer) in the task's `broker`
  compose service, the only place that holds TuFT's key and can produce hidden items;
- `agent.py` is a host-side Harbor agent that runs `run.make_agent` (our `agent.yaml`, sampling, history trimming,
  the budget line) and runs each command the way the judged Modal sandbox does (`RemoteSandbox.execute`);
- `export.py` writes the task folders (one per setting and seed);
- `pbctl.py` is the standard-library client the verifier and the oracle use to reach the sidecar.

Harbor and OpenEnv are not dependencies of this package: install them beside it (`pip install "openenv[harbor]"`).
"""
