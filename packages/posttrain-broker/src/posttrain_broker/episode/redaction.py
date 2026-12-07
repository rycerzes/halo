"""Secrets an episode must never show, and the blanking that keeps them out of everything that leaves the sandbox.

Three layers use this module (the Dec 6 leak passed the first one, a sandbox that inherited the broker's
environment, and nothing behind it caught the keys):

1. `take_secrets` moves every secret-looking variable out of the process environment into a dict, so no child
   process inherits it and `/proc/<pid>/environ` of the broker shows nothing.
2. `redact_value` blanks the exact secret values out of each command's output before the agent, the model
   provider or the trajectory sees it (`session.BudgetedEnvironment`).
3. `python -m posttrain_broker.episode.redaction <path>...` blanks them out of an episode's files before a worker
   uploads them, reading the values from its own environment; it prints counts, never values. It then exits non-zero
   naming any file whose bytes still hold a value (a binary file), so the worker uploads nothing but the status.
"""

import os
import re
import sys
from collections.abc import Iterable, MutableMapping
from pathlib import Path

from posttrain_broker.episode.workspace import SANDBOX_API_KEY

SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
MIN_LENGTH = 12
"""Shorter values (flags, ids) would blank ordinary text; every real key we hold is longer."""
REDACTED = "[REDACTED]"
_TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".log", ".md", ".py", ".sh", ".yaml", ".yml", ".csv", ""}


def is_secret(name: str, value: str) -> bool:
    return bool(SECRET_NAME.search(name)) and len(value.strip()) >= MIN_LENGTH and value.strip() != SANDBOX_API_KEY


def take_secrets(environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Remove every secret-looking variable from `environ` (default: this process's) and return them."""
    environ = os.environ if environ is None else environ
    taken = {name: value.strip() for name, value in list(environ.items()) if is_secret(name, value)}
    for name in taken:
        del environ[name]
    return taken


def secret_values(values: Iterable[str]) -> tuple[str, ...]:
    """Distinct values long enough to blank, longest first so a key containing another is blanked whole."""
    return tuple(sorted({v for v in values if v and len(v) >= MIN_LENGTH and v != SANDBOX_API_KEY}, key=len)[::-1])


def redact(text: str, values: tuple[str, ...]) -> tuple[str, int]:
    count = 0
    for value in values:
        if value in text:
            count += text.count(value)
            text = text.replace(value, REDACTED)
    return text, count


def redact_value(obj, values: tuple[str, ...]):
    """`obj` with every secret value blanked in its strings, recursively through dicts, lists and tuples."""
    if not values:
        return obj
    if isinstance(obj, str):
        return redact(obj, values)[0]
    if isinstance(obj, dict):
        return {key: redact_value(item, values) for key, item in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_value(item, values) for item in obj)
    return obj


def redact_tree(paths: Iterable[Path], values: tuple[str, ...]) -> tuple[int, int]:
    """Blank the values in every text file under `paths`, in place. Returns (files changed, values blanked)."""
    files_changed = blanked = 0
    for path in paths:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            if file.suffix not in _TEXT_SUFFIXES:
                continue
            try:
                text = file.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            new, count = redact(text, values)
            if count:
                file.write_text(new)
                files_changed += 1
                blanked += count
    return files_changed, blanked


def files_with_secrets(paths: Iterable[Path], values: tuple[str, ...]) -> list[Path]:
    """Files under `paths` whose bytes still hold a secret value: binary files, which `redact_tree` does not edit, or
    a text file it could not decode. Checked after `redact_tree`, so an upload of the whole episode folder fails closed."""
    needles = [value.encode() for value in values]
    found = []
    for path in paths:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            try:
                data = file.read_bytes()
            except OSError:
                continue
            if any(needle in data for needle in needles):
                found.append(file)
    return found


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        sys.exit("usage: python -m posttrain_broker.episode.redaction <file or directory>...")
    values = secret_values(value for name, value in os.environ.items() if is_secret(name, value))
    existing = [p for p in paths if p.exists()]
    files_changed, blanked = redact_tree(existing, values)
    print(f"REDACTED values_known={len(values)} files_changed={files_changed} occurrences={blanked}")  # noqa: T201
    left = files_with_secrets(existing, values)
    if left:
        sys.exit("UNREDACTED secret values remain in: " + ", ".join(str(f) for f in left))


if __name__ == "__main__":
    main()
