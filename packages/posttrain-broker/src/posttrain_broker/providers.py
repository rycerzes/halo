"""Chat-completion providers for teacher and base-model episodes, all reached through the OpenAI API.

`baseten` is Baseten's Model APIs; `azure_foundry` is Microsoft Foundry, whose `B10-*` deployments Baseten serves;
`openrouter` and `nebius` (Token Factory) are the other partner APIs. `deepinfra` and `together` serve models no
partner API has (Muse Glimmer). Each provider reads its key from the standard variable named below, and
`account_env` maps the team's per-person `.env` entries onto those names.
"""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass

from openai import OpenAI

AZURE_COGNITIVE_SCOPE = "https://cognitiveservices.azure.com"


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible endpoint: where it is, which variable holds its key, and which partner serves it."""

    name: str
    base_url: str
    key_variable: str
    partner: str
    max_tokens: int | None = None
    """Completion tokens to request when the provider's own default is too low for an agent turn, else None."""


PROVIDERS = {
    p.name: p
    for p in (
        Provider("baseten", "https://inference.baseten.co/v1", "BASETEN_API_KEY", "baseten"),
        # base_url comes from AZURE_FOUNDRY_ENDPOINT; without a key the az CLI's Entra token is used.
        Provider("azure_foundry", "", "AZURE_FOUNDRY_API_KEY", "baseten"),
        Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter"),
        Provider("nebius", "https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", "nebius"),
        # DeepInfra's Muse Glimmer endpoint caps completions at 16,384 tokens (OpenRouter's listing, 2026-12-05).
        Provider("deepinfra", "https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY", "", max_tokens=16384),
        Provider("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "", max_tokens=16384),
    )
}

# Team `.env` entry (TOKEN_<SERVICE>_<PERSON>) → the standard variables it fills.
_ACCOUNT_KEYS = {
    "BASETEN": ("BASETEN_API_KEY",),
    "NEBIUS": ("NEBIUS_API_KEY",),
    "OPENROUTER": ("OPENROUTER_API_KEY",),
    "DEEPINFRA": ("DEEPINFRA_API_KEY",),
    "TOGETHER": ("TOGETHER_API_KEY",),
    "TAVILY": ("TAVILY_API_KEY",),
    "WHITECIRCLE": ("WHITECIRCLE_API_KEY",),
    "HUGGINGFACE": ("HF_TOKEN",),
    "BREV": ("BREV_API_KEY",),
    "MODAL": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
}


def read_dotenv(path: str) -> dict[str, str]:
    """Return the `KEY=value` lines of a `.env` file, comments and blank lines skipped, values as written."""
    entries: dict[str, str] = {}
    with open(path) as handle:
        for line in handle:
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                entries[key] = value
    return entries


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def account_env(person: str, environ: dict[str, str]) -> dict[str, str]:
    """Return the standard variables filled from `person`'s `TOKEN_<SERVICE>_<PERSON>` entries; blanks are skipped.

    One pair of surrounding quotes is removed, since `docker run --env-file` would pass it on literally. A Modal entry holds `id:secret` and fills both Modal variables; a White Circle environment id is read from
    `WHITECIRCLE_ENVIRONMENT_ID_<PERSON>`.
    """
    person = person.upper()
    out: dict[str, str] = {}
    for service, targets in _ACCOUNT_KEYS.items():
        value = _unquote(environ.get(f"TOKEN_{service}_{person}", ""))
        if not value:
            continue
        if service == "MODAL":
            token_id, sep, secret = value.partition(":")
            if not sep or not token_id or not secret:
                raise ValueError(f"TOKEN_MODAL_{person} must be 'id:secret'")
            out.update(dict(zip(targets, (token_id, secret), strict=True)))
        else:
            out[targets[0]] = value
    if environment_id := _unquote(environ.get(f"WHITECIRCLE_ENVIRONMENT_ID_{person}", "")):
        out["WHITECIRCLE_ENVIRONMENT_ID"] = environment_id
    return out


def _azure_cli_token() -> str:
    result = subprocess.run(
        [
            "az",
            "account",
            "get-access-token",
            "--resource",
            AZURE_COGNITIVE_SCOPE,
            "--query",
            "accessToken",
            "-o",
            "tsv",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def build_client(provider_name: str, environ: dict[str, str] | None = None) -> OpenAI:
    """Return an OpenAI client for `provider_name`; raise if its endpoint or key is missing."""
    environ = os.environ if environ is None else environ
    provider = PROVIDERS[provider_name]
    base_url = provider.base_url
    if provider_name == "azure_foundry":
        endpoint = environ.get("AZURE_FOUNDRY_ENDPOINT", "").strip().rstrip("/")
        if not endpoint:
            raise ValueError(
                "set AZURE_FOUNDRY_ENDPOINT to the Foundry resource URL, e.g. https://<name>.cognitiveservices.azure.com"
            )
        base_url = f"{endpoint}/openai/v1"
    key = environ.get(provider.key_variable, "").strip()
    if not key and provider_name == "azure_foundry":
        key = _azure_cli_token()
    if not key:
        raise ValueError(f"{provider.key_variable} is empty")
    return OpenAI(base_url=base_url, api_key=key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one chat message to a provider and print the reply and usage.")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument("--model", required=True, help="Model id, or the deployment name on Azure Foundry")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("message")
    args = parser.parse_args()
    client = build_client(args.provider)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.message}],
        max_tokens=args.max_tokens,
    )
    print(json.dumps({"reply": response.choices[0].message.content, "usage": response.usage.model_dump()}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
