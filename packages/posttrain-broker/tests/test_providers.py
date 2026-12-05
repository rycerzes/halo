import pytest
from posttrain_broker.providers import PROVIDERS, account_env, build_client, read_dotenv


def test_account_env_maps_one_person_and_splits_modal():
    environ = {
        "TOKEN_MODAL_ALICE": '"ak-1:as-2"',
        "TOKEN_HUGGINGFACE_ALICE": "'hf_x'",
        "TOKEN_BREV_ALICE": "brev_k",
        "TOKEN_OPENROUTER_ALICE": " ",
        "TOKEN_NEBIUS_BOB": "nb",
        "TOKEN_DEEPINFRA_ALICE": "di",
        "TOKEN_TOGETHER_ALICE": "tg",
        "WHITECIRCLE_ENVIRONMENT_ID_ALICE": "env-1",
    }
    assert account_env("alice", environ) == {
        "MODAL_TOKEN_ID": "ak-1",
        "MODAL_TOKEN_SECRET": "as-2",
        "HF_TOKEN": "hf_x",
        "BREV_API_KEY": "brev_k",
        "DEEPINFRA_API_KEY": "di",
        "TOGETHER_API_KEY": "tg",
        "WHITECIRCLE_ENVIRONMENT_ID": "env-1",
    }


def test_modal_entry_without_secret_is_refused():
    with pytest.raises(ValueError, match="id:secret"):
        account_env("alice", {"TOKEN_MODAL_ALICE": "ak-only"})


def test_build_client_needs_a_key_and_the_foundry_endpoint():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_client("openrouter", {})
    with pytest.raises(ValueError, match="AZURE_FOUNDRY_ENDPOINT"):
        build_client("azure_foundry", {"AZURE_FOUNDRY_API_KEY": "k"})
    client = build_client(
        "azure_foundry",
        {"AZURE_FOUNDRY_ENDPOINT": "https://x.cognitiveservices.azure.com/", "AZURE_FOUNDRY_API_KEY": "k"},
    )
    assert str(client.base_url) == "https://x.cognitiveservices.azure.com/openai/v1/"


def test_baseten_and_foundry_both_count_as_baseten():
    assert PROVIDERS["baseten"].partner == PROVIDERS["azure_foundry"].partner == "baseten"


def test_read_dotenv_keeps_values_as_written(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# note\nA="x=y"\n\nB=\n')
    assert read_dotenv(str(path)) == {"A": '"x=y"', "B": ""}
