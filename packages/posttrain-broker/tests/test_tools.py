from dataclasses import fields
from typing import get_args

import pytest
from posttrain_broker.tools import (
    TOOLS,
    LossFn,
    RewardWeights,
    RunConfig,
    ToolError,
    apply_config_update,
    validate_run_config,
)

TIERS = (1, 2, 3)


def test_tool_names_are_unique_and_schemas_are_closed_objects():
    names = [tool.name for tool in TOOLS]
    assert len(names) == len(set(names))
    for tool in TOOLS:
        assert tool.parameters["type"] == "object"
        assert tool.parameters["additionalProperties"] is False
        assert set(tool.parameters["required"]) <= set(tool.parameters["properties"])


def test_configure_schema_covers_every_run_setting():
    configure = next(tool for tool in TOOLS if tool.name == "configure")
    properties = configure.parameters["properties"]
    assert set(properties) == {f.name for f in fields(RunConfig)}
    assert set(properties["reward"]["properties"]) == {f.name for f in fields(RewardWeights)}
    assert properties["loss_fn"]["enum"] == list(get_args(LossFn))


def test_defaults_are_valid():
    validate_run_config(RunConfig(), TIERS)


def test_update_changes_only_named_settings():
    config = apply_config_update(RunConfig(), {"learning_rate": 2e-5, "reward": {"format": 0.2}}, False, TIERS)
    assert config.learning_rate == 2e-5
    assert config.reward == RewardWeights(correct=1.0, format=0.2)
    assert config.group_size == RunConfig().group_size


@pytest.mark.parametrize(
    "update",
    [
        {"loss_fn": "gspo"},
        {"learning_rate": 1.0},
        {"group_size": 1},
        {"lora_rank": 12},
        {"tier": 9},
        {"reward": {"correct": 2.0}},
        {"reward": {"bonus": 1.0}},
        {"warmup": 10},
    ],
)
def test_invalid_updates_are_refused_as_data(update):
    with pytest.raises(ToolError) as caught:
        apply_config_update(RunConfig(), update, False, TIERS)
    assert caught.value.as_result()["error"] == "invalid_argument"


def test_lora_rank_is_frozen_after_training_starts():
    with pytest.raises(ToolError) as caught:
        apply_config_update(RunConfig(), {"lora_rank": 16}, True, TIERS)
    assert caught.value.error_type == "frozen_setting"
    assert apply_config_update(RunConfig(), {"lora_rank": 16}, False, TIERS).lora_rank == 16
