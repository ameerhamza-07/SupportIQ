
import pytest

from dataclasses import FrozenInstanceError

from backend.services.llm_config import (
    GenerationConfig,
    DEFAULT_GENERATION_CONFIG
)


def test_default_generation_config():

    config = DEFAULT_GENERATION_CONFIG

    assert config.temperature == 0.2

    assert config.max_output_tokens == 512

    assert config.top_p is None

    assert config.top_k is None


def test_default_serialization():

    config = DEFAULT_GENERATION_CONFIG

    assert config.to_dict() == {
        "temperature": 0.2,
        "max_output_tokens": 512
    }


def test_custom_generation_config():

    config = GenerationConfig(
        temperature=0.5,
        max_output_tokens=256,
        top_p=0.9,
        top_k=20
    )

    assert config.to_dict() == {
        "temperature": 0.5,
        "max_output_tokens": 256,
        "top_p": 0.9,
        "top_k": 20
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": True},
        {"max_output_tokens": 0},
        {"max_output_tokens": -1},
        {"max_output_tokens": 2.5},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_k": 0},
        {"top_k": 2.5}
    ]
)
def test_invalid_generation_config(kwargs):

    with pytest.raises(ValueError):

        GenerationConfig(**kwargs)


def test_configuration_is_immutable():

    config = GenerationConfig()

    with pytest.raises(FrozenInstanceError):

        config.temperature = 0.9
