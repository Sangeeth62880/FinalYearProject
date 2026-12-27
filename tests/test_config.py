from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from assistant.config import Config, ConfigError


def test_defaults(tmp_path):
    config = Config.from_env({"ASSISTANT_ROOTS": str(tmp_path)})
    assert config == Config(
        model=None,
        roots=(tmp_path.resolve(),),
        ollama_url="http://localhost:11434",
        allow_open=False,
        data_dir=Path("~/.local/share/assistant").expanduser().resolve(),
        num_ctx=4096,
    )


def test_config_is_frozen(tmp_path):
    config = Config.from_env({"ASSISTANT_ROOTS": str(tmp_path)})
    with pytest.raises(FrozenInstanceError):
        config.allow_open = True


def test_all_values_set(tmp_path):
    config = Config.from_env({
        "ASSISTANT_MODEL": "some-model",
        "ASSISTANT_ROOTS": str(tmp_path),
        "ASSISTANT_OLLAMA_URL": "http://localhost:9999",
        "ASSISTANT_ALLOW_OPEN": "1",
        "ASSISTANT_DATA_DIR": str(tmp_path / "data"),
        "ASSISTANT_NUM_CTX": "2048",
    })
    assert config == Config("some-model", (tmp_path.resolve(),), "http://localhost:9999", True,
                            (tmp_path / "data").resolve(), 2048)


def test_env_defaults_to_os_environ(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSISTANT_ROOTS", str(tmp_path))
    assert Config.from_env().roots == (tmp_path.resolve(),)


def test_two_roots(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert Config.from_env({"ASSISTANT_ROOTS": f"{a}:{b}"}).roots == (a.resolve(), b.resolve())


def test_empty_root_parts_are_ignored(tmp_path):
    assert Config.from_env({"ASSISTANT_ROOTS": f":{tmp_path}:"}).roots == (tmp_path.resolve(),)


def test_root_expands_home_and_resolves_symlinks(tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert Config.from_env({"ASSISTANT_ROOTS": "~/link"}).roots == ((tmp_path / "real").resolve(),)


@pytest.mark.parametrize("env", [{}, {"ASSISTANT_ROOTS": ""}, {"ASSISTANT_ROOTS": ":"}])
def test_missing_root(env):
    with pytest.raises(ConfigError, match="ASSISTANT_ROOTS is required"):
        Config.from_env(env)


def test_non_existent_root(tmp_path):
    with pytest.raises(ConfigError, match="not an existing directory"):
        Config.from_env({"ASSISTANT_ROOTS": f"{tmp_path}:{tmp_path / 'nope'}"})


def test_root_that_is_a_file(tmp_path):
    file = tmp_path / "file.txt"
    file.touch()
    with pytest.raises(ConfigError, match="not an existing directory"):
        Config.from_env({"ASSISTANT_ROOTS": str(file)})


@pytest.mark.parametrize("value", ["true", "0", "", "yes", " 1", "01"])
def test_allow_open_is_false_unless_exactly_one(tmp_path, value):
    env = {"ASSISTANT_ROOTS": str(tmp_path), "ASSISTANT_ALLOW_OPEN": value}
    assert Config.from_env(env).allow_open is False


@pytest.mark.parametrize("value", ["abc", "0", "-1"])
def test_invalid_num_ctx(tmp_path, value):
    with pytest.raises(ConfigError, match="ASSISTANT_NUM_CTX"):
        Config.from_env({"ASSISTANT_ROOTS": str(tmp_path), "ASSISTANT_NUM_CTX": value})
