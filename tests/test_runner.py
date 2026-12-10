import json
import sys
import types

import pytest

import runner


def test_parse_target_variants():
    assert runner.parse_target(None) is None
    assert runner.parse_target("") is None
    assert runner.parse_target(3) == [3]
    assert runner.parse_target("0,1, 2") == [0, 1, 2]
    assert runner.parse_target([4, "5"]) == [4, 5]


def test_resolve_config_path_errors(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        runner.resolve_config_path(missing)

    with pytest.raises(ValueError):
        runner.resolve_config_path(tmp_path)


def test_load_config(tmp_path):
    config_path = tmp_path / "cfg.json"
    expected = {"methods": [], "explain_methods": []}
    config_path.write_text(json.dumps(expected), encoding="utf-8")
    assert runner.load_config(config_path) == expected


def test_run_pipeline_single_process(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.json"
    config_path.write_text('{"methods": [], "explain_methods": []}', encoding="utf-8")

    state = {}

    class DummyPipeline:
        def __init__(self, model=None, jsonpath=None, chekpoint=None):
            state["init"] = {"model": model, "jsonpath": jsonpath, "chekpoint": chekpoint}

        def interpret_explain(self, **kwargs):
            state["kwargs"] = kwargs

    monkeypatch.setitem(sys.modules, "pipeline", types.SimpleNamespace(Pipeline=DummyPipeline))

    runner.run_pipeline(
        config_path=config_path,
        tag="run_tag",
        target="1,2",
        output_path="out_dir",
        checkpoint="ckpt.pth",
        multi_process=False,
    )

    assert state["init"]["chekpoint"] == "ckpt.pth"
    assert state["kwargs"]["tag"] == "run_tag"
    assert state["kwargs"]["target"] == [1, 2]
    assert state["kwargs"]["output_path"] == "out_dir"


def test_run_pipeline_multi_process(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.json"
    config_path.write_text('{"methods": [], "explain_methods": []}', encoding="utf-8")

    state = {}

    class DummyPipelineMulti:
        def __init__(self, model=None, jsonpath=None, chekpoint=None):
            state["init"] = {"model": model, "jsonpath": jsonpath, "chekpoint": chekpoint}

        def interpret_explain(self, **kwargs):
            state["kwargs"] = kwargs

    monkeypatch.setitem(
        sys.modules, "pipeline_wrapper", types.SimpleNamespace(Pipeline_multi_process=DummyPipelineMulti)
    )

    runner.run_pipeline(
        config_path=config_path,
        tag="run_tag",
        target=None,
        output_path=None,
        checkpoint=None,
        multi_process=True,
    )

    assert "target" not in state["kwargs"]
    assert state["kwargs"]["tag"] == "run_tag"
