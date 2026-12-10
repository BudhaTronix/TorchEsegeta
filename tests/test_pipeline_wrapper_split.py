import importlib
import sys
import types


def _install_pipeline_wrapper_stubs(monkeypatch):
    fake_pipeline = types.ModuleType("pipeline")
    fake_pipeline.Pipeline = object

    fake_matplotlib = types.ModuleType("matplotlib")
    fake_pyplot = types.ModuleType("matplotlib.pyplot")
    fake_pyplot.switch_backend = lambda *_args, **_kwargs: None
    fake_matplotlib.pyplot = fake_pyplot

    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)
    monkeypatch.setitem(sys.modules, "matplotlib", fake_matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_pyplot)


def test_share_gpu_split(monkeypatch):
    _install_pipeline_wrapper_stubs(monkeypatch)

    if "pipeline_wrapper" in sys.modules:
        del sys.modules["pipeline_wrapper"]
    wrapper_module = importlib.import_module("pipeline_wrapper")

    obj = wrapper_module.Pipeline_multi_process.__new__(wrapper_module.Pipeline_multi_process)
    config = {
        "share_gpu_threads": 2,
        "methods": [
            {"use": True, "share_gpu": True},
            {"use": True, "share_gpu": True},
            {"use": True, "share_gpu": True},
            {"use": True, "share_gpu": True},
        ],
        "explain_methods": [],
    }

    split_configs = obj.share_gpu_split(config)
    assert len(split_configs) == 2
    assert len(split_configs[0]["methods"]) == 2
    assert len(split_configs[1]["methods"]) == 2
