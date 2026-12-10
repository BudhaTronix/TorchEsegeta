import importlib
import logging
import sys
import types


def _install_utils_stubs(monkeypatch):
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.max = max
    fake_numpy.min = min

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda *args, **kwargs: {}

    fake_lucent = types.ModuleType("lucent")
    fake_modelzoo = types.ModuleType("lucent.modelzoo")
    fake_util = types.ModuleType("lucent.modelzoo.util")
    fake_util.get_model_layers = lambda model: []

    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "lucent", fake_lucent)
    monkeypatch.setitem(sys.modules, "lucent.modelzoo", fake_modelzoo)
    monkeypatch.setitem(sys.modules, "lucent.modelzoo.util", fake_util)


def test_get_logger_does_not_duplicate_handlers(monkeypatch, tmp_path):
    _install_utils_stubs(monkeypatch)

    if "utils" in sys.modules:
        del sys.modules["utils"]
    utils = importlib.import_module("utils")

    log_file = tmp_path / "app.log"
    logger_name = "test_logger_single_handler"

    logger = utils.get_logger(logger_name, str(log_file), logging.INFO)
    logger = utils.get_logger(logger_name, str(log_file), logging.INFO)

    file_handlers = [handler for handler in logger.handlers if isinstance(handler, logging.FileHandler)]
    assert len(file_handlers) == 1
