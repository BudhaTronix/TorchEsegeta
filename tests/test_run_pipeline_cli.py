import run_pipeline as cli


def test_main_success(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.json"
    config_path.write_text("{}", encoding="utf-8")

    called = {}

    def fake_run_pipeline(**kwargs):
        called.update(kwargs)

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    code = cli.main(["--config", str(config_path), "--tag", "abc", "--target", "0"])

    assert code == 0
    assert called["config_path"] == str(config_path)
    assert called["tag"] == "abc"
    assert called["target"] == "0"


def test_main_failure(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.json"
    config_path.write_text("{}", encoding="utf-8")

    def fake_run_pipeline(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    code = cli.main(["--config", str(config_path), "--tag", "abc"])
    assert code == 1
