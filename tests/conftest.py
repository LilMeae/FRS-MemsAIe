import pytest


@pytest.fixture(autouse=True)
def no_real_replays(monkeypatch, tmp_path):
    """Tests never see, or add to, the matches somebody collected on this computer."""
    from frs_ai import cli, human
    monkeypatch.setattr(human, "REPLAYS", tmp_path / "replays")
    monkeypatch.setattr(cli, "REPLAYS", tmp_path / "replays")


@pytest.fixture(autouse=True)
def no_real_training(monkeypatch, tmp_path):
    """A test that forgets to replace the windows fails here, instead of playing on the site and training real models."""
    from frs_ai import browser, train

    async def refuse(self):
        raise SystemExit("a test tried to open a real window")
    monkeypatch.setattr(browser.Window, "connect", refuse)
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")


@pytest.fixture(autouse=True)
def no_real_logs(monkeypatch, tmp_path):
    """Logs of made-up matches do not end up among, or push out, those of real ones."""
    from frs_ai import thoughts
    monkeypatch.setattr(thoughts, "LOGS", tmp_path / "thoughts")
