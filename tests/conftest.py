import pytest


@pytest.fixture(autouse=True)
def no_real_replays(monkeypatch, tmp_path):
    """Tests never see, or add to, the matches somebody collected on this computer."""
    from frs_ai import cli, human
    monkeypatch.setattr(human, "REPLAYS", tmp_path / "replays")
    monkeypatch.setattr(cli, "REPLAYS", tmp_path / "replays")
