import pytest
import torch

from component.artifact import FORMAT, LEGACY_FORMATS, VERSION, artifact_name, load_artifact


def _write(model_dir, fmt, version=VERSION, mode="w4a16"):
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"format": fmt, "version": version, "layers": {}, "dense_state": {}}, model_dir / artifact_name(mode))
    return model_dir


def test_default_format_round_trips(tmp_path):
    loaded = load_artifact(_write(tmp_path / "new", FORMAT))
    assert loaded["format"] == FORMAT == "sure_v1"


@pytest.mark.parametrize("fmt", sorted(LEGACY_FORMATS))
def test_legacy_format_still_loads(tmp_path, fmt):
    assert load_artifact(_write(tmp_path / "legacy", fmt))["format"] == fmt


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported artifact"):
        load_artifact(_write(tmp_path / "unknown", "other_format"))


def test_unknown_version_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported artifact"):
        load_artifact(_write(tmp_path / "version", FORMAT, version=VERSION + 1))
