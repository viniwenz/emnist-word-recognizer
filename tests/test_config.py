from emnist_ocr import config


def test_paths_point_inside_repo() -> None:
    assert (config.ROOT_DIR / "pyproject.toml").exists()
    assert config.MODELS_DIR.parent == config.ROOT_DIR


def test_constants() -> None:
    assert config.IMG_SIZE == 28
    assert config.NUM_CLASSES == 47
