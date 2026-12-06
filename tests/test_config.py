from emnist_ocr import config


def test_paths_point_inside_repo() -> None:
    assert (config.ROOT_DIR / "pyproject.toml").exists()
    assert config.MODELS_DIR.parent == config.ROOT_DIR


def test_constants() -> None:
    assert config.IMG_SIZE == 28
    assert config.NUM_CLASSES == 47


def test_classes_mapping() -> None:
    assert len(config.CLASSES) == config.NUM_CLASSES
    assert len(set(config.CLASSES)) == config.NUM_CLASSES
    assert config.CLASSES[0] == "0"
    assert config.CLASSES[10] == "A"
    assert config.CLASSES[36] == "a"
    assert config.CLASSES[-1] == "t"
