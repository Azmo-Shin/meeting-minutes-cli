import config


def test_ensure_dirs_creates_expected_subdirectories(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path / "01.data" / "01.raw_data")
    monkeypatch.setattr(config, "PRE_DATA_DIR", tmp_path / "01.data" / "02.pre_data")
    monkeypatch.setattr(config, "RES_DATA_DIR", tmp_path / "01.data" / "03.res_data")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "01.data" / "04.model")
    monkeypatch.setattr(config, "RESULT_DIR", tmp_path / "03.result")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "99.etc" / "logs")

    config.ensure_dirs()

    assert config.RAW_DATA_DIR.is_dir()
    assert config.PRE_DATA_DIR.is_dir()
    assert config.RES_DATA_DIR.is_dir()
    assert config.MODEL_DIR.is_dir()
    assert config.RESULT_DIR.is_dir()
    assert config.LOG_DIR.is_dir()
