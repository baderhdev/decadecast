from __future__ import annotations

import io

import numpy as np
import pytest

from decadecast import data


def test_read_shiller_renames_and_scales(tmp_path, csv_text, monkeypatch):
    monkeypatch.setattr(data, "LAST_MONTH", "2100-01")
    path = tmp_path / "s.csv"
    path.write_text(csv_text)
    frame = data.read_shiller(path)
    assert list(frame.columns) == ["price", "dividend", "earnings", "cpi", "long_yield"]
    assert str(frame.index[0]) == "1871-01"
    assert frame["long_yield"].iloc[0] == pytest.approx(0.0532)
    data.validate(frame)  # a trailing gap in dividends is allowed


def test_validate_rejects_gap_before_the_tail(toy_frame):
    broken = toy_frame.copy()
    broken.iloc[10, broken.columns.get_loc("dividend")] = np.nan
    with pytest.raises(ValueError, match="dividend"):
        data.validate(broken)


def test_validate_rejects_missing_month_and_bad_price(toy_frame):
    with pytest.raises(ValueError, match="consecutive"):
        data.validate(toy_frame.drop(toy_frame.index[5]))
    bad = toy_frame.copy()
    bad.iloc[3, bad.columns.get_loc("price")] = 0.0
    with pytest.raises(ValueError, match="price"):
        data.validate(bad)


def test_download_rejects_wrong_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the file"))
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(tmp_path)
    assert not (tmp_path / data.FILE_NAME).exists()


def test_published_file_if_present():
    path = data.DEFAULT_DATA_DIR / data.FILE_NAME
    if not path.exists():
        pytest.skip("run `uv run decadecast` once to download the data")
    frame = data.load()
    assert str(frame.index[0]) == data.FIRST_MONTH
    assert str(frame.index[-1]) == data.LAST_MONTH
    assert len(frame) == 1871
