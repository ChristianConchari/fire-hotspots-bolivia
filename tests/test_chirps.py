# Author: Christian Ricardo Conchari Cabrera (a1504)
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, TiffImagePlugin

from fires.chirps import NODATA, PIXEL_SCALE, TIEPOINT, area_mean, monthly_area_means
from fires.download import read_chirps
from fires.weekly import add_precip, precip_accumulations


def _monthly(values: list[float], start: str = "2011-01-01") -> pd.DataFrame:
    return pd.DataFrame({"month": pd.date_range(start, periods=len(values), freq="MS"), "precip_mm": values})


def _write_tif_gz(path: Path, values: np.ndarray) -> None:
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[PIXEL_SCALE] = (1.0, 1.0, 0.0)
    tags[TIEPOINT] = (0.0, 0.0, 0.0, 0.0, 4.0, 0.0)  # north-west corner at (0°E, 4°N)
    tags.tagtype[PIXEL_SCALE] = tags.tagtype[TIEPOINT] = 12  # DOUBLE
    buf = io.BytesIO()
    Image.fromarray(values.astype(np.float32)).save(buf, format="TIFF", tiffinfo=tags)
    path.write_bytes(gzip.compress(buf.getvalue()))


def test_read_chirps_parses_and_sorts(tmp_path: Path) -> None:
    f = tmp_path / "chirps.csv"
    f.write_text("month,precip_mm\n2011-02,150.5\n2011-01,200\n")
    df = read_chirps(f)
    assert df.columns.tolist() == ["month", "precip_mm"]
    assert df["month"].tolist() == [pd.Timestamp("2011-01-01"), pd.Timestamp("2011-02-01")]
    assert df["precip_mm"].tolist() == [200.0, 150.5]


def test_area_mean_uses_only_cells_inside_polygon(tmp_path: Path) -> None:
    # 4x4 grid of 1° cells; the square covers the cells centred at x, y in {1.5, 2.5}.
    values = np.full((4, 4), 1000.0)
    values[1:3, 1:3] = [[10, 10], [30, 30]]
    raster = tmp_path / "m.tif.gz"
    _write_tif_gz(raster, values)
    boundary = tmp_path / "b.geojson"
    boundary.write_text(
        '{"features": [{"geometry": {"type": "Polygon",'
        ' "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]}}]}'
    )
    df = monthly_area_means({pd.Timestamp("2011-01-01"): raster}, boundary)
    w_north, w_south = np.cos(np.radians([2.5, 1.5]))
    assert df["precip_mm"].item() == pytest.approx((10 * w_north + 30 * w_south) / (w_north + w_south))


def test_area_mean_skips_nodata_but_rejects_large_gaps() -> None:
    mask = np.ones((1, 40), dtype=bool)
    values = np.full((1, 40), 5.0)
    values[0, 0] = NODATA
    assert area_mean(values, mask, np.array([0.0])) == 5.0
    values[0, :10] = NODATA
    with pytest.raises(ValueError):
        area_mean(values, mask, np.array([0.0]))


def test_accumulations_are_trailing_sums_without_future_months() -> None:
    values = [float(v) for v in range(1, 13)]
    acc = precip_accumulations(_monthly(values))
    assert acc.loc["2011-06-01"].tolist() == [6.0, 15.0, 21.0]
    assert acc["precip_3m"].isna().sum() == 2
    assert acc["precip_6m"].isna().sum() == 5
    changed = precip_accumulations(_monthly(values[:6] + [999.0] * 6))
    pd.testing.assert_frame_equal(acc.loc[:"2011-06-01"], changed.loc[:"2011-06-01"])


def test_accumulations_reject_missing_month() -> None:
    with pytest.raises(ValueError):
        precip_accumulations(_monthly([1.0, 2.0, 3.0, 4.0]).drop(index=1))


def test_precip_joins_by_month_of_thursday() -> None:
    # Weeks of Mon 2011-06-27 (Thu 30 June) and Mon 2011-08-29 (Thu 1 September).
    weekly = pd.DataFrame(
        {"hotspots": [1.0, 2.0]}, index=pd.DatetimeIndex(["2011-06-27", "2011-08-29"], name="week")
    )
    out = add_precip(weekly, _monthly([float(v) for v in range(1, 10)]))
    assert out["precip_mm"].tolist() == [6.0, 9.0]
    assert out["precip_3m"].tolist() == [15.0, 24.0]
    assert out["precip_6m"].tolist() == [21.0, 39.0]
