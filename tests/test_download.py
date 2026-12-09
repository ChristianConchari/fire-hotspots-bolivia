# Author: Christian Ricardo Conchari Cabrera (a1504)
import io
import urllib.error
from pathlib import Path

import pytest

from fires import download
from fires.download import read_oni

SAMPLE = """ SEAS  YR   TOTAL   ANOM
  NDJ 1999  24.90  -1.66
  DJF 2000  24.71  -1.65
  JFM 2000  25.05  -1.41
"""


def test_read_oni_assigns_centre_month(tmp_path: Path) -> None:
    f = tmp_path / "oni.ascii.txt"
    f.write_text(SAMPLE)
    df = read_oni(f)
    assert df["month"].dt.strftime("%Y-%m").tolist() == ["1999-12", "2000-01", "2000-02"]
    assert df["oni"].tolist() == [-1.66, -1.65, -1.41]


def test_fetch_retries_after_too_many_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
        return io.BytesIO(b"data")

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    monkeypatch.setattr(download, "ROOT", tmp_path)
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "manifest.json")
    dest = download.fetch("https://example.org/f.txt", tmp_path / "f.txt")
    assert dest.read_bytes() == b"data"
    assert len(calls) == 2
