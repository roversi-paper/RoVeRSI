"""Records on disk."""
import math

import pytest

from roversi.store import read, write


def test_records_are_utf8_json_with_lf_line_endings(tmp_path):
    value = {"text": "Gift cards: deny — Zoë", "rows": [1, 2.5, None, True]}
    write(tmp_path / "a" / "r.json", value)
    data = (tmp_path / "a" / "r.json").read_bytes()
    assert b"\r\n" not in data and "Zoë".encode("utf-8") in data
    assert read(tmp_path / "a" / "r.json") == value
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["r.json"]


def test_text_utf8_cannot_encode_is_kept(tmp_path):
    value = {"text": "half a pair: \ud83d"}
    write(tmp_path / "r.json", value)
    assert read(tmp_path / "r.json") == value


def test_non_finite_numbers_are_refused_and_nothing_is_left_behind(tmp_path):
    with pytest.raises(ValueError):
        write(tmp_path / "r.json", {"x": math.nan})
    assert list(tmp_path.iterdir()) == []
