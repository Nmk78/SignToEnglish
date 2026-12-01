"""The self-rating sidecar file: append-only, latest line wins, strict about its contents."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from signtoenglish.data.ratings import (
    RATINGS,
    RatingError,
    append_rating,
    check_rating,
    load_ratings,
    ratings_path,
    read_ratings,
)

WHEN = datetime.datetime(2026, 11, 21, 18, 0, tzinfo=datetime.UTC)


def test_path_is_outside_the_manifest_folder(tmp_path: Path) -> None:
    path = ratings_path(tmp_path / "data")
    assert path == tmp_path / "data" / "ratings" / "domain_ratings.jsonl"
    assert "manifests" not in path.parts


def test_missing_file_has_no_ratings(tmp_path: Path) -> None:
    assert read_ratings(tmp_path / "nope.jsonl") == []
    assert load_ratings(tmp_path / "nope.jsonl") == {}


def test_latest_rating_wins_and_history_is_kept(tmp_path: Path) -> None:
    path = ratings_path(tmp_path)
    append_rating(path, "s_t01_me_t01", "good", WHEN)
    append_rating(path, "s_t02_me_t01", "unsure", WHEN)
    append_rating(path, "s_t01_me_t01", "ok", WHEN + datetime.timedelta(minutes=5))
    assert load_ratings(path) == {"s_t01_me_t01": "ok", "s_t02_me_t01": "unsure"}
    history = read_ratings(path)
    assert [e.rating for e in history] == ["good", "unsure", "ok"]
    assert history[0].rated_at == "2026-11-21T18:00:00+00:00"


@pytest.mark.parametrize("value", ["great", "", "GOOD", "1"])
def test_unknown_rating_is_refused_and_nothing_written(tmp_path: Path, value: str) -> None:
    path = ratings_path(tmp_path)
    with pytest.raises(RatingError):
        append_rating(path, "s_t01_me_t01", value, WHEN)
    assert not path.exists()


def test_row_id_must_look_like_a_manifest_id(tmp_path: Path) -> None:
    with pytest.raises(RatingError):
        append_rating(ratings_path(tmp_path), "two words", "good", WHEN)
    with pytest.raises(RatingError):
        append_rating(ratings_path(tmp_path), "", "good", WHEN)


def test_a_damaged_line_is_reported_with_its_number(tmp_path: Path) -> None:
    path = ratings_path(tmp_path)
    append_rating(path, "s_t01_me_t01", "good", WHEN)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"row_id": "x", "rating": "fantastic", "rated_at": "now"}\n')
    with pytest.raises(RatingError, match=":2:"):
        read_ratings(path)


def test_check_rating_accepts_exactly_the_three_values() -> None:
    assert RATINGS == ("good", "ok", "unsure")
    for value in RATINGS:
        assert check_rating(value) == value
