"""The signer's own rating of each kept take: good, ok, or unsure.

Ratings are written by the recording studio (`s2e studio`): after each take the signer
keeps it with a rating or redoes it, and can change the rating later in the studio's
library. They are self-assessments, not labels: nothing here says what a take contains,
and the text a model learns from is still the manifest row's `text`.

The file is `<data_root>/ratings/domain_ratings.jsonl`, one JSON object per line, appended
and never rewritten. A later line for the same row replaces an earlier one, so a change of
mind is one more line and the history stays readable. It lives outside `manifests/` so
that `s2e manifest validate` and the split builder never read it as a manifest.

How ratings are used in training (for example, leaving out "unsure" takes) is decided with
the training design (CLAUDE.md, stop point 3). Until then nothing reads them except the
studio.
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RatingValue = Literal["good", "ok", "unsure"]
RATINGS: tuple[RatingValue, ...] = ("good", "ok", "unsure")
RATINGS_DIR = "ratings"


class RatingError(ValueError):
    pass


@dataclass(frozen=True)
class Rating:
    row_id: str
    rating: RatingValue
    rated_at: str  # ISO 8601 with timezone


def ratings_path(data_root: str | Path, dataset: str = "domain") -> Path:
    return Path(data_root) / RATINGS_DIR / f"{dataset}_ratings.jsonl"


def check_rating(value: str) -> RatingValue:
    if value not in RATINGS:
        raise RatingError(f"rating must be one of {', '.join(RATINGS)}, not {value!r}")
    return value


def append_rating(
    path: str | Path, row_id: str, rating: str, now: datetime.datetime | None = None
) -> Rating:
    """Record `rating` for `row_id` and flush it to disk."""
    if not row_id or any(c.isspace() for c in row_id):
        raise RatingError(f"row id {row_id!r} is not a manifest row id")
    entry = Rating(
        row_id,
        check_rating(rating),
        (now or datetime.datetime.now(datetime.UTC)).isoformat(timespec="seconds"),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {"row_id": entry.row_id, "rating": entry.rating, "rated_at": entry.rated_at},
        ensure_ascii=False,
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return entry


def read_ratings(path: str | Path) -> list[Rating]:
    """Every line of the file in order. A missing file has no ratings."""
    path = Path(path)
    if not path.is_file():
        return []
    entries: list[Rating] = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                entries.append(
                    Rating(str(data["row_id"]), check_rating(data["rating"]), str(data["rated_at"]))
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise RatingError(f"{path}:{number}: not a rating line ({exc})") from exc
    return entries


def latest_ratings(entries: Iterable[Rating]) -> dict[str, RatingValue]:
    """Row id -> its most recent rating."""
    latest: dict[str, RatingValue] = {}
    for entry in entries:
        latest[entry.row_id] = entry.rating
    return latest


def load_ratings(path: str | Path) -> dict[str, RatingValue]:
    return latest_ratings(read_ratings(path))
