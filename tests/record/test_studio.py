"""`s2e studio`: the real `Recorder`, H.264 writer, manifests, ratings, and validator, driven
through the studio the way the page drives it, with paced generated frames standing in for
the camera. The page itself (buttons, video playback in Safari) is left to the user's trial.

The sentence list is a made-up miniature; its `asl` / `source` strings are placeholders.
"""

from __future__ import annotations

import datetime
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from signtoenglish import cli
from signtoenglish.data.manifest import load_clip_rows, load_continuous_rows, manifest_path
from signtoenglish.data.ratings import load_ratings, ratings_path
from signtoenglish.record.recorder import Frame
from signtoenglish.record.studio import Studio, StudioError, StudioOptions, create_studio_app

MINI = """
domain: mini
sign_language: ase
text_language: en
vocabulary:
  - {id: X1}
  - {id: X2}
  - {id: "NO"}
sentences:
  - {id: a1, role: train, text: "First sentence.", signs: [X1, X2], asl: "PLACEHOLDER", source: "placeholder"}
  - {id: a2, role: train, text: "Second sentence.", signs: [X1, X2, "NO"], asl: null, source: null}
  - {id: a3, role: train, text: "Third sentence.", signs: [X2, X1], asl: null, source: null}
  - {id: b1, role: unseen_test, text: "Fourth sentence?", signs: [X1, X2], asl: null, source: null}
  - {id: b2, role: unseen_test, text: "Fifth sentence?", signs: [X2], asl: null, source: null}
"""  # noqa: E501

TOKEN = "test-token"
TODAY = datetime.date(2026, 11, 21)
State = dict[str, Any]


@pytest.fixture
def studio(tmp_path: Path, tools: Any) -> Iterator[Studio]:
    sentences = tmp_path / "sentences.yaml"
    sentences.write_text(MINI, encoding="utf-8")

    class PacedSource(tools.source_cls):  # type: ignore[name-defined,misc]
        """Generated frames, a little slower than real time allows, like a camera."""

        def read(self) -> Frame | None:
            time.sleep(0.002)
            frame: Frame | None = super().read()
            return frame

    options = StudioOptions(
        data_root=tmp_path / "data",
        sentences_path=sentences,
        countdown_s=0.2,
        preview_pause_s=0.002,
        preview_fps=50.0,
    )
    s = Studio(options, lambda: PacedSource(200_000), today=lambda: TODAY, token=TOKEN)
    yield s
    s.close()


def wait_for(studio: Studio, check: Callable[[State], bool], timeout: float = 30.0) -> State:
    deadline = time.monotonic() + timeout
    state = studio.state()
    while time.monotonic() < deadline:
        state = studio.state()
        if check(state):
            return state
        time.sleep(0.003)
    raise AssertionError(f"timed out; last state: {state}")


def showing(name: str, min_elapsed_ms: int = 0) -> Callable[[State], bool]:
    def check(state: State) -> bool:
        overlay = state["overlay"]
        return (
            state["mode"] != "idle"
            and overlay is not None
            and overlay["state"] == name
            and (overlay["elapsed_ms"] or 0) >= min_elapsed_ms
        )

    return check


def idle(state: State) -> bool:
    return bool(state["mode"] == "idle")


def record_one(studio: Studio, outcome: str = "good") -> None:
    """One sentence take through the page's buttons: Start, Stop, then keep or redo."""
    wait_for(studio, showing("prompt"))
    studio.press("space")
    wait_for(studio, showing("recording", min_elapsed_ms=1200))
    studio.press("space")
    wait_for(studio, showing("review"))
    if outcome == "redo":
        studio.press("r")
    else:
        studio.keep(outcome)


def ready(studio: Studio) -> Studio:
    studio.configure("me", "desk")
    assert studio.open_camera()["ok"]
    return studio


# ---- recording ------------------------------------------------------------------------


def test_kept_take_is_saved_with_its_rating(studio: Studio) -> None:
    ready(studio).start("auto", count=1)
    record_one(studio, "good")
    state = wait_for(studio, idle)

    rows = load_clip_rows(manifest_path(studio.options.data_root, "domain", "takes"))
    assert len(rows) == 1
    row = rows[0]
    assert row.session_id == "2026-11-21_desk" and row.signer_id == "me" and row.take == 1
    assert (studio.options.data_root / row.source_path).is_file()
    assert load_ratings(ratings_path(studio.options.data_root)) == {row.id: "good"}
    assert state["last_run"] == {
        "kind": "clips",
        "kept": 1,
        "redone": 0,
        "dropped": 0,
        "ended": "count_reached",
    }
    report = studio.validate()
    assert report["ok"] and report["n_rows"] == 1, report

    library = studio.library()
    by_id = {s["id"]: s for s in library["sentences"]}
    sentence = by_id[row.sentence_id or ""]
    assert sentence["n_mine"] == 1
    assert sentence["takes"][0]["rating"] == "good"
    assert sentence["takes"][0]["path"] == row.source_path
    assert by_id["a1"]["asl"] == "PLACEHOLDER" and by_id["a1"]["signs"] == ["X1", "X2"]
    assert sum(s["n_mine"] for s in library["sentences"]) == 1


def test_picked_sentence_is_recorded_and_more_takes_follow_on(studio: Studio) -> None:
    ready(studio).start("sentence", sentence_id="a3", takes=2)
    record_one(studio, "ok")
    record_one(studio, "unsure")
    wait_for(studio, idle)
    studio.start("sentence", sentence_id="a3", takes=1)
    record_one(studio, "good")
    wait_for(studio, idle)

    rows = load_clip_rows(manifest_path(studio.options.data_root, "domain", "takes"))
    assert [(r.sentence_id, r.take) for r in rows] == [("a3", 1), ("a3", 2), ("a3", 3)]
    ratings = load_ratings(ratings_path(studio.options.data_root))
    assert [ratings[r.id] for r in rows] == ["ok", "unsure", "good"]
    assert studio.validate()["ok"]


def test_redo_and_end_sitting_keep_nothing(studio: Studio) -> None:
    ready(studio).start("auto", count=3)
    record_one(studio, "redo")
    wait_for(studio, showing("prompt"))
    studio.press("q")
    state = wait_for(studio, idle)
    assert state["last_run"]["kept"] == 0 and state["last_run"]["redone"] == 1
    assert not manifest_path(studio.options.data_root, "domain", "takes").exists()
    assert not ratings_path(studio.options.data_root).exists()
    assert not list((studio.options.data_root).rglob("*.mp4"))


def test_continuous_take_with_rating_appears_under_each_sentence(studio: Studio) -> None:
    ready(studio).start("continuous", count=1)
    wait_for(studio, showing("prompt"))
    studio.press("space")
    mark = 0
    for _ in range(4):
        mark += 1000
        wait_for(studio, showing("recording", min_elapsed_ms=mark))
        studio.press("space")
    wait_for(studio, showing("review"))
    studio.keep("unsure")
    wait_for(studio, idle)

    path = manifest_path(studio.options.data_root, "domain", "takes", "continuous")
    rows = load_continuous_rows(path)
    assert len(rows) == 1 and len(rows[0].segments) == 4
    assert load_ratings(ratings_path(studio.options.data_root)) == {rows[0].id: "unsure"}
    library = studio.library()
    assert library["continuous"][0]["rating"] == "unsure"
    appearing = [s["id"] for s in library["sentences"] if s["continuous"]]
    assert sorted(appearing) == sorted(seg.sentence_id or "" for seg in rows[0].segments)
    assert studio.validate()["ok"]


def test_rating_can_be_changed_later(studio: Studio) -> None:
    ready(studio).start("auto", count=1)
    record_one(studio, "good")
    wait_for(studio, idle)
    row_id = load_clip_rows(manifest_path(studio.options.data_root, "domain", "takes"))[0].id
    studio.rate(row_id, "unsure")
    assert load_ratings(ratings_path(studio.options.data_root)) == {row_id: "unsure"}
    with pytest.raises(StudioError):
        studio.rate("no_such_take", "ok")
    with pytest.raises(StudioError):
        studio.rate(row_id, "great")


def test_refusals_explain_themselves(studio: Studio) -> None:
    with pytest.raises(StudioError, match="signer id"):
        studio.start("auto", count=1)
    studio.configure("me", "desk")
    with pytest.raises(StudioError, match="camera"):
        studio.start("auto", count=1)
    with pytest.raises(StudioError, match="letters, digits"):
        studio.configure("two words", None)
    assert studio.open_camera()["ok"]
    with pytest.raises(StudioError, match="no sentence"):
        studio.start("sentence", sentence_id="zz", takes=1)
    with pytest.raises(StudioError, match="between 1 and 500"):
        studio.start("auto", count=0)
    with pytest.raises(StudioError, match="waiting to be kept"):
        studio.keep("good")
    with pytest.raises(StudioError, match="Unknown key"):
        studio.press("a")  # keeping always goes through a rating
    studio.start("auto", count=1)
    with pytest.raises(StudioError, match="already running"):
        studio.start("auto", count=1)
    with pytest.raises(StudioError, match="Finish the current sitting"):
        studio.configure("other", None)
    wait_for(studio, showing("prompt"))
    studio.press("q")
    wait_for(studio, idle)


def test_media_is_limited_to_recordings_in_the_data_root(studio: Studio, tmp_path: Path) -> None:
    root = studio.options.data_root
    (root / "domain").mkdir(parents=True)
    (root / "domain" / "x.mp4").write_bytes(b"\0" * 1000)
    (root / "domain" / "x.txt").write_text("no")
    (tmp_path / "outside.mp4").write_bytes(b"\0" * 10)
    assert studio.media_file("domain/x.mp4") == (root / "domain" / "x.mp4").resolve()
    for bad in ("domain/x.txt", "../outside.mp4", "domain/missing.mp4", "/etc/hosts"):
        with pytest.raises(StudioError):
            studio.media_file(bad)


# ---- the web app -------------------------------------------------------------------------


@pytest.fixture
def client(studio: Studio) -> Iterator[TestClient]:
    with TestClient(create_studio_app(studio), base_url="http://127.0.0.1:8765") as c:
        yield c


def test_api_needs_the_launch_token(client: TestClient) -> None:
    assert client.get("/").status_code == 200  # the page itself holds no data
    assert "SignToEnglish Studio" in client.get("/").text
    assert client.get("/api/state").status_code == 403
    assert client.get("/api/state", headers={"X-Studio-Token": "wrong"}).status_code == 403
    ok = client.get("/api/state", headers={"X-Studio-Token": TOKEN})
    assert ok.status_code == 200 and ok.json()["session_id"] == "2026-11-21_home"
    assert client.get(f"/api/library?t={TOKEN}").status_code == 200


def test_only_localhost_is_answered(studio: Studio) -> None:
    with TestClient(create_studio_app(studio), base_url="http://evil.example") as c:
        assert c.get("/").status_code == 403
        assert c.get("/api/state", headers={"X-Studio-Token": TOKEN}).status_code == 403


def test_settings_and_errors_over_http(client: TestClient) -> None:
    headers = {"X-Studio-Token": TOKEN}
    refused = client.post("/api/start", json={"mode": "auto", "count": 5}, headers=headers)
    assert refused.status_code == 409 and "signer id" in refused.json()["detail"]
    saved = client.post(
        "/api/settings", json={"signer_id": "ab", "session_label": "home-evening"}, headers=headers
    )
    assert saved.status_code == 200
    assert saved.json()["signer_id"] == "ab"
    assert saved.json()["session_id"] == "2026-11-21_home-evening"
    bad = client.post("/api/settings", json={"session_label": "a/b"}, headers=headers)
    assert bad.status_code == 409


def test_recordings_play_with_range_requests(client: TestClient, studio: Studio) -> None:
    root = studio.options.data_root
    (root / "domain").mkdir(parents=True)
    (root / "domain" / "x.mp4").write_bytes(bytes(range(256)) * 4)
    part = client.get(f"/media/domain/x.mp4?t={TOKEN}", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert part.headers["content-type"] == "video/mp4"
    assert client.get("/media/domain/x.mp4").status_code == 403
    assert client.get(f"/media/domain/missing.mp4?t={TOKEN}").status_code == 404


def test_live_stream_sends_frames_and_state(client: TestClient, studio: Studio) -> None:
    ready(studio)
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("ws://127.0.0.1:8765/ws?t=wrong") as ws,
    ):
        ws.receive_text()
    got_frame = got_state = False
    with client.websocket_connect(f"ws://127.0.0.1:8765/ws?t={TOKEN}") as ws:
        for _ in range(20):
            message = ws.receive()
            if message.get("bytes"):
                assert message["bytes"][:2] == b"\xff\xd8"  # JPEG
                got_frame = True
            elif message.get("text"):
                assert '"mode"' in message["text"]
                got_state = True
            if got_frame and got_state:
                break
    assert got_frame and got_state


def test_studio_command_is_registered(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["studio", "--help"])
    assert exit_info.value.code == 0
    assert "--signer" in capsys.readouterr().out


def _framing_guide(source: str) -> tuple[str, str, list[str]]:
    """viewBox, preserveAspectRatio, and the shapes of the `framing-guide` SVG in a page."""
    svg = re.search(r'<svg\s+class(?:Name)?="framing-guide".*?</svg>', source, re.S)
    assert svg is not None, "no framing guide in the page"
    tag = svg.group(0)
    view_box = re.search(r'viewBox="([^"]+)"', tag)
    aspect = re.search(r'preserveAspectRatio="([^"]+)"', tag)
    assert view_box is not None and aspect is not None
    shapes = [" ".join(m.split()) for m in re.findall(r"<(?:rect|ellipse|path)\b[^>]*/>", tag)]
    return view_box.group(1), aspect.group(1), shapes


def test_framing_guide_is_the_same_box_as_on_the_demo_page(repo_root: Path) -> None:
    # She records in the studio and signs at the show in front of the demo page, so both
    # must ask her to stand the same way.
    studio = _framing_guide((repo_root / "src/signtoenglish/record/studio.html").read_text())
    demo = _framing_guide((repo_root / "web/src/components/CameraView.tsx").read_text())
    assert len(studio[2]) == 3
    assert studio == demo
