"""The recording studio: `s2e record` in a browser page, for the signer (`s2e studio`).

What it adds to `s2e record`:

- big buttons instead of key presses in an OpenCV window (the same keys still work);
- a library of every kept take, grouped by sentence, that plays each take and shows its
  English text, the signer's ASL version, its signs, and where that version came from;
- a choice of what to record: one sentence she picks, "auto" (the recorder's own order,
  fewest takes first), or continuous takes;
- a self-rating (good, ok, unsure) given when a take is kept and changeable later in the
  library (`data/ratings.py`).

What it does not change: the studio records nothing itself. `Recorder` does, through
`StudioUI` (its `UI` interface) and the same camera source as `s2e record`, so file names,
manifests, timestamps, and checks are identical and takes from both tools mix freely.

The page runs on this Mac only. The server binds to 127.0.0.1, answers only requests
addressed to a localhost host name, and every API call must carry a token made at launch
(it is in the page's address), so another web page open in the same browser can neither
start the camera nor read recordings. Only `.mp4` files inside the data root are served.
The page loads nothing from the internet and nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import queue
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse
from numpy.typing import NDArray
from pydantic import BaseModel

from signtoenglish.common.config import ConfigError
from signtoenglish.data.domain import load_domain
from signtoenglish.data.manifest import (
    MANIFEST_DIR,
    TAKES,
    ClipRow,
    ContinuousRow,
    ManifestError,
    load_clip_rows,
    load_continuous_rows,
    manifest_path,
    validate_manifests,
)
from signtoenglish.data.ratings import (
    RATINGS,
    RatingError,
    append_rating,
    check_rating,
    load_ratings,
    ratings_path,
)
from signtoenglish.record.commands import SHOW_CONDITIONS_TAG, session_id_for
from signtoenglish.record.prompts import load_prompts
from signtoenglish.record.recorder import (
    DATASET,
    FrameSource,
    Overlay,
    Recorder,
    RecorderError,
    RecorderSettings,
    check_label,
)

Mode = Literal["idle", "clips", "continuous"]
StartMode = Literal["auto", "sentence", "continuous"]
SourceFactory = Callable[[], FrameSource]

PAGE = Path(__file__).with_name("studio.html")
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
# Keys the page may send. "a"/"enter" (keep) are not among them: in the studio a take is
# kept only with a rating, through `Studio.keep`.
KEYS = frozenset({"space", "esc", "r", "p", "n", "q"})
LOG_LINES = 8


class StudioError(RuntimeError):
    """A request the studio cannot carry out now; the message is shown to the signer."""


@dataclass(frozen=True)
class StudioOptions:
    data_root: Path
    sentences_path: Path
    countdown_s: float = 3.0
    max_take_s: float = 20.0
    group_size: int = 4
    session_takes: int = 3  # auto: takes of each sentence per session, as in `s2e record`
    goal_takes: int = 6  # library: kept takes of each sentence wanted over all sessions
    preview_width: int = 640  # width of the frames sent to the page
    preview_fps: float = 15.0
    preview_pause_s: float = 0.0  # tests: slows the idle preview of a generated source
    tags: tuple[str, ...] = ()  # written on every kept take, e.g. show_conditions


class StudioUI:
    """The `UI` the recorder talks to. It keeps the latest frame and overlay for the page and
    hands the recorder the keys the page sends. It never blocks the recorder."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._image: NDArray[np.uint8] | None = None
        self._overlay: Overlay | None = None
        self._frame_seq = 0
        self._replay_path: Path | None = None
        self._replay_seq = 0

    # ---- the UI interface ---------------------------------------------------------------

    def show(self, image: NDArray[np.uint8], overlay: Overlay | None) -> None:
        with self._lock:
            self._image, self._overlay = image, overlay
            self._frame_seq += 1

    def poll_key(self) -> str | None:
        try:
            return self._keys.get_nowait()
        except queue.Empty:
            return None

    def replay(self, path: Path) -> None:
        """The page plays the take itself; the recorder carries on showing the review."""
        with self._lock:
            self._replay_path = path
            self._replay_seq += 1

    def close(self) -> None:
        return None

    # ---- for the studio -----------------------------------------------------------------

    def press(self, key: str) -> None:
        self._keys.put(key)

    def clear_keys(self) -> None:
        while self.poll_key() is not None:
            pass

    def latest(self) -> tuple[NDArray[np.uint8] | None, Overlay | None, int]:
        with self._lock:
            return self._image, self._overlay, self._frame_seq

    def replay_file(self) -> tuple[Path | None, int]:
        with self._lock:
            return self._replay_path, self._replay_seq


class Studio:
    """One signer at one camera. Holds the camera between sittings for the preview and runs
    each sitting's `Recorder` in a worker thread."""

    def __init__(
        self,
        options: StudioOptions,
        source_factory: SourceFactory,
        *,
        today: Callable[[], datetime.date] = datetime.date.today,
        token: str | None = None,
    ) -> None:
        self.options = options
        self.source_factory = source_factory
        self.today = today
        self.token = token or secrets.token_urlsafe(18)
        self.ui = StudioUI()
        self._lock = threading.RLock()
        self._source: FrameSource | None = None
        self._camera: dict[str, Any] = {"ok": False, "error": "The camera has not been opened."}
        self._mode: Mode = "idle"
        self._run_thread: threading.Thread | None = None
        self._preview_thread: threading.Thread | None = None
        self._preview_stop = threading.Event()
        self._pending_rating: str | None = None
        self._signer_id: str | None = None
        self._session_label = "home"
        self._last_run: dict[str, Any] | None = None
        self._error: str | None = None
        self._log: list[str] = []
        self._library_version = 0

    # ---- settings -----------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        return session_id_for(self._session_label, self.today())

    def configure(self, signer_id: str | None = None, session_label: str | None = None) -> None:
        with self._lock:
            if self._mode != "idle":
                raise StudioError("Finish the current sitting first.")
            try:
                if signer_id is not None:
                    self._signer_id = check_label("signer id", signer_id.strip())
                if session_label is not None:
                    self._session_label = check_label("session name", session_label.strip())
            except RecorderError as exc:
                raise StudioError(str(exc)) from exc
            self._library_version += 1

    # ---- camera -------------------------------------------------------------------------

    def open_camera(self) -> dict[str, Any]:
        """Open (or reopen) the camera and start the preview. Returns the camera status."""
        with self._lock:
            if self._mode != "idle":
                raise StudioError("Finish the current sitting first.")
            self._stop_preview()
            if self._source is not None:
                self._source.close()
                self._source = None
            try:
                source = self.source_factory()
            except RecorderError as exc:
                self._camera = {"ok": False, "error": str(exc)}
                return self._camera
            info: dict[str, Any] = {"ok": True, "error": None}
            width, height = getattr(source, "width", None), getattr(source, "height", None)
            if isinstance(width, int) and isinstance(height, int):
                info["size"] = f"{width}x{height}"
            measure = getattr(source, "measure_rate", None)
            if callable(measure):
                try:
                    rate = float(measure())
                except RecorderError as exc:
                    source.close()
                    self._camera = {"ok": False, "error": str(exc)}
                    return self._camera
                info["fps"] = round(rate, 1)
                info["low_fps"] = rate < 20
            self._source = source
            self._camera = info
            self._start_preview()
            return self._camera

    def _start_preview(self) -> None:
        self._preview_stop.clear()
        thread = threading.Thread(target=self._preview_loop, name="studio-preview", daemon=True)
        self._preview_thread = thread
        thread.start()

    def _stop_preview(self) -> None:
        self._preview_stop.set()
        if self._preview_thread is not None:
            self._preview_thread.join(timeout=5)
            self._preview_thread = None

    def _preview_loop(self) -> None:
        source = self._source
        while source is not None and not self._preview_stop.is_set():
            try:
                frame = source.read()
            except RecorderError as exc:
                self._camera = {"ok": False, "error": str(exc)}
                return
            if frame is None:
                self._camera = {"ok": False, "error": "The camera stopped delivering frames."}
                return
            self.ui.show(frame.image, None)
            if self.options.preview_pause_s:
                time.sleep(self.options.preview_pause_s)

    # ---- sittings -----------------------------------------------------------------------

    def start(
        self,
        mode: StartMode,
        *,
        sentence_id: str | None = None,
        takes: int | None = None,
        count: int | None = None,
    ) -> None:
        """Start a sitting: `auto` (fewest takes first, stops after `count` kept takes),
        `sentence` (`takes` more takes of `sentence_id`), or `continuous` (`count` takes)."""
        with self._lock:
            if self._mode != "idle":
                raise StudioError("A sitting is already running.")
            if self._signer_id is None:
                raise StudioError("Enter your signer id first.")
            if self._source is None or not self._camera.get("ok"):
                raise StudioError(f"The camera is not available. {self._camera.get('error') or ''}")
            for name, value in (("takes", takes), ("count", count)):
                if value is not None and not 1 <= value <= 500:
                    raise StudioError(f"{name} must be between 1 and 500.")
            try:
                prompt_list = load_prompts(self.options.sentences_path)
            except ConfigError as exc:
                raise StudioError(str(exc)) from exc
            prompts = list(prompt_list.prompts)
            base = RecorderSettings(
                countdown_s=self.options.countdown_s,
                max_take_s=self.options.max_take_s,
                group_size=self.options.group_size,
            )
            kind: Mode
            run_count: int | None
            if mode == "sentence":
                chosen = [p for p in prompts if p.id == sentence_id]
                if not chosen:
                    raise StudioError(f"There is no sentence {sentence_id!r} in the list.")
                n = takes or 1
                # The recorder stops a sentence at its session target, so the target is what
                # this session already has plus the takes asked for now.
                target = self._session_count(chosen[0].id) + n
                settings = dataclasses.replace(base, takes_per_sentence=target)
                kind, prompts, run_count = "clips", chosen, n
            elif mode == "auto":
                settings = dataclasses.replace(base, takes_per_sentence=self.options.session_takes)
                kind, run_count = "clips", count
            elif mode == "continuous":
                settings = base
                kind, run_count = "continuous", count
            else:
                raise StudioError(f"Unknown recording mode {mode!r}.")
            try:
                recorder = Recorder(
                    prompts=prompts,
                    source=self._source,
                    ui=self.ui,
                    data_root=self.options.data_root,
                    signer_id=self._signer_id,
                    session_id=self.session_id,
                    sign_language=prompt_list.sign_language,
                    text_language=prompt_list.text_language,
                    tags=self.options.tags,
                    settings=settings,
                    log=self._add_log,
                    on_saved=self._on_saved,
                )
            except RecorderError as exc:
                raise StudioError(str(exc)) from exc
            self._stop_preview()
            self.ui.clear_keys()
            self._pending_rating = None
            self._error = None
            self._last_run = None
            self._mode = kind
            thread = threading.Thread(
                target=self._run, args=(recorder, kind, run_count), name="studio-run", daemon=True
            )
            self._run_thread = thread
            thread.start()

    def _run(self, recorder: Recorder, kind: Mode, count: int | None) -> None:
        try:
            summary = (
                recorder.run_clips(count) if kind == "clips" else recorder.run_continuous(count)
            )
            self._last_run = {
                "kind": kind,
                "kept": len(summary.accepted),
                "redone": summary.redone,
                "dropped": summary.discarded,
                "ended": summary.ended,
            }
            if summary.ended == "source_ended":
                self._camera = {"ok": False, "error": "The camera stopped delivering frames."}
        except (RecorderError, ManifestError, OSError) as exc:
            self._error = str(exc)
            if isinstance(exc, RecorderError):
                self._camera = {"ok": False, "error": str(exc)}
        finally:
            with self._lock:
                self._mode = "idle"
                self._pending_rating = None
                self._library_version += 1
                if self._camera.get("ok"):
                    self._start_preview()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the running sitting to end. True if none is running afterwards."""
        thread = self._run_thread
        if thread is not None:
            thread.join(timeout)
        return self._mode == "idle"

    def press(self, key: str) -> None:
        if key not in KEYS:
            raise StudioError(f"Unknown key {key!r}.")
        if self._mode != "idle":
            self.ui.press(key)

    def keep(self, rating: str) -> None:
        """Keep the take under review with the signer's rating of it."""
        try:
            value = check_rating(rating)
        except RatingError as exc:
            raise StudioError(str(exc)) from exc
        with self._lock:
            _, overlay, _ = self.ui.latest()
            if self._mode == "idle" or overlay is None or overlay.state != "review":
                raise StudioError("There is no take waiting to be kept.")
            self._pending_rating = value
            self.ui.press("a")

    def _on_saved(self, row: ClipRow | ContinuousRow) -> None:
        rating, self._pending_rating = self._pending_rating, None
        if rating is not None:
            append_rating(ratings_path(self.options.data_root), row.id, rating)
        self._library_version += 1

    def _add_log(self, line: str) -> None:
        self._log = [*self._log, line][-LOG_LINES:]

    def close(self) -> None:
        if self._mode != "idle":
            self.ui.press("q")
            self.wait(10)
        self._stop_preview()
        if self._source is not None:
            self._source.close()
            self._source = None

    # ---- what the page shows ------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        _, overlay, _ = self.ui.latest()
        _, replay_seq = self.ui.replay_file()
        return {
            "mode": self._mode,
            "overlay": dataclasses.asdict(overlay) if overlay is not None else None,
            "camera": self._camera,
            "signer_id": self._signer_id,
            "session_label": self._session_label,
            "session_id": self.session_id,
            "last_run": self._last_run,
            "error": self._error,
            "log": self._log,
            "library_version": self._library_version,
            "replay_seq": replay_seq,
            "ratings": list(RATINGS),
        }

    def _clip_rows(self) -> list[ClipRow]:
        path = manifest_path(self.options.data_root, DATASET, TAKES)
        return load_clip_rows(path) if path.is_file() else []

    def _continuous_rows(self) -> list[ContinuousRow]:
        path = manifest_path(self.options.data_root, DATASET, TAKES, "continuous")
        return load_continuous_rows(path) if path.is_file() else []

    def _session_count(self, sentence_id: str) -> int:
        return sum(
            1
            for r in self._clip_rows()
            if r.sentence_id == sentence_id
            and r.signer_id == self._signer_id
            and r.session_id == self.session_id
        )

    def library(self) -> dict[str, Any]:
        """Every sentence with its kept takes, newest last, and every continuous take."""
        try:
            domain = load_domain(self.options.sentences_path)
        except ConfigError as exc:
            raise StudioError(str(exc)) from exc
        ratings = load_ratings(ratings_path(self.options.data_root))
        signer = self._signer_id

        def take(row: ClipRow | ContinuousRow) -> dict[str, Any]:
            return {
                "id": row.id,
                "session_id": row.session_id,
                "take": row.take,
                "signer_id": row.signer_id,
                "path": row.source_path,
                "rating": ratings.get(row.id),
                "show_conditions": SHOW_CONDITIONS_TAG in row.tags,
            }

        by_sentence: dict[str, list[dict[str, Any]]] = {}
        for clip in self._clip_rows():
            by_sentence.setdefault(clip.sentence_id or "", []).append(take(clip))
        appearances: dict[str, list[dict[str, Any]]] = {}
        continuous: list[dict[str, Any]] = []
        for cont in self._continuous_rows():
            item = take(cont)
            item["segments"] = [
                {
                    "sentence_id": s.sentence_id,
                    "text": s.text,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                }
                for s in cont.segments
            ]
            continuous.append(item)
            for seg in item["segments"]:
                if seg["sentence_id"]:
                    appearances.setdefault(seg["sentence_id"], []).append({**item, **seg})

        sentences = []
        for s in domain.sentences:
            takes = sorted(by_sentence.get(s.id, []), key=lambda t: (t["session_id"], t["take"]))
            mine = [t for t in takes if signer is None or t["signer_id"] == signer]
            sentences.append(
                {
                    "id": s.id,
                    "role": s.role,
                    "text": s.text,
                    "asl": s.asl,
                    "source": s.source,
                    "signs": list(s.signs),
                    "takes": takes,
                    "n_mine": len(mine),
                    "continuous": appearances.get(s.id, []),
                }
            )
        return {
            "signer_id": signer,
            "goal": self.options.goal_takes,
            "sentences": sentences,
            "continuous": continuous,
            "version": self._library_version,
        }

    def rate(self, row_id: str, rating: str) -> None:
        """Change the rating of a take that is already kept."""
        known = {r.id for r in self._clip_rows()} | {r.id for r in self._continuous_rows()}
        if row_id not in known:
            raise StudioError(f"There is no kept take {row_id!r}.")
        try:
            append_rating(ratings_path(self.options.data_root), row_id, rating)
        except RatingError as exc:
            raise StudioError(str(exc)) from exc
        self._library_version += 1

    def validate(self) -> dict[str, Any]:
        """What `s2e manifest validate` checks, for the page."""
        paths = sorted((self.options.data_root / MANIFEST_DIR).glob("*.jsonl"))
        if not paths:
            return {
                "ok": True,
                "n_rows": 0,
                "n_files": 0,
                "n_errors": 0,
                "n_warnings": 0,
                "errors": [],
            }
        try:
            sentences = load_domain(self.options.sentences_path).text_by_id()
        except ConfigError as exc:
            raise StudioError(str(exc)) from exc
        report = validate_manifests(paths, self.options.data_root, sentences=sentences)
        return {
            "ok": report.ok,
            "n_rows": report.n_rows,
            "n_files": report.n_files,
            "n_errors": len(report.errors),
            "n_warnings": len(report.warnings),
            "errors": [str(issue) for issue in report.errors[:20]],
        }

    def media_file(self, rel_path: str) -> Path:
        """A recording inside the data root, by its path relative to it."""
        root = self.options.data_root.resolve()
        path = (root / rel_path).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".mp4" or not path.is_file():
            raise StudioError("Not a recording.")
        return path

    def replay_file(self) -> Path:
        path, _ = self.ui.replay_file()
        if self._mode == "idle" or path is None or not path.is_file():
            raise StudioError("There is no take to replay.")
        return path


# --------------------------------------------------------------------------------------
# The web app
# --------------------------------------------------------------------------------------


class SettingsBody(BaseModel):
    signer_id: str | None = None
    session_label: str | None = None


class StartBody(BaseModel):
    mode: StartMode
    sentence_id: str | None = None
    takes: int | None = None
    count: int | None = None


class KeyBody(BaseModel):
    key: str


class KeepBody(BaseModel):
    rating: str


class RateBody(BaseModel):
    row_id: str
    rating: str


def encode_preview(image: NDArray[np.uint8], width: int) -> bytes:
    """The frame as the signer sees it in a mirror, scaled down, as JPEG."""
    import cv2

    mirrored = cv2.flip(image, 1)
    h, w = mirrored.shape[:2]
    if w > width:
        mirrored = cv2.resize(mirrored, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", mirrored, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("could not encode a preview frame")
    return bytes(buffer.tobytes())


def _host_allowed(headers: Mapping[str, str]) -> bool:
    host = headers.get("host", "")
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    return name in LOCAL_HOSTS


def create_studio_app(studio: Studio) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    page = PAGE.read_text(encoding="utf-8")

    def guard(request: Request) -> None:
        if not _host_allowed(request.headers):
            raise HTTPException(403, "The studio only answers on this computer.")
        token = request.headers.get("x-studio-token") or request.query_params.get("t") or ""
        if not secrets.compare_digest(token, studio.token):
            raise HTTPException(403, "Open the studio from the address `s2e studio` printed.")

    def run(action: Callable[[], Any]) -> Any:
        try:
            return action()
        except StudioError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        if not _host_allowed(request.headers):
            raise HTTPException(403, "The studio only answers on this computer.")
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def get_state(request: Request) -> dict[str, Any]:
        guard(request)
        return studio.state()

    @app.get("/api/library")
    def get_library(request: Request) -> dict[str, Any]:
        guard(request)
        result: dict[str, Any] = run(studio.library)
        return result

    @app.post("/api/settings")
    def post_settings(request: Request, body: SettingsBody) -> dict[str, Any]:
        guard(request)
        run(lambda: studio.configure(body.signer_id, body.session_label))
        return studio.state()

    @app.post("/api/camera")
    def post_camera(request: Request) -> dict[str, Any]:
        guard(request)
        result: dict[str, Any] = run(studio.open_camera)
        return result

    @app.post("/api/start")
    def post_start(request: Request, body: StartBody) -> dict[str, Any]:
        guard(request)
        run(
            lambda: studio.start(
                body.mode, sentence_id=body.sentence_id, takes=body.takes, count=body.count
            )
        )
        return studio.state()

    @app.post("/api/key")
    def post_key(request: Request, body: KeyBody) -> dict[str, bool]:
        guard(request)
        run(lambda: studio.press(body.key))
        return {"ok": True}

    @app.post("/api/keep")
    def post_keep(request: Request, body: KeepBody) -> dict[str, bool]:
        guard(request)
        run(lambda: studio.keep(body.rating))
        return {"ok": True}

    @app.post("/api/rate")
    def post_rate(request: Request, body: RateBody) -> dict[str, bool]:
        guard(request)
        run(lambda: studio.rate(body.row_id, body.rating))
        return {"ok": True}

    @app.post("/api/validate")
    def post_validate(request: Request) -> dict[str, Any]:
        guard(request)
        result: dict[str, Any] = run(studio.validate)
        return result

    @app.get("/media/{rel_path:path}")
    def get_media(request: Request, rel_path: str) -> FileResponse:
        guard(request)
        try:
            path = studio.media_file(rel_path)
        except StudioError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/replay")
    def get_replay(request: Request) -> FileResponse:
        guard(request)
        try:
            path = studio.replay_file()
        except StudioError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def stream(ws: WebSocket) -> None:
        token = ws.query_params.get("t") or ""
        if not _host_allowed(ws.headers) or not secrets.compare_digest(token, studio.token):
            await ws.close(code=1008)
            return
        await ws.accept()
        period = 1.0 / studio.options.preview_fps
        last_seq, last_state, last_state_at = -1, "", 0.0
        try:
            while True:
                image, _, seq = studio.ui.latest()
                if image is not None and seq != last_seq:
                    last_seq = seq
                    jpeg = await asyncio.to_thread(
                        encode_preview, image, studio.options.preview_width
                    )
                    await ws.send_bytes(jpeg)
                state = json.dumps(studio.state(), ensure_ascii=False)
                now = time.monotonic()
                if state != last_state or now - last_state_at > 2.0:
                    await ws.send_text(state)
                    last_state, last_state_at = state, now
                await asyncio.sleep(period)
        except Exception:  # the page went away; nothing to clean up
            return

    return app


def run_studio(studio: Studio, *, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the studio on 127.0.0.1 until Ctrl+C, then release the camera."""
    import webbrowser

    import uvicorn

    url = f"http://127.0.0.1:{port}/?t={studio.token}"
    print(f"Studio: {url}")
    print("Keep this Terminal window open while you record. Press Ctrl+C here to close the studio.")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        uvicorn.run(create_studio_app(studio), host="127.0.0.1", port=port, log_level="warning")
    finally:
        studio.close()
