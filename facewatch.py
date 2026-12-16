#!/usr/bin/env python3
"""facewatch: lock the desktop session when the owner's face is not at the webcam.

Subcommands:
  enroll  capture the owner's face (embeddings only, no images are stored)
  test    print live match scores, for tuning the threshold
  watch   run the monitor (used by the systemd user service)

Lock rules while the session is unlocked:
  * a face that is not the owner is in front of the camera for STRANGER_SECONDS -> lock
  * the camera is covered (dark / featureless) for COVERED_SECONDS (0.5s)     -> lock
  * no face at all for ABSENT_SECONDS                                          -> lock
  * the owner is visible                                                       -> nothing
  * the owner plus someone else for ONLOOKER_SECONDS (60s)                     -> warning only
While the session is locked the camera is released, so the unlock
authenticator (Howdy) can use it.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "facewatch"
OWNER_FILE = DATA_DIR / "owner.npy"

SERVICE_NAME = "facewatch"
STRANGER_DET_SCORE = 0.9  # detector confidence needed before a non-owner face counts as a stranger
ONLOOKER_GAP = 10.0  # seconds without seeing the other person before the episode resets
TRACK_GAP = 1.5   # seconds a tracked owner face may go undetected and still be followed
TRACK_IOU = 0.3   # box overlap needed to treat a face as the same (tracked) owner face
TRACK_DET_SCORE = 0.3  # weak detections (strongly turned head) may continue an owner track
TRACK_WEAK_MAX = 30.0  # ...but only this long after the last confident sighting of the owner
RUN_ID = uuid.uuid4().hex


# --------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    """Structured JSON lines; message stays constant, dynamic values go in fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "@timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "service": SERVICE_NAME,
            "env": os.environ.get("FACEWATCH_ENV", "local"),
            "request_id": RUN_ID,
            "logger": record.name,
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(debug: bool = False) -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    return logging.getLogger("facewatch.monitor")


def log(logger: logging.Logger, level: int, message: str, **fields) -> None:
    logger.log(level, message, extra={"fields": fields})


# --------------------------------------------------------------------------- face engine
class FaceEngine:
    def __init__(self, min_face_px: int, det_score: float = 0.9):
        for model in (DETECTOR_MODEL, RECOGNIZER_MODEL):
            if not model.exists():
                raise SystemExit(f"missing model file: {model}")
        self.detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320), det_score)
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
        self.min_face_px = min_face_px

    def faces(self, frame: np.ndarray) -> list[np.ndarray]:
        """Faces large enough to be someone sitting at the computer (ignores background people)."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, found = self.detector.detect(frame)
        if found is None:
            return []
        return [f for f in found if f[2] >= self.min_face_px and f[3] >= self.min_face_px]

    def embed(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face)
        feat = self.recognizer.feature(aligned).flatten()
        return feat / np.linalg.norm(feat)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two (x, y, w, h) boxes, 0..1."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def best_score(embedding: np.ndarray, owner: np.ndarray) -> float:
    return float(np.max(owner @ embedding))


def load_owner() -> np.ndarray:
    if not OWNER_FILE.exists():
        raise SystemExit("no enrolled face; run: facewatch.py enroll")
    return np.load(OWNER_FILE)


# --------------------------------------------------------------------------- camera
class Camera:
    def __init__(self, index: int):
        self.index = index
        self.cap: cv2.VideoCapture | None = None

    def read(self) -> np.ndarray | None:
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(3):  # let auto-exposure settle
                self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            self.release()
            return None
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# --------------------------------------------------------------------------- session (logind)
def graphical_session_id() -> str | None:
    sid = os.environ.get("XDG_SESSION_ID")
    if sid:
        return sid
    out = subprocess.run(
        ["loginctl", "show-user", getpass.getuser(), "-p", "Display", "--value"],
        capture_output=True, text=True,
    )
    return out.stdout.strip() or None


def is_locked(sid: str) -> bool:
    out = subprocess.run(
        ["loginctl", "show-session", sid, "-p", "LockedHint", "--value"],
        capture_output=True, text=True,
    )
    return out.stdout.strip() == "yes"


def sd_notify(state: str) -> None:
    """Tell systemd we are alive (WatchdogSec in the unit); no-op outside systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    import socket
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.sendto(state.encode(), addr)


def notify(title: str, body: str) -> None:
    subprocess.run(["notify-send", "-u", "critical", "-i", "dialog-warning", "-a", "facewatch",
                    title, body], check=False, capture_output=True)


def lock(sid: str) -> subprocess.CompletedProcess:
    return subprocess.run(["loginctl", "lock-session", sid], capture_output=True, text=True)


# --------------------------------------------------------------------------- commands
def cmd_enroll(args: argparse.Namespace) -> None:
    engine = FaceEngine(args.min_face_px, det_score=0.7)  # 0.7 also captures turned heads
    cam = Camera(args.camera)
    existing = np.load(OWNER_FILE) if args.append and OWNER_FILE.exists() else None
    if existing is not None:
        print(f"Adding to {len(existing)} existing samples.")
        print("Look at your screen as you work: turn left/right, look down at the keyboard.")
    else:
        print("Look at the camera and slowly turn your head a little (left/right/up/down).")
    print(f"Capturing {args.samples} samples...")
    embeddings: list[np.ndarray] = []
    deadline = time.monotonic() + 60
    try:
        while len(embeddings) < args.samples and time.monotonic() < deadline:
            frame = cam.read()
            if frame is None:
                time.sleep(0.2)
                continue
            faces = engine.faces(frame)
            if len(faces) != 1:
                print(f"\r  need exactly one face in view (seen {len(faces)})   ", end="", flush=True)
                time.sleep(0.2)
                continue
            emb = engine.embed(frame, faces[0])
            # skip near-duplicate frames so samples cover different angles
            known = embeddings + (list(existing) if existing is not None else [])
            if known and float(np.max(np.stack(known) @ emb)) > 0.97:
                time.sleep(0.1)
                continue
            embeddings.append(emb)
            print(f"\r  captured {len(embeddings)}/{args.samples}                 ", end="", flush=True)
            time.sleep(0.4)
    finally:
        cam.release()
    print()
    if len(embeddings) < max(5, args.samples // 2):
        raise SystemExit("not enough samples captured; try again with better light")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(DATA_DIR, 0o700)
    combined = np.stack(embeddings)
    if existing is not None:
        combined = np.concatenate([existing, combined])
    tmp = OWNER_FILE.with_suffix(".tmp.npy")
    np.save(tmp, combined)
    os.chmod(tmp, 0o600)
    os.replace(tmp, OWNER_FILE)  # atomic: the monitor/unlock never read a half-written file
    print(f"Saved {len(combined)} face samples ({len(embeddings)} new) to {OWNER_FILE}")
    print("Restart the monitor to use them: systemctl --user restart facewatch")


def cmd_test(args: argparse.Namespace) -> None:
    engine = FaceEngine(args.min_face_px)
    owner = load_owner()
    cam = Camera(args.camera)
    print(f"threshold={args.threshold}  (Ctrl+C to stop)")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("camera read failed")
                time.sleep(1)
                continue
            faces = engine.faces(frame)
            if not faces:
                print("no face")
            for f in faces:
                s = best_score(engine.embed(frame, f), owner)
                tag = "OWNER" if s >= args.threshold else "STRANGER"
                print(f"{tag:8s} score={s:.3f} size={int(f[2])}px")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()


def cmd_watch(args: argparse.Namespace) -> None:
    logger = setup_logging(args.debug)
    engine = FaceEngine(args.min_face_px, det_score=min(args.det_score, TRACK_DET_SCORE))
    owner = load_owner()
    cam = Camera(args.camera)
    sid = graphical_session_id()
    if not sid:
        raise SystemExit("cannot find graphical session id")
    log(logger, logging.INFO, "monitor started", session_id=sid, threshold=args.threshold,
        stranger_seconds=args.stranger_seconds, covered_seconds=args.covered_seconds,
        absent_seconds=args.absent_seconds, interval=args.interval, det_score=args.det_score,
        stranger_threshold=args.stranger_threshold, dark_level=args.dark_level,
        flat_level=args.flat_level)

    last_owner = time.monotonic()
    stranger_since: float | None = None
    tracked_box: np.ndarray | None = None  # last position of the verified owner's face
    tracked_seen = 0.0
    confident_seen = 0.0  # last time the tracked owner face was a confident detection
    covered_since: float | None = None
    onlooker_since: float | None = None
    onlooker_last_seen = 0.0
    onlooker_notified = False
    sd_notify("READY=1")
    try:
        while True:
            sd_notify("WATCHDOG=1")  # if a camera read hangs, systemd restarts us
            now = time.monotonic()
            if is_locked(sid):
                cam.release()
                last_owner, stranger_since, covered_since = now, None, None
                tracked_box = None
                onlooker_since, onlooker_notified = None, False
                time.sleep(2)
                continue

            frame = cam.read()
            if frame is None:
                log(logger, logging.WARNING, "camera read failed", camera_index=args.camera)
                time.sleep(2)
                continue

            reason = None
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness, contrast = float(gray.mean()), float(gray.std())
            covered = brightness < args.dark_level or contrast < args.flat_level
            tracked_now = 0
            if covered:  # nothing to recognise; skip the (slower) face models
                scores = []
            else:
                # Low-confidence detections (det_score..0.9, e.g. a turned head) only count
                # when they match the owner; only confident detections count as a stranger.
                scores = []
                new_box = None
                tracked_now = 0
                tracking = tracked_box is not None and now - tracked_seen <= TRACK_GAP
                for f in engine.faces(frame):
                    if f[14] < args.det_score:
                        # weak detection: only used to keep following the owner's face
                        if (tracking and now - confident_seen <= TRACK_WEAK_MAX
                                and iou(f[:4], tracked_box) >= TRACK_IOU):
                            tracked_now += 1
                            new_box = f[:4]
                            scores.append(args.threshold)
                        continue
                    s = best_score(engine.embed(frame, f), owner)
                    if s < args.threshold and tracking and iou(f[:4], tracked_box) >= TRACK_IOU:
                        # same face, same place as the verified owner a moment ago
                        # (e.g. head turned to the side): still the owner
                        tracked_now += 1
                        s = args.threshold
                    if s >= args.threshold:
                        new_box = f[:4]
                        confident_seen = now
                    # owner: s >= threshold; stranger: confident face with s < stranger_threshold;
                    # anything in between (e.g. the owner turned sideways) is ignored
                    if s >= args.threshold or (
                        s < args.stranger_threshold and f[14] >= STRANGER_DET_SCORE
                    ):
                        scores.append(s)
                if new_box is not None:
                    tracked_box, tracked_seen = new_box, now
            log(logger, logging.DEBUG, "tick", face_count=len(scores),
                best_score=round(max(scores), 3) if scores else None,
                seconds_since_owner=round(now - last_owner, 1), tracked=tracked_now,
                frame_brightness=round(brightness, 1), frame_contrast=round(contrast, 1),
                covered=covered)

            # an onlooker episode ends once nobody else has been seen for ONLOOKER_GAP seconds
            if onlooker_since is not None and now - onlooker_last_seen > ONLOOKER_GAP:
                onlooker_since, onlooker_notified = None, False

            if not covered:
                covered_since = None

            if any(s >= args.threshold for s in scores):
                last_owner, stranger_since = now, None
                if any(s < args.threshold for s in scores):
                    # owner is here, so no lock; just warn if someone else stays a long time
                    onlooker_last_seen = now
                    onlooker_since = onlooker_since or now
                    if not onlooker_notified and now - onlooker_since >= args.onlooker_seconds:
                        log(logger, logging.WARNING, "onlooker detected",
                            onlooker_seconds=round(now - onlooker_since), face_count=len(scores))
                        notify("Someone is behind you",
                               f"Another person has been looking at your screen "
                               f"for over {int(now - onlooker_since)} seconds.")
                        onlooker_notified = True
            elif covered:
                # covering the camera would block the check -> lock fast
                covered_since = covered_since or now
                if now - covered_since >= args.covered_seconds:
                    reason = "camera_covered"
            elif scores:
                stranger_since = stranger_since or now
                if now - stranger_since >= args.stranger_seconds:
                    reason = "stranger"
            else:
                stranger_since = None
                if now - last_owner >= args.absent_seconds:
                    reason = "absent"

            if reason:
                log(logger, logging.INFO, "locking session", reason=reason,
                    best_score=round(max(scores), 3) if scores else None, face_count=len(scores))
                cam.release()
                res = lock(sid)
                if res.returncode != 0:
                    log(logger, logging.ERROR, "lock command failed",
                        return_code=res.returncode, stderr=res.stderr.strip())
                last_owner, stranger_since, covered_since = now, None, None
                tracked_box = None
                time.sleep(3)
                continue

            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        log(logger, logging.INFO, "monitor stopped")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.40,
                   help="cosine similarity needed to count as the owner (SFace; 0.363 is the model's default)")
    p.add_argument("--min-face-px", type=int, default=70,
                   help="ignore faces smaller than this (people far in the background)")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between checks")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll")
    e.add_argument("--samples", type=int, default=15)
    e.add_argument("--append", action="store_true",
                   help="add samples (e.g. side views) to the existing enrollment")
    sub.add_parser("test")
    w = sub.add_parser("watch")
    w.add_argument("--stranger-seconds", type=float, default=1.0)
    w.add_argument("--det-score", type=float, default=0.7,
                   help="face detector confidence; lower catches turned heads (owner only)")
    w.add_argument("--covered-seconds", type=float, default=0.5)
    w.add_argument("--absent-seconds", type=float, default=30.0)
    w.add_argument("--onlooker-seconds", type=float, default=60.0,
                   help="warn (no lock) when someone else is next to the owner this long")
    w.add_argument("--stranger-threshold", type=float, default=0.25,
                   help="a face must score below this to count as a stranger "
                        "(between this and --threshold it is ignored)")
    w.add_argument("--dark-level", type=float, default=15.0,
                   help="mean gray level below which the camera counts as covered")
    w.add_argument("--flat-level", type=float, default=12.0,
                   help="gray std-dev below which the image counts as covered (no detail)")
    w.add_argument("--debug", action="store_true", help="log every check (dev only)")
    args = p.parse_args()
    {"enroll": cmd_enroll, "test": cmd_test, "watch": cmd_watch}[args.cmd](args)


if __name__ == "__main__":
    main()
