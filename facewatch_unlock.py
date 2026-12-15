#!/usr/bin/python3 -I
"""facewatch unlock: PAM helper that unlocks a *locked* session when the owner's face is seen.

Called by pam_exec from /etc/pam.d/gdm-password, as root. Exit 0 = authenticated,
anything else = fall through to the normal password prompt.

Safety rules:
  * only for PAM_TYPE=auth, and only if the user already has a session whose
    LockedHint is yes (a fresh login always needs the password, so the keyring opens)
  * the face file must be a regular file owned by that user (no symlinks), loaded
    without pickle
  * several matching frames at a stricter threshold than the auto-lock, within a
    short deadline; a covered camera never counts
  * any error -> exit 1 (password)

Manual test (as root, owner in front of the camera, facewatch service stopped):
  sudo /usr/bin/python3 -I /opt/facewatch/facewatch_unlock.py --test --user <name>
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import signal
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from facewatch import Camera, FaceEngine, best_score  # noqa: E402

UNLOCK_THRESHOLD = 0.50     # stricter than the 0.40 used for auto-lock
REQUIRED_MATCHES = 3        # matching frames needed
DEADLINE_SECONDS = 4.0      # give up and fall back to the password after this
HARD_TIMEOUT_SECONDS = 6    # kill switch if anything hangs (e.g. a stuck camera)
CAMERA_INDEX = 0
MIN_FACE_PX = 70
EMBEDDING_DIM = 128

RUN_ID = uuid.uuid4().hex


def log(level: str, message: str, **fields) -> None:
    """Structured JSON line on stdout; pam_exec appends it to its log= file."""
    entry = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "message": message,
        "service": "facewatch-unlock",
        "env": "local",
        "request_id": RUN_ID,
        "logger": "facewatch.unlock",
    }
    entry.update(fields)
    print(json.dumps(entry), flush=True)


def has_locked_session(user: str) -> bool:
    out = subprocess.run(["loginctl", "show-user", user, "-p", "Sessions", "--value"],
                         capture_output=True, text=True, timeout=3)
    for sid in out.stdout.split():
        hint = subprocess.run(["loginctl", "show-session", sid, "-p", "LockedHint", "--value"],
                              capture_output=True, text=True, timeout=3)
        if hint.stdout.strip() == "yes":
            return True
    return False


def load_owner(pw: pwd.struct_passwd) -> np.ndarray:
    path = os.path.join(pw.pw_dir, ".local/share/facewatch/owner.npy")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != pw.pw_uid:
            raise PermissionError("face file is not a regular file owned by the user")
        owner = np.load(fh, allow_pickle=False)
    if owner.ndim != 2 or owner.shape[1] != EMBEDDING_DIM or owner.shape[0] == 0:
        raise ValueError("face file has unexpected shape")
    return owner.astype(np.float32)


def covered(frame: np.ndarray) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < 35.0 or float(gray.std()) < 12.0


def verify(owner: np.ndarray) -> tuple[bool, float]:
    engine = FaceEngine(MIN_FACE_PX)
    cam = Camera(CAMERA_INDEX)
    matches, best = 0, 0.0
    deadline = time.monotonic() + DEADLINE_SECONDS
    try:
        while time.monotonic() < deadline:
            frame = cam.read()
            if frame is None:
                time.sleep(0.2)  # camera may still be held by the monitor for a moment
                continue
            if covered(frame):
                continue
            faces = engine.faces(frame)
            if len(faces) != 1:  # nobody, or more than one person: don't decide on this frame
                continue
            score = best_score(engine.embed(frame, faces[0]), owner)
            best = max(best, score)
            if score >= UNLOCK_THRESHOLD:
                matches += 1
                if matches >= REQUIRED_MATCHES:
                    return True, best
    finally:
        cam.release()
    return False, best


def _hard_timeout(signum, frame) -> None:
    log("ERROR", "unlock timed out", timeout_seconds=HARD_TIMEOUT_SECONDS)
    os._exit(1)  # never leave the lock screen waiting; fall back to the password


def main() -> int:
    signal.signal(signal.SIGALRM, _hard_timeout)
    signal.alarm(HARD_TIMEOUT_SECONDS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="skip PAM/lock checks, just verify the face")
    ap.add_argument("--user")
    args = ap.parse_args()

    if args.test:
        user = args.user or os.environ.get("SUDO_USER")
    else:
        if os.environ.get("PAM_TYPE") != "auth":
            return 1
        user = os.environ.get("PAM_USER")
    if not user:
        return 1

    try:
        pw = pwd.getpwnam(user)
        if not args.test and not has_locked_session(user):
            log("INFO", "unlock skipped", reason="no_locked_session", user_uid=pw.pw_uid)
            return 1
        owner = load_owner(pw)
        ok, best = verify(owner)
    except Exception as exc:  # never block login on our errors; fall back to the password
        log("ERROR", "unlock failed", error_type=type(exc).__name__, error=str(exc))
        return 1

    log("INFO", "unlock attempt", result="success" if ok else "rejected",
        best_score=round(best, 3), user_uid=pw.pw_uid)
    if args.test:
        print("RESULT:", "MATCH - would unlock" if ok else "NO MATCH - password needed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
