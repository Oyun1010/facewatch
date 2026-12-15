# facewatch

A small tool that automatically locks and unlocks your Linux (GNOME) screen by recognizing your face through the webcam.

Faces are detected with OpenCV's [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) model and identified with the [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) model. No dlib and no compiling required.

## How it works

| Situation (screen unlocked) | Action |
|---|---|
| Someone else alone at the camera | Locks after 1 s |
| Camera covered (dark / featureless image) | Locks in about 1 s |
| Nobody at the camera | Locks after 10 s |
| Owner + someone else | Warning after 60 s (no lock) |

| Situation (screen locked) | Action |
|---|---|
| Owner's face | Unlocks in 1–2 s (PAM) |
| Unknown face / two people / camera covered | Normal password |
| First login after boot | Always password (so the keyring unlocks) |

While the screen is locked, the monitor service releases the camera so the unlock module can use it.

## Install

```bash
git clone <this repo> ~/apps/facewatch
cd ~/apps/facewatch
./setup.sh                                     # venv, OpenCV, models, systemd unit
.venv/bin/python facewatch.py enroll           # register your face (15 samples)
.venv/bin/python facewatch.py test             # check match scores (Ctrl+C to stop)
systemctl --user enable --now facewatch        # start auto-lock
sudo ./install-unlock.sh                       # (optional) face unlock
```

`install-unlock.sh` installs `python3-opencv` via apt and copies the code to a root-owned `/opt/facewatch`. It then runs a self-test and only if that passes adds a `pam_exec` line to `/etc/pam.d/gdm-password`. The original file is backed up as `gdm-password.facewatch.bak`.

## Configuration

Add options to the `ExecStart` line in `facewatch.service`:

```
--absent-seconds 10     lock after this long with nobody at the camera
--stranger-seconds 1    lock after this long with someone else at the camera
--covered-seconds 0.5   lock after this long with the camera covered
--onlooker-seconds 60   warn when someone else is next to you this long
--threshold 0.40        score needed to count as the owner (cosine similarity)
--stranger-threshold 0.25  score below which a face counts as a stranger (in between: ignored)
--min-face-px 70        ignore faces smaller than this (people in the background)
--det-score 0.7         face detector confidence; low-confidence faces count only if they match you
--debug                 log every check (development only)
```

Then: `systemctl --user daemon-reload && systemctl --user restart facewatch`

## Logs

```bash
journalctl --user -u facewatch -f -o cat      # auto-lock (JSON)
sudo tail -f /var/log/facewatch-unlock.log    # unlock (JSON)
```

## Uninstall

```bash
sudo ./install-unlock.sh --remove
systemctl --user disable --now facewatch
rm ~/.config/systemd/user/facewatch.service
rm -r ~/.local/share/facewatch                 # enrolled face
```

## Limitations

- Uses a regular RGB webcam (not IR), so **a photo or video of you may be able to unlock it.** Treat it as a convenience layer, not a replacement for your password.
- No images are stored. Only 128-dimensional face embeddings are saved in `~/.local/share/facewatch/owner.npy` (mode 0600).
- Tested on Ubuntu 26.04, GNOME (Wayland, GDM).
