#!/usr/bin/env bash
# Installs facewatch face-unlock for the GNOME lock screen.
#   sudo ./install-unlock.sh            install + self-test + enable in PAM
#   sudo ./install-unlock.sh --remove   take it out of PAM again (files in /opt stay)
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
SRC="$(cd "$(dirname "$0")" && pwd)"
DST=/opt/facewatch
PAM_FILE=/etc/pam.d/gdm-password
BACKUP=/etc/pam.d/gdm-password.facewatch.bak
LOG=/var/log/facewatch-unlock.log
MARK_START="# >>> facewatch face unlock >>>"
MARK_END="# <<< facewatch face unlock <<<"
RULE="auth    sufficient      pam_exec.so quiet log=$LOG /usr/bin/python3 -I $DST/facewatch_unlock.py"

remove_rule() {
    sed -i "/^$MARK_START\$/,/^$MARK_END\$/d" "$PAM_FILE"
}

if [[ "${1:-}" == "--remove" ]]; then
    remove_rule
    echo "facewatch removed from $PAM_FILE (backup kept at $BACKUP)"
    exit 0
fi

REAL_USER="${SUDO_USER:?run via sudo from your own account}"
REAL_UID="$(id -u "$REAL_USER")"
user_systemctl() { sudo -u "$REAL_USER" XDG_RUNTIME_DIR="/run/user/$REAL_UID" systemctl --user "$@"; }

echo "==> Installing system packages (python3-opencv, python3-numpy)"
apt-get install -y python3-opencv python3-numpy >/dev/null

echo "==> Copying code and models to $DST (root-owned)"
install -d -o root -g root -m 755 "$DST" "$DST/models"
install -o root -g root -m 644 "$SRC/facewatch.py" "$SRC/facewatch_unlock.py" "$DST/"
install -o root -g root -m 644 "$SRC"/models/*.onnx "$DST/models/"
( cd "$DST/models" && sha256sum -c --quiet - <<'EOF'
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx
EOF
)
[[ -f "$LOG" ]] || install -o root -g root -m 600 /dev/null "$LOG"

echo "==> Self-test: look at the camera for a few seconds..."
user_systemctl stop facewatch.service || true
set +e
/usr/bin/python3 -I "$DST/facewatch_unlock.py" --test --user "$REAL_USER"
TEST_RC=$?
set -e
user_systemctl start facewatch.service || true
if [[ $TEST_RC -ne 0 ]]; then
    echo "Self-test did not match your face; PAM was NOT changed. Check light and retry." >&2
    exit 1
fi

echo "==> Enabling in $PAM_FILE"
[[ -f "$BACKUP" ]] || cp -a "$PAM_FILE" "$BACKUP"
remove_rule
awk -v s="$MARK_START" -v r="$RULE" -v e="$MARK_END" '
    !done && /^@include common-auth/ { print s; print r; print e; done=1 }
    { print }
    END { if (!done) exit 3 }
' "$PAM_FILE" > "$PAM_FILE.facewatch.tmp"
chmod --reference="$PAM_FILE" "$PAM_FILE.facewatch.tmp"
mv "$PAM_FILE.facewatch.tmp" "$PAM_FILE"
grep -n -A1 "$MARK_START" "$PAM_FILE"

echo
echo "Done. Lock with Super+L, press a key, look at the camera."
echo "Log:     sudo tail -f $LOG"
echo "Disable: sudo $SRC/install-unlock.sh --remove"
echo "Restore: sudo cp $BACKUP $PAM_FILE"
