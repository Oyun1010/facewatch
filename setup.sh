#!/usr/bin/env bash
# User-level setup: venv + OpenCV, face models (sha256-checked), systemd user service.
set -euo pipefail
cd "$(dirname "$0")"
DIR="$PWD"

if [[ ! -x .venv/bin/python ]]; then
    if python3 -m venv .venv 2>/dev/null; then :; else
        # python3-venv not installed: create without pip and bootstrap it
        rm -rf .venv
        python3 -m venv --without-pip .venv
        tmp="$(mktemp)"; curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$tmp"
        .venv/bin/python -I "$tmp" -q; rm -f "$tmp"
    fi
fi
.venv/bin/pip install -q -r requirements.txt

mkdir -p models
base=https://github.com/opencv/opencv_zoo/raw/main/models
[[ -f models/face_detection_yunet_2023mar.onnx ]] || curl -fsSL -o models/face_detection_yunet_2023mar.onnx "$base/face_detection_yunet/face_detection_yunet_2023mar.onnx"
[[ -f models/face_recognition_sface_2021dec.onnx ]] || curl -fsSL -o models/face_recognition_sface_2021dec.onnx "$base/face_recognition_sface/face_recognition_sface_2021dec.onnx"
( cd models && sha256sum -c --quiet - <<'SUMS'
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx
0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx
SUMS
)

mkdir -p ~/.config/systemd/user
sed "s|%h/apps/facewatch|$DIR|g" facewatch.service > ~/.config/systemd/user/facewatch.service
systemctl --user daemon-reload

echo "Setup done. Next:"
echo "  $DIR/.venv/bin/python $DIR/facewatch.py enroll     # register your face"
echo "  systemctl --user enable --now facewatch           # start auto-lock"
echo "  sudo $DIR/install-unlock.sh                       # optional: face unlock"
