#!/usr/bin/env bash
# GestureVoice helper script.
#
#   ./run.sh setup      create the virtual environment and install dependencies
#   ./run.sh download   download + verify the RealSign ISL dataset
#   ./run.sh train      train the CNN and save models/gesturevoice_model.keras
#   ./run.sh evaluate   test-set metrics, plots and confusion matrix
#   ./run.sh app        launch the live webcam application (voice on)
#   ./run.sh selftest   headless camera + model check (no window, no audio)
#   ./run.sh all        download -> train -> evaluate -> app
#
# Landmark edition (C, L, O, T, U, V only)
#   ./run.sh extract    extract landmark features from the labelled dataset
#   ./run.sh collect    collect landmark samples from your own hand
#   ./run.sh train-lm   train the six-class landmark MLP
#   ./run.sh app-lm     launch the landmark app (voice on)

set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="$PYTHON_BIN"
fi

# This project lives on an external (exFAT) volume, where macOS writes "._*"
# AppleDouble files next to every file. They break image scans and matplotlib
# style loading, so prune them.
clean_appledouble() {
  find . -name '._*' -not -path './.freebuff/*' -not -path './.git/*' -delete 2>/dev/null || true
}

case "${1:-}" in
  setup)
    clean_appledouble
    "$PYTHON_BIN" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    clean_appledouble
    .venv/bin/python -c "import tensorflow, cv2, sklearn; print('environment ready')"
    ;;
  download)
    clean_appledouble
    "$PY" download_dataset.py
    ;;
  train)
    clean_appledouble
    "$PY" src/train.py "${@:2}"
    ;;
  evaluate)
    clean_appledouble
    "$PY" src/evaluate.py "${@:2}"
    ;;
  app)
    clean_appledouble
    "$PY" app.py "${@:2}"
    ;;
  selftest)
    clean_appledouble
    "$PY" app.py --selftest 40 --no-speech
    ;;
  extract)
    clean_appledouble
    "$PY" src/extract_landmarks.py "${@:2}"
    ;;
  collect)
    clean_appledouble
    "$PY" collect_landmarks.py "${@:2}"
    ;;
  train-lm)
    clean_appledouble
    "$PY" src/train_landmarks.py "${@:2}"
    ;;
  app-lm)
    clean_appledouble
    "$PY" app_landmark.py "${@:2}"
    ;;
  selftest-lm)
    clean_appledouble
    "$PY" app_landmark.py --selftest 40 --no-speech
    ;;
  all)
    "$0" download
    "$0" train
    "$0" evaluate
    "$0" app
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 1
    ;;
esac
