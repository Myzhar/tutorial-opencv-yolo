#!/usr/bin/env bash
#
# Verify that the Python and C++ detectors from the tutorial agree with each
# other, and with a golden reference produced by Ultralytics itself running the
# same ONNX file.
#
# Requires: yolo11n.onnx in models/ (see models/export_yolo11.sh) and the
# sample images in data/ (see data/download_samples.sh).
#
#   ./tests/run_tests.sh
#   OpenCV_DIR=/opt/opencv-5.1.0/lib/cmake/opencv5 ./tests/run_tests.sh
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${HERE}")"
MODEL="${ROOT}/models/yolo11n.onnx"
IMAGES=("${ROOT}/data/bus.jpg" "${ROOT}/data/zidane.jpg")
OUT="$(mktemp -d)"
trap 'rm -rf "${OUT}"' EXIT

for f in "${MODEL}" "${IMAGES[@]}"; do
  [ -f "${f}" ] || { echo "missing ${f}"; exit 1; }
done

echo "==> Python detector"
python3 "${HERE}/python_detections.py" "${MODEL}" "${IMAGES[@]}" > "${OUT}/python.txt"
cat "${OUT}/python.txt"

echo
echo "==> Building C++ harness"
cmake -S "${HERE}" -B "${OUT}/build" -D CMAKE_BUILD_TYPE=Release \
      ${OpenCV_DIR:+-D OpenCV_DIR="${OpenCV_DIR}"} > "${OUT}/cmake.log" 2>&1 \
  || { cat "${OUT}/cmake.log"; exit 1; }
cmake --build "${OUT}/build" -j"$(nproc)" > "${OUT}/build.log" 2>&1 \
  || { cat "${OUT}/build.log"; exit 1; }
grep "Tests building against OpenCV" "${OUT}/cmake.log"

echo
echo "==> C++ detector"
"${OUT}/build/cpp_detections" "${MODEL}" "${IMAGES[@]}" > "${OUT}/cpp.txt"
cat "${OUT}/cpp.txt"

echo
echo "==> Python vs C++"
diff -u "${OUT}/python.txt" "${OUT}/cpp.txt" && echo "    identical"

echo
echo "==> Against the Ultralytics reference"
diff -u "${HERE}/expected_yolo11n.txt" "${OUT}/cpp.txt" && echo "    identical"

echo
echo "All checks passed."
