#!/usr/bin/env bash
#
# Export a COCO-pretrained YOLO11 model to an ONNX file that OpenCV's DNN
# module can load. Ultralytics is only needed here, never at inference time,
# so it is installed into a throwaway virtual environment.
#
#   ./export_yolo11.sh          # defaults to yolo11s
#   ./export_yolo11.sh yolo11n  # nano, for slower GPUs and Jetson
#
set -euo pipefail

MODEL="${1:-yolo11s}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$(mktemp -d)/yolo-export"

echo "Creating a temporary export environment in ${VENV}"
python3 -m venv "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet ultralytics onnx onnxslim

cd "${HERE}"
yolo export model="${MODEL}.pt" format=onnx imgsz=640 opset=12 \
            simplify=True dynamic=False nms=False

deactivate
rm -rf "$(dirname "${VENV}")"

echo
echo "Wrote ${HERE}/${MODEL}.onnx"
python3 - "${HERE}/${MODEL}.onnx" <<'PY'
import sys
try:
    import onnx
except ImportError:
    sys.exit(0)
shape = [d.dim_value for d in onnx.load(sys.argv[1]).graph.output[0].type.tensor_type.shape.dim]
print("Output tensor shape:", shape, "(expected [1, 84, 8400])")
PY
