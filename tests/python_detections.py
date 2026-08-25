#!/usr/bin/env python3
"""Print the detections the tutorial's Python pipeline produces.

Deliberately reuses the functions from `python/yolo_coco_detect.py` rather than
re-implementing them, so what is tested is exactly what the tutorial publishes.

    python3 tests/python_detections.py models/yolo11n.onnx data/bus.jpg ...
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from yolo_coco_detect import INPUT_SIZE, build_network, letterbox, postprocess  # noqa: E402

CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45


def main():
    if len(sys.argv) < 3:
        sys.exit(f"usage: {sys.argv[0]} <model.onnx> <image> [image ...]")

    model, images = sys.argv[1], sys.argv[2:]
    net = build_network(model, use_cuda=False, fp16=False)

    for path in images:
        frame = cv2.imread(path)
        if frame is None:
            sys.exit(f"cannot read {path}")

        padded, ratio, pad_left, pad_top = letterbox(frame)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE),
                                     swapRB=True, crop=False)
        net.setInput(blob)
        output = net.forward()

        print(f"--- {Path(path).name}  {frame.shape[1]}x{frame.shape[0]} "
              f"-> letterbox r={ratio:.4f} pad_left={pad_left} pad_top={pad_top}")
        print(f"    raw output shape {output.shape[0]} x {output.shape[1]} x {output.shape[2]}")

        detections = postprocess(output, ratio, pad_left, pad_top, frame.shape,
                                 CONF_THRESHOLD, NMS_THRESHOLD)
        for det in sorted(detections, key=lambda d: -d["confidence"]):
            x, y, w, h = det["box"]
            print(f"    {det['label']:<12} {det['confidence']:.3f}  "
                  f"x={x:<5} y={y:<5} w={w:<5} h={h}")


if __name__ == "__main__":
    main()
