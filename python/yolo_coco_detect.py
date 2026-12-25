#!/usr/bin/env python3
"""Real-time COCO object detection with YOLO, OpenCV DNN and CUDA.

    python3 yolo_coco_detect.py --model yolo11s.onnx --source 0
    python3 yolo_coco_detect.py --model yolo11s.onnx --source desk.mp4 --classes person,cup,laptop
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# COCO class names, in the exact order the network scores them.
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

INPUT_SIZE = 640
PAD_VALUE = 114

def _class_color(class_id):
    """Deterministic, well-separated colors via a golden-ratio walk around the
    hue circle. Same formula as the C++ version, so both draw identical boxes."""
    hue = int((class_id * 0.61803398875 * 180.0) % 180.0)
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


COLORS = [_class_color(i) for i in range(len(COCO_CLASSES))]


def cuda_device_available():
    """True if this OpenCV build can see at least one CUDA device."""
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except (AttributeError, cv2.error):
        return False


def build_network(model_path, use_cuda, fp16):
    """Load the ONNX graph and pin it to the requested backend."""
    if not os.path.isfile(model_path):
        sys.exit(f"Model file not found: {model_path}")

    if hasattr(cv2.dnn, "ENGINE_CLASSIC"):
        # OpenCV 5.0: only the classic engine has a CUDA backend.
        net = cv2.dnn.readNetFromONNX(model_path, cv2.dnn.ENGINE_CLASSIC)
    elif use_cuda and hasattr(cv2.dnn, "ENGINE_ORT"):
        # OpenCV 5.1: the built-in engine has no CUDA version of the Resize
        # layer, so it would run all of YOLO on the CPU. ONNX Runtime can use the
        # GPU. Without WITH_ONNXRUNTIME=ON, OpenCV warns and uses its own engine.
        net = cv2.dnn.readNetFromONNX(model_path, cv2.dnn.ENGINE_ORT)
    elif hasattr(cv2.dnn, "ENGINE_AUTO"):
        # OpenCV 5.1 on the CPU: the default engine is the right one.
        net = cv2.dnn.readNetFromONNX(model_path)
    else:
        # OpenCV 4.x: a single engine, no parameter to pass.
        net = cv2.dnn.readNetFromONNX(model_path)

    if use_cuda:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(
            cv2.dnn.DNN_TARGET_CUDA_FP16 if fp16 else cv2.dnn.DNN_TARGET_CUDA
        )
    else:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    return net


def letterbox(image):
    """Scale to fit INPUT_SIZE without distortion, then pad the remainder.

    Returns the padded image plus everything needed to invert the transform.
    """
    height, width = image.shape[:2]
    ratio = min(INPUT_SIZE / height, INPUT_SIZE / width)
    new_w = min(INPUT_SIZE, round(width * ratio))
    new_h = min(INPUT_SIZE, round(height * ratio))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w, pad_h = INPUT_SIZE - new_w, INPUT_SIZE - new_h
    left, top = pad_w // 2, pad_h // 2
    padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                                cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return padded, ratio, left, top


def postprocess(output, ratio, pad_left, pad_top, frame_shape,
                conf_threshold, nms_threshold, keep_ids=None):
    """Turn the raw 1x84x8400 tensor into a list of detections."""
    # (84, 8400) -> (8400, 84): one candidate per row.
    predictions = np.squeeze(output).T

    class_scores = predictions[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    keep = confidences >= conf_threshold
    if keep_ids is not None:
        keep &= np.isin(class_ids, keep_ids)
    if not np.any(keep):
        return []

    class_ids = class_ids[keep]
    confidences = confidences[keep]
    cx, cy, w, h = predictions[keep, :4].T

    # Undo the letterbox: network pixels -> frame pixels.
    x = (cx - w * 0.5 - pad_left) / ratio
    y = (cy - h * 0.5 - pad_top) / ratio
    w = w / ratio
    h = h / ratio

    # Clip, so a half-visible object does not draw outside the frame.
    frame_h, frame_w = frame_shape[:2]
    x2 = np.clip(x + w, 0, frame_w)
    y2 = np.clip(y + h, 0, frame_h)
    x = np.clip(x, 0, frame_w)
    y = np.clip(y, 0, frame_h)
    boxes = np.stack((x, y, x2 - x, y2 - y), axis=1)

    # Per-class NMS: a person and the bicycle they are on must not suppress
    # each other.
    indices = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), confidences.tolist(), class_ids.tolist(),
        conf_threshold, nms_threshold,
    )
    if len(indices) == 0:
        return []

    detections = []
    for i in np.asarray(indices).flatten():
        bx, by, bw, bh = boxes[i]
        detections.append({
            "class_id": int(class_ids[i]),
            "label": COCO_CLASSES[class_ids[i]],
            "confidence": float(confidences[i]),
            # round(), not int(): matches cvRound() in the C++ version and
            # Ultralytics itself. Truncating biases every box toward the origin.
            "box": (round(bx), round(by), round(bw), round(bh)),
        })
    return detections


def draw(frame, detections):
    """Draw boxes and labels in place."""
    for det in detections:
        x, y, w, h = det["box"]
        color = COLORS[det["class_id"]]
        label = f'{det["label"]} {det["confidence"]:.2f}'

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y, th + 4)
        cv2.rectangle(frame, (x, top - th - 4), (x + tw + 4, top + baseline - 2),
                      color, cv2.FILLED)
        cv2.putText(frame, label, (x + 2, top - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def parse_class_filter(spec):
    """'person,cell_phone' -> array of class indices, or None for 'everything'."""
    if not spec:
        return None
    ids = []
    for raw in spec.split(","):
        name = raw.strip().lower().replace("_", " ")
        if name not in COCO_CLASSES:
            sys.exit(f"Unknown COCO class: '{name}'")
        ids.append(COCO_CLASSES.index(name))
    return np.array(ids)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="path to the YOLO .onnx file")
    parser.add_argument("--source", default="0",
                        help="camera index, video file or stream URL (default: 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--classes", default="",
                        help="comma-separated COCO classes to keep, e.g. person,cup,laptop")
    parser.add_argument("--cpu", action="store_true", help="force CPU inference")
    parser.add_argument("--fp16", action="store_true",
                        help="use the CUDA FP16 target (compute capability >= 5.3)")
    args = parser.parse_args()

    use_cuda = not args.cpu and cuda_device_available()
    if not args.cpu and not use_cuda:
        print("!" * 72)
        print("! No CUDA device visible to OpenCV - inference will run on the CPU.")
        print("! Check cv2.getBuildInformation() for 'NVIDIA CUDA: YES'.")
        print("!" * 72)

    net = build_network(args.model, use_cuda, args.fp16)
    keep_ids = parse_class_filter(args.classes)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {args.source}")

    # Warm-up. The first forward() on the CUDA backend also runs cuDNN's
    # algorithm selection and can take seconds. Never benchmark that one.
    print("Warming up...")
    net.setInput(np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32))
    net.forward()
    target = "GPU" + (" (FP16)" if args.fp16 else "") if use_cuda else "CPU"
    print(f"Ready - requested device: {target}. Press 'q' to quit.")

    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        loop_start = time.perf_counter()

        padded, ratio, pad_left, pad_top = letterbox(frame)
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1 / 255.0,
                                     size=(INPUT_SIZE, INPUT_SIZE),
                                     swapRB=True, crop=False)
        inference_start = time.perf_counter()
        net.setInput(blob)
        output = net.forward()
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        detections = postprocess(output, ratio, pad_left, pad_top, frame.shape,
                                 args.conf, args.nms, keep_ids)
        draw(frame, detections)

        # Exponential moving average, so the number stays readable.
        instant = 1.0 / max(time.perf_counter() - loop_start, 1e-6)
        fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant

        cv2.putText(frame,
                    f"{fps:5.1f} FPS | inference {inference_ms:5.1f} ms | "
                    f"{len(detections)} objects",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("YOLO + OpenCV DNN", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
