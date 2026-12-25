# YOLO Object Detection with OpenCV DNN, ONNX and CUDA

Companion source code for the tutorial:

## 📖 [YOLO Object Detection with OpenCV DNN, ONNX and CUDA](https://myzhar.tech/tutorials/opencv/yolo-object-detection-cuda/)

Run a COCO-trained YOLO model in real time with **OpenCV** and an **NVIDIA® GPU**. No PyTorch at runtime, no
Python at runtime if you do not want it: the `dnn` module loads an ONNX file, runs it on the GPU, and hands you
back a tensor.

**Updated for OpenCV 5.1.0.** The code also runs on OpenCV 5.0.0 and 4.12.0, both tested with CUDA 12.9.

The tutorial explains the parts that are easy to get subtly wrong, and this repository holds the code it
publishes, verbatim:

- the **letterbox** and its inverse, the single most common source of shifted boxes;
- the `1 x 84 x 8400` output tensor and how to decode it;
- per-class non-maximum suppression;
- and the **OpenCV 5 engine trap**, where your request for the GPU ends up on the CPU.

## What is in here

| Path | Contents |
| :--- | :------- |
| [`python/yolo_coco_detect.py`](python/yolo_coco_detect.py) | The complete Python detector from the tutorial |
| [`cpp/yolo_coco_detect.cpp`](cpp/yolo_coco_detect.cpp) | The same detector in C++17 |
| [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt) | Build file for the C++ version |
| [`models/export_yolo11.sh`](models/export_yolo11.sh) | Exports a COCO-pretrained YOLO11 model to ONNX |
| [`data/download_samples.sh`](data/download_samples.sh) | Fetches the two sample images used by the tests |
| [`tests/run_tests.sh`](tests/run_tests.sh) | Checks that Python and C++ agree, and match a reference |

The two detector files are kept **identical to the code printed in the tutorial**. If you spot a difference,
that is a bug in this repository.

## Requirements

- **OpenCV 5.1.0**, 5.0.0, or 4.x from 4.12.0. Earlier 4.x releases hit a layer-fusion bug that breaks YOLO11 on the
  CUDA backend ([opencv#26566](https://github.com/opencv/opencv/issues/26566), fixed in 4.12.0).
- **Python 3.8+** with NumPy, or a **C++17** toolchain.
- For GPU inference: an NVIDIA® GPU, the CUDA™ Toolkit and cuDNN, and an OpenCV **built from source** with
  `WITH_CUDA=ON WITH_CUDNN=ON OPENCV_DNN_CUDA=ON`. The `opencv-python` wheels on PyPI and the distribution
  packages are all built without it; they accept `DNN_BACKEND_CUDA`, print a warning to stderr, and then run
  on the CPU anyway. The tutorial walks through the build.

### Which engine runs YOLO11 on the GPU

The code selects the engine for you, but the OpenCV build must support it:

| OpenCV | Engine used with CUDA | What the build needs |
| :----- | :-------------------- | :------------------- |
| 5.1.0  | `ENGINE_ORT` (ONNX Runtime) | Also `WITH_ONNXRUNTIME=ON` and `DOWNLOAD_ONNXRUNTIME_GPU=ON`; x86_64 only, CUDA 12.x from 12.8, cuDNN 9 |
| 5.0.0  | `ENGINE_CLASSIC` | CUDA and cuDNN |
| 4.12+  | The only one | CUDA and cuDNN |

OpenCV 5.1's own CUDA backend cannot run YOLO11 yet: it has no CUDA version of the `Resize` layer, and one missing
layer sends the whole network to the CPU. Two things to know about ONNX Runtime in OpenCV 5.1.0:

- `cmake --install` does not copy the two ONNX Runtime libraries that enable CUDA. Copy them by hand, as shown in
  the [tutorial](https://myzhar.tech/tutorials/opencv/yolo-object-detection-cuda/#building-opencv-with-the-cuda-dnn-backend).
  If you see `CUDA EP unavailable` after `Warming up...`, inference is on the CPU.
- With CUDA active, expect the program to end with `corrupted double-linked list` while it is closing. The detections
  are complete by then, but the exit code is not zero. The
  [installation tutorial](https://myzhar.tech/tutorials/opencv/installing-opencv5-cuda-ubuntu/#44-optional-onnx-runtime-for-models-the-cuda-backend-cannot-run)
  has a workaround.

## Quick start

Export a model and grab the sample images:

```bash
./models/export_yolo11.sh yolo11n     # writes models/yolo11n.onnx
./data/download_samples.sh            # writes data/bus.jpg and data/zidane.jpg
```

### Python

```bash
pip install -r python/requirements.txt

# Webcam, everything COCO knows about
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --source 0

# A recorded clip, only the things on your desk
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --source desk.mp4 \
        --classes person,cup,laptop,cell_phone,book

# Half precision: a moderate gain on 4.x and 5.0, no effect with ENGINE_ORT on 5.1
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --fp16

# Force CPU, to see what the GPU is buying you
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --cpu
```

Run the first and the last one back to back: the difference between the `inference` figures in the overlay is the whole point
of the tutorial.

### C++

```bash
cmake -S cpp -B cpp/build -D CMAKE_BUILD_TYPE=Release \
      -D OpenCV_DIR=/opt/opencv-5.1.0/lib/cmake/opencv5      # opencv4 for 4.x
cmake --build cpp/build -j$(nproc)

./cpp/build/yolo_coco_detect models/yolo11n.onnx 0
./cpp/build/yolo_coco_detect models/yolo11n.onnx clip.mp4 --fp16
```

Set `OpenCV_DIR` to the location of your CUDA build. Without it, CMake can pick the `libopencv-dev` package of the
system, and your GPU will sit idle. Watch the `Building against OpenCV ...` line that the build prints.

## Tests

`tests/run_tests.sh` runs both detectors over the sample images and checks three things: that Python and C++
produce the same detections, that both match a golden reference, and that the C++ side still builds.

```bash
./tests/run_tests.sh
# or, against a specific OpenCV:
OpenCV_DIR=/opt/opencv-5.1.0/lib/cmake/opencv5 ./tests/run_tests.sh
```

The reference in [`tests/expected_yolo11n.txt`](tests/expected_yolo11n.txt) was produced by **Ultralytics
itself** running the same `yolo11n.onnx` through ONNX Runtime, so a passing run means this pipeline reproduces
the upstream result rather than merely being self-consistent. With OpenCV 5.1.0, both
implementations match it exactly, class for class and pixel for pixel, on both images.

The checks run on the CPU, so they do not exercise the CUDA backend. Verifying the GPU path needs a
CUDA-enabled OpenCV build; see the "Verifying that CUDA is really being used" section of the tutorial.

## Licence

The code in this repository is **MIT** licensed; see [LICENSE](LICENSE).

The **model weights are not**. YOLO11 and the Ultralytics tooling used by `models/export_yolo11.sh` are
released under **AGPL-3.0** or a paid Enterprise licence. AGPL is a strong copyleft licence with a network
clause: for a hobby project or internal research this is a non-issue, for a commercial product it very much is
one. If that does not work for you, [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) is Apache-2.0,
COCO-trained, and supported by OpenCV's DNN module. The pipeline here works for it too, with a different
pre-processing normalisation and an output layout that carries an extra objectness column.

The sample images are fetched from Ultralytics at test time rather than committed here, for the same reason.

## Author

**Walter Lucetti** ([Myzhar](https://github.com/Myzhar))

More tutorials on robotics, computer vision and AI: [myzhar.tech](https://myzhar.tech/tutorials/)
