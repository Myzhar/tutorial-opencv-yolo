# Detecting Everyday Objects with YOLO, OpenCV DNN and CUDA

Companion source code for the tutorial:

### 📖 [Detecting Everyday Objects with YOLO, OpenCV DNN and CUDA](https://myzhar.tech/tutorials/opencv/yolo-object-detection-cuda/)

Run a COCO-trained YOLO model in real time using nothing but **OpenCV** and an **NVIDIA® GPU**. No PyTorch at
runtime, no Python at runtime if you do not want it: the `dnn` module loads an ONNX file, runs it through its
CUDA backend, and hands you back a tensor.

The tutorial explains the parts that are easy to get subtly wrong, and this repository holds the code it
publishes, verbatim:

- the **letterbox** and its inverse, the single most common source of shifted boxes;
- the `1 x 84 x 8400` output tensor and how to decode it;
- per-class non-maximum suppression;
- and the **OpenCV 5 engine trap**, where the rewritten DNN engine silently ignores your request for the GPU.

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

- **OpenCV 4.12.0 or newer**, or 5.0.0. Earlier 4.x releases hit a layer-fusion bug that breaks YOLO11 on the
  CUDA backend ([opencv#26566](https://github.com/opencv/opencv/issues/26566), fixed in 4.12.0).
- **Python 3.8+** with NumPy, or a **C++17** toolchain.
- For GPU inference: an NVIDIA® GPU, the CUDA™ Toolkit and cuDNN, and an OpenCV **built from source** with
  `WITH_CUDA=ON WITH_CUDNN=ON OPENCV_DNN_CUDA=ON`. The `opencv-python` wheels on PyPI and the distribution
  packages are all built without it; they accept `DNN_BACKEND_CUDA`, print one warning to stderr, and then run
  on the CPU anyway. The tutorial walks through the build.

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

# Half precision, for roughly a 1.5-2x speed-up on Turing and newer
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --fp16

# Force CPU, to see what the GPU is buying you
python3 python/yolo_coco_detect.py --model models/yolo11n.onnx --cpu
```

Run the last two back to back: the difference between the `inference` figures in the overlay is the whole point
of the tutorial.

### C++

```bash
cmake -S cpp -B cpp/build -D CMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j$(nproc)

./cpp/build/yolo_coco_detect models/yolo11n.onnx 0
./cpp/build/yolo_coco_detect models/yolo11n.onnx clip.mp4 --fp16
```

If you built a CUDA-enabled OpenCV into `/usr/local` but the system also carries a `libopencv-dev` package,
CMake will often pick the system one and your GPU will sit idle. Watch the `Building against OpenCV ...` line
that the build prints, and pass `-D OpenCV_DIR=/usr/local/lib/cmake/opencv4` to be certain.

## Tests

`tests/run_tests.sh` runs both detectors over the sample images and checks three things: that Python and C++
produce the same detections, that both match a golden reference, and that the C++ side still builds.

```bash
./tests/run_tests.sh
# or, against a specific OpenCV:
OpenCV_DIR=/usr/local/lib/cmake/opencv4 ./tests/run_tests.sh
```

The reference in [`tests/expected_yolo11n.txt`](tests/expected_yolo11n.txt) was produced by **Ultralytics
itself** running the same `yolo11n.onnx` through ONNX Runtime, so a passing run means this pipeline reproduces
the upstream result rather than merely being self-consistent. Both implementations currently match it exactly,
class for class and pixel for pixel, on both images.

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
