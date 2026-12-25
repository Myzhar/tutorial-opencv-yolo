// Real-time COCO object detection with YOLO, OpenCV DNN and CUDA.
//
//   ./yolo_coco_detect yolo11s.onnx 0
//   ./yolo_coco_detect yolo11s.onnx desk.mp4 --fp16

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace
{

constexpr int   kInputSize     = 640;
constexpr float kPadValue      = 114.0F;
constexpr float kConfThreshold = 0.25F;
constexpr float kNmsThreshold  = 0.45F;

// COCO class names, in the exact order the network scores them.
const std::vector<std::string> kCocoClasses = {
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
    "hair drier", "toothbrush"};

struct Detection
{
    int      classId    = 0;
    float    confidence = 0.0F;
    cv::Rect box;
};

/// Everything needed to invert the letterbox transform.
struct LetterboxInfo
{
    float ratio   = 1.0F;
    int   padLeft = 0;
    int   padTop  = 0;
};

LetterboxInfo letterbox(const cv::Mat& src, cv::Mat& dst)
{
    LetterboxInfo info;
    info.ratio = std::min(static_cast<float>(kInputSize) / static_cast<float>(src.rows),
                          static_cast<float>(kInputSize) / static_cast<float>(src.cols));

    const int newW = std::min<int>(kInputSize, static_cast<int>(std::lround(src.cols * info.ratio)));
    const int newH = std::min<int>(kInputSize, static_cast<int>(std::lround(src.rows * info.ratio)));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    const int padW = kInputSize - newW;
    const int padH = kInputSize - newH;
    info.padLeft   = padW / 2;
    info.padTop    = padH / 2;

    cv::copyMakeBorder(resized, dst,
                       info.padTop, padH - info.padTop,
                       info.padLeft, padW - info.padLeft,
                       cv::BORDER_CONSTANT, cv::Scalar::all(kPadValue));
    return info;
}

cv::dnn::Net createNetwork(const std::string& modelPath, bool useCuda, bool fp16)
{
#if CV_VERSION_MAJOR == 5 && CV_VERSION_MINOR == 0
    // OpenCV 5.0: only the classic engine has a CUDA backend.
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath, cv::dnn::ENGINE_CLASSIC);
#elif CV_VERSION_MAJOR >= 5
    // OpenCV 5.1: the built-in engine has no CUDA version of the Resize layer,
    // so it would run all of YOLO on the CPU. ONNX Runtime can use the
    // GPU. Without WITH_ONNXRUNTIME=ON, OpenCV warns and uses its own engine.
    cv::dnn::Net net = cv::dnn::readNetFromONNX(
        modelPath, useCuda ? cv::dnn::ENGINE_ORT : cv::dnn::ENGINE_AUTO);
#else
    // OpenCV 4.x: a single engine, no parameter to pass.
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
#endif

    if (useCuda)
    {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(fp16 ? cv::dnn::DNN_TARGET_CUDA_FP16
                                     : cv::dnn::DNN_TARGET_CUDA);
    }
    else
    {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    return net;
}

std::vector<Detection> postprocess(const cv::Mat& output,
                                   const LetterboxInfo& info,
                                   const cv::Size& frameSize)
{
    CV_Assert(output.dims == 3);

    const int numClasses = static_cast<int>(kCocoClasses.size());
    const int attributes = output.size[1];   // 84 = 4 + numClasses
    const int candidates = output.size[2];   // 8400
    CV_Assert(attributes == 4 + numClasses);

    // Wrap the tensor as a 2-D matrix without copying, then transpose so that
    // every row is one candidate detection.
    const cv::Mat raw(attributes, candidates, CV_32F,
                      const_cast<float*>(output.ptr<float>()));
    cv::Mat preds;
    cv::transpose(raw, preds);               // candidates x attributes

    std::vector<cv::Rect> boxes;
    std::vector<float>    confidences;
    std::vector<int>      classIds;

    const cv::Rect frameRect(0, 0, frameSize.width, frameSize.height);

    for (int i = 0; i < preds.rows; ++i)
    {
        const float* row = preds.ptr<float>(i);

        // No objectness column in YOLOv8 and later: the class score IS the
        // confidence.
        const cv::Mat scores(1, numClasses, CV_32F, const_cast<float*>(row + 4));
        cv::Point classIdPoint;
        double    confidence = 0.0;
        cv::minMaxLoc(scores, nullptr, &confidence, nullptr, &classIdPoint);

        if (confidence < static_cast<double>(kConfThreshold))
        {
            continue;
        }

        // Center-based letterboxed pixels -> corner-based frame pixels.
        const float cx = row[0];
        const float cy = row[1];
        const float w  = row[2];
        const float h  = row[3];

        const float left = (cx - w * 0.5F - static_cast<float>(info.padLeft)) / info.ratio;
        const float top  = (cy - h * 0.5F - static_cast<float>(info.padTop)) / info.ratio;

        cv::Rect box(cvRound(left), cvRound(top),
                     cvRound(w / info.ratio), cvRound(h / info.ratio));
        box &= frameRect;                    // clip to the visible frame
        if (box.empty())
        {
            continue;
        }

        boxes.push_back(box);
        confidences.push_back(static_cast<float>(confidence));
        classIds.push_back(classIdPoint.x);
    }

    // Per-class NMS: a person and the bicycle they are on must not suppress
    // each other.
    std::vector<int> keep;
    cv::dnn::NMSBoxesBatched(boxes, confidences, classIds,
                             kConfThreshold, kNmsThreshold, keep);

    std::vector<Detection> detections;
    detections.reserve(keep.size());
    for (const int idx : keep)
    {
        detections.push_back({classIds[idx], confidences[idx], boxes[idx]});
    }
    return detections;
}

/// Deterministic, well-separated colors via a golden-ratio walk around the hue circle.
cv::Scalar classColor(int classId)
{
    const auto hue = static_cast<uchar>(std::fmod(classId * 0.61803398875 * 180.0, 180.0));
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 200, 255));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b& c = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(c[0], c[1], c[2]);
}

void draw(cv::Mat& frame, const std::vector<Detection>& detections)
{
    for (const Detection& det : detections)
    {
        const cv::Scalar color = classColor(det.classId);
        cv::rectangle(frame, det.box, color, 2);

        const std::string label =
            kCocoClasses[det.classId] + cv::format(" %.2f", det.confidence);

        int baseline = 0;
        const cv::Size textSize =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int top = std::max(det.box.y, textSize.height + 4);

        cv::rectangle(frame,
                      cv::Point(det.box.x, top - textSize.height - 4),
                      cv::Point(det.box.x + textSize.width + 4, top + baseline - 2),
                      color, cv::FILLED);
        cv::putText(frame, label, cv::Point(det.box.x + 2, top - 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

/// Everything the program does. Wrapped by main() so that an error
/// (a missing model file, a graph it cannot parse) prints one clear line
/// instead of terminating the process with an uncaught exception.
int runDetector(int argc, char** argv)
{
    const cv::String keys =
        "{help h usage ? |       | print this message }"
        "{@model         |<none> | path to the YOLO .onnx file }"
        "{@source        | 0     | camera index, video file or stream URL }"
        "{cpu            | false | force CPU inference }"
        "{fp16           | false | use the CUDA FP16 target }";

    cv::CommandLineParser parser(argc, argv, keys);
    parser.about("YOLO + OpenCV DNN + CUDA object detection");
    if (parser.has("help"))
    {
        parser.printMessage();
        return 0;
    }

    const std::string modelPath = parser.get<std::string>("@model");
    const std::string source    = parser.get<std::string>("@source");
    const bool        forceCpu  = parser.get<bool>("cpu");
    const bool        fp16      = parser.get<bool>("fp16");
    if (!parser.check())
    {
        parser.printErrors();
        return 1;
    }

    const bool useCuda = !forceCpu && cv::cuda::getCudaEnabledDeviceCount() > 0;
    if (!forceCpu && !useCuda)
    {
        std::cerr << "No CUDA device visible to OpenCV - inference will run on the CPU.\n"
                  << "Check cv::getBuildInformation() for 'NVIDIA CUDA: YES'.\n";
    }

    cv::dnn::Net net = createNetwork(modelPath, useCuda, fp16);

    cv::VideoCapture cap;
    if (source.size() == 1 && std::isdigit(static_cast<unsigned char>(source[0])))
    {
        cap.open(source[0] - '0');
    }
    else
    {
        cap.open(source);
    }

    if (!cap.isOpened())
    {
        std::cerr << "Cannot open source: " << source << '\n';
        return 1;
    }

    // Warm-up: the first forward() on the CUDA backend also runs cuDNN's
    // algorithm selection and can take seconds. Never benchmark that one.
    std::cout << "Warming up..." << std::endl;
    const int blobShape[4] = {1, 3, kInputSize, kInputSize};
    net.setInput(cv::Mat(4, blobShape, CV_32F, cv::Scalar(0)));
    net.forward();
    std::cout << "Ready - requested device: " << (useCuda ? "GPU" : "CPU")
              << (useCuda && fp16 ? " (FP16)" : "") << ". Press 'q' to quit." << std::endl;

    cv::Mat frame;
    cv::Mat padded;
    double  fps = 0.0;

    while (cap.read(frame) && !frame.empty())
    {
        const int64 loopStart = cv::getTickCount();

        const LetterboxInfo info = letterbox(frame, padded);
        const cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0,
                                                    cv::Size(kInputSize, kInputSize),
                                                    cv::Scalar(), /*swapRB=*/true,
                                                    /*crop=*/false);
        const int64 inferenceStart = cv::getTickCount();
        net.setInput(blob);
        const cv::Mat output = net.forward();
        const double inferenceMs =
            static_cast<double>(cv::getTickCount() - inferenceStart) / cv::getTickFrequency() * 1000.0;

        const std::vector<Detection> detections = postprocess(output, info, frame.size());
        draw(frame, detections);

        const double elapsed =
            static_cast<double>(cv::getTickCount() - loopStart) / cv::getTickFrequency();
        const double instant = 1.0 / std::max(elapsed, 1e-6);
        fps = (fps == 0.0) ? instant : 0.9 * fps + 0.1 * instant;

        cv::putText(frame,
                    cv::format("%5.1f FPS | inference %5.1f ms | %zu objects",
                               fps, inferenceMs, detections.size()),
                    cv::Point(10, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

        cv::imshow("YOLO + OpenCV DNN", frame);
        const int key = cv::waitKey(1);
        if (key == 'q' || key == 27)
        {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    try
    {
        return runDetector(argc, argv);
    }
    catch (const std::exception& e)      // cv::Exception and Ort::Exception
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
