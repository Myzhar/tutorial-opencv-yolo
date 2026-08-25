// Print the detections the tutorial's C++ pipeline produces, in exactly the
// same format as tests/python_detections.py, so the two can be diffed.
//
// The tutorial's detector is a self-contained .cpp with its own main(), so it
// is included here with that main() renamed out of the way. That keeps this
// harness testing the published code itself rather than a copy of it.
//
//     ./cpp_detections models/yolo11n.onnx data/bus.jpg ...

#define main tutorial_main_unused
#include "yolo_coco_detect.cpp"
#undef main

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdio>

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <model.onnx> <image> [image ...]\n", argv[0]);
        return 1;
    }

    cv::dnn::Net net = createNetwork(argv[1], /*useCuda=*/false, /*fp16=*/false);

    for (int i = 2; i < argc; ++i)
    {
        const cv::Mat frame = cv::imread(argv[i]);
        if (frame.empty())
        {
            std::fprintf(stderr, "cannot read %s\n", argv[i]);
            return 1;
        }

        const std::string name = cv::String(argv[i]).substr(
            cv::String(argv[i]).find_last_of("/\\") + 1);

        cv::Mat padded;
        const LetterboxInfo info = letterbox(frame, padded);
        std::printf("--- %s  %dx%d -> letterbox r=%.4f pad_left=%d pad_top=%d\n",
                    name.c_str(), frame.cols, frame.rows,
                    info.ratio, info.padLeft, info.padTop);

        const cv::Mat blob = cv::dnn::blobFromImage(padded, 1.0 / 255.0,
                                                    cv::Size(kInputSize, kInputSize),
                                                    cv::Scalar(), /*swapRB=*/true,
                                                    /*crop=*/false);
        net.setInput(blob);
        const cv::Mat output = net.forward();
        std::printf("    raw output shape %d x %d x %d\n",
                    output.size[0], output.size[1], output.size[2]);

        std::vector<Detection> detections = postprocess(output, info, frame.size());
        std::sort(detections.begin(), detections.end(),
                  [](const Detection& a, const Detection& b)
                  { return a.confidence > b.confidence; });

        for (const Detection& det : detections)
        {
            std::printf("    %-12s %.3f  x=%-5d y=%-5d w=%-5d h=%d\n",
                        kCocoClasses[det.classId].c_str(), det.confidence,
                        det.box.x, det.box.y, det.box.width, det.box.height);
        }
    }
    return 0;
}
