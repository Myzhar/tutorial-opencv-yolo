cmake_minimum_required(VERSION 3.16)
project(yolo_coco_detect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)          # OpenCV 5 requires C++17
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core dnn highgui imgproc videoio)
message(STATUS "Building against OpenCV ${OpenCV_VERSION} (${OpenCV_DIR})")

add_executable(yolo_coco_detect yolo_coco_detect.cpp)
target_include_directories(yolo_coco_detect PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_coco_detect PRIVATE ${OpenCV_LIBS})
