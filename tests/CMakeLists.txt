cmake_minimum_required(VERSION 3.16)
project(yolo_coco_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core dnn highgui imgcodecs imgproc videoio)
message(STATUS "Tests building against OpenCV ${OpenCV_VERSION} (${OpenCV_DIR})")

add_executable(cpp_detections cpp_detections.cpp)
target_include_directories(cpp_detections PRIVATE ${OpenCV_INCLUDE_DIRS}
                                                  ${CMAKE_CURRENT_SOURCE_DIR}/../cpp)
target_link_libraries(cpp_detections PRIVATE ${OpenCV_LIBS})
