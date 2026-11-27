cmake_minimum_required(VERSION 3.16)
project(VideoPipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc videoio highgui imgcodecs)

# ONNX Runtime
# Assuming ORT is installed at ONNXRUNTIME_DIR or system path
set(ORT_DIR $ENV{ONNXRUNTIME_DIR} "")

if(ORT_DIR)
    message(STATUS "Using ONNX Runtime from: ${ORT_DIR}")
    set(ORT_INCLUDE_DIRS ${ORT_DIR}/include)
    set(ORT_LIB_DIR ${ORT_DIR}/lib)
else()
    # Try to find via pkg-config or standard paths
    find_path(ORT_INCLUDE_DIRS onnxruntime_cxx_api.h
        PATHS /usr/local/include /opt/onnxruntime/include $ENV{ONNXRUNTIME_DIR}/include
        NO_DEFAULT_PATH)
    find_library(ORT_LIB onnxruntime
        PATHS /usr/local/lib /opt/onnxruntime/lib $ENV{ONNXRUNTIME_DIR}/lib
        NO_DEFAULT_PATH)
endif()

if(NOT ORT_INCLUDE_DIRS OR NOT ORT_LIB_DIR)
    message(WARNING "ONNX Runtime not found. Set ONNXRUNTIME_DIR environment variable.")
    message(WARNING "Example: export ONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64-1.16.0")
endif()

# CUDA (optional, for CUDA EP)
find_package(CUDA QUIET)

include_directories(${ORT_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})

add_executable(video_pipeline
    src/main.cpp
    src/pipeline.cpp
    src/preprocess.cpp
    src/nms.cpp
    src/draw.cpp
)

target_link_libraries(video_pipeline
    ${OpenCV_LIBS}
    ${ORT_LIB_DIR}/onnxruntime${CMAKE_SHARED_LIBRARY_SUFFIX}
)

if(CUDA_FOUND)
    target_link_libraries(video_pipeline ${CUDA_LIBRARIES})
    target_compile_definitions(video_pipeline PRIVATE HAVE_CUDA)
endif()

target_compile_options(video_pipeline PRIVATE
    -Wall -Wextra -O3 -march=native
)

# Copy model files to build dir for testing
add_custom_command(TARGET video_pipeline POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/../../exports/yolo11n_fp32.onnx
        $<TARGET_FILE_DIR:video_pipeline>/yolo11n_fp32.onnx
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/../../exports/yolo11n_int8.onnx
        $<TARGET_FILE_DIR:video_pipeline>/yolo11n_int8.onnx
)