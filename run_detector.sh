#!/usr/bin/env bash
source /opt/intel/openvino/setupvars.sh
rm -rf build CMakeCache.txt CMakeFiles
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DOpenVINO_DIR=$OpenVINO_DIR -DHNSWLIB_INCLUDE_DIR=/hnswlib
cmake --build build -j$(nproc)
./build/face_app