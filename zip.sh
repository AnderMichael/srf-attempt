#!/bin/bash
SRC_DIR="camera-ai-recognizer-embed"
OUT_FILE="camera-ai-recognizer-embed.zip"

EXCLUDES=(
    "$SRC_DIR/hnswlib/build/*"
    "$SRC_DIR/hnswlib/.git/*"
    "$SRC_DIR/sort-cpp/sort-c++/build/*"
    "$SRC_DIR/sort-cpp/.git/*"
    "$SRC_DIR/build/*"
    "$SRC_DIR/.git/*"
    "$SRC_DIR/openvino_cache/*"
    "$SRC_DIR/*.log"
    "$SRC_DIR/*.tmp"
    "$SRC_DIR/*.zip"
    "$SRC_DIR/*.mp4"
)

EXCLUDE_ARGS=()
for pattern in "${EXCLUDES[@]}"; do
    EXCLUDE_ARGS+=("-x" "$pattern")
done

cd ..

zip -r "$OUT_FILE" "$SRC_DIR" "${EXCLUDE_ARGS[@]}"
