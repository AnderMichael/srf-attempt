cmake_minimum_required(VERSION 3.16)
project(face_detector_openvino LANGUAGES CXX)

# =========================
# Opciones de rendimiento
# =========================
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ENABLE_NATIVE_ARCH  "Usar flags de CPU nativos (Pi/x86)" ON)
option(ENABLE_FAST_MATH    "Usar -ffast-math (cuidado con IEEE estricto)" ON)
option(ENABLE_STRIP_BINARY "Strip del binario tras compilar en Release" ON)

# =========================
# Flags de compilación
# =========================
add_compile_options(-O3 -pipe -fno-plt)
if(ENABLE_FAST_MATH)
  add_compile_options(-ffast-math -fno-math-errno)
endif()

if(ENABLE_NATIVE_ARCH)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    # Pi 4/400/5 (A72/A76). A72 seguro para Pi 4/400
    add_compile_options(-mcpu=cortex-a72 -mtune=cortex-a72)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "armv7")
    add_compile_options(-mcpu=cortex-a7 -mtune=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard)
  else()
    add_compile_options(-march=native)
  endif()
endif()

# IPO/LTO
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error)
if(ipo_supported)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
else()
  message(STATUS "IPO/LTO no soportado: ${ipo_error}")
endif()

set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN YES)

# =========================
# Dependencias
# =========================
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenCV  REQUIRED COMPONENTS core imgproc highgui videoio)
find_package(OpenMP)
find_package(Threads REQUIRED)

# hnswlib (header-only)
# Puedes sobreescribir por CLI: -DHNSWLIB_INCLUDE_DIR=/ruta/a/la/carpeta/que/contiene/hnswlib
if(NOT HNSWLIB_INCLUDE_DIR)
  # Busca una carpeta que contenga "hnswlib/hnswlib.h"
  find_path(HNSWLIB_INCLUDE_DIR
    NAMES hnswlib/hnswlib.h
    HINTS
      ${CMAKE_SOURCE_DIR}
      ${CMAKE_SOURCE_DIR}/third_party
      ${CMAKE_SOURCE_DIR}/external
      ${CMAKE_SOURCE_DIR}/deps
  )
endif()
if(NOT HNSWLIB_INCLUDE_DIR)
  message(FATAL_ERROR "No se encontró hnswlib/hnswlib.h. Pasa -DHNSWLIB_INCLUDE_DIR=/ruta/al/padre_de_hnswlib")
else()
  message(STATUS "HNSWLIB include: ${HNSWLIB_INCLUDE_DIR}")
endif()

# =========================
# Submódulo SORT
# =========================
if(EXISTS ${CMAKE_SOURCE_DIR}/sort-cpp/sort-c++)
  add_subdirectory(sort-cpp/sort-c++)
else()
  message(FATAL_ERROR "No existe sort-cpp/sort-c++. Añade el submódulo o ajusta la ruta.")
endif()

# El target del submódulo debe llamarse 'sort' (ajusta si es distinto)
set(SORT_TARGET sort)
if(NOT TARGET ${SORT_TARGET})
  message(FATAL_ERROR "El target de SORT no se llama 'sort'. Ajusta SORT_TARGET en CMakeLists.")
endif()
if(ipo_supported)
  set_property(TARGET ${SORT_TARGET} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# =========================
# Ejecutable principal
# =========================
add_executable(face_app
  main.cpp
  FaceDetector.cpp
  utils.cpp
  params.cpp
  logger.cpp
  video_source.cpp
  # FaceEmbedder.hpp es header-only; no hace falta añadirlo aquí
)

# Includes
target_include_directories(face_app PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${HNSWLIB_INCLUDE_DIR}
  ${CMAKE_SOURCE_DIR}            # por si headers locales están en raíz
)

# Enlace
target_link_libraries(face_app PRIVATE
  ${SORT_TARGET}
  openvino::runtime
  ${OpenCV_LIBS}
  Threads::Threads
  ${CMAKE_DL_LIBS}               # dl si aplica (Linux)
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(face_app PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(face_app PRIVATE HAS_OPENMP=1)
endif()

# Filesystem para GCC < 9 (RPi viejos)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
    target_link_libraries(face_app PRIVATE stdc++fs)
  endif()
endif()

# IPO para el ejecutable
if(ipo_supported)
  set_property(TARGET face_app PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# =========================
# Strip del binario (Release)
# =========================
if(ENABLE_STRIP_BINARY AND CMAKE_BUILD_TYPE STREQUAL "Release")
  include(GNUInstallDirs)
  install(TARGETS face_app RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(CMAKE_STRIP)
    add_custom_command(TARGET face_app POST_BUILD
      COMMAND ${CMAKE_STRIP} $<TARGET_FILE:face_app>
      COMMENT "Stripping symbols from face_app (Release)"
      VERBATIM)
  endif()
endif()

# =========================
# Notas:
# - Si OpenVINO no se localiza, pasa: -DOpenVINO_DIR=/ruta/a/openvino/runtime/cmake
# - Si OpenCV fue compilado sin pkg-config/cmake config, exporta OpenCV_DIR.
# - HNSWLIB es header-only: basta con apuntar HNSWLIB_INCLUDE_DIR al padre de 'hnswlib/'.
# =========================
