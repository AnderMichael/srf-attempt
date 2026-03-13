#!/usr/bin/env bash
set -euo pipefail

# =========================
# OpenVINO ARM64 auto-install (Debian 12 / Raspberry)
# Ejecutar SIN sudo. Pedirá sudo solo donde hace falta.
# =========================

# ---- Config ----
DL_DIR="${HOME}/Downloads"            # donde tienes los .tgz / carpetas
OV_SYMLINK="/opt/intel/openvino"      # symlink estable
# Paquetes .tgz y carpetas típicas traen nombres como:
#   l_openvino_toolkit_ubuntu20_2024.6.0.xxxxx_arm64.tgz
#   l_openvino_toolkit_ubuntu20_2024.6.0.xxxxx_arm64/

echo "[INFO] Trabajando en: ${DL_DIR}"
mkdir -p "${DL_DIR}"
cd "${DL_DIR}"

curl -L -fS -o openvino_2025.3.0.tgz \
  "https://storage.openvinotoolkit.org/repositories/openvino/packages/2025.3/linux/openvino_toolkit_ubuntu22_2025.3.0.19807.44526285f24_arm64.tgz"

tar -xf openvino_2025.3.0.tgz
# (No mover aquí; la sección genérica hará el mv a /opt)


# ---- 1) Detectar fuente de instalación ----
# Preferir un directorio ya extraído. Si no hay, usar el .tgz más reciente.
# (Soporta nombres antiguos 'l_openvino_toolkit_*' y nuevos 'openvino_toolkit_*')
SRC_DIR="$(ls -dt l_openvino_toolkit_*_arm64 openvino_toolkit_*_arm64 2>/dev/null | head -n1 || true)"
if [[ -z "${SRC_DIR}" ]]; then
  TGZ="$(ls -t *openvino*arm64*.tgz 2>/dev/null | head -n1 || true)"
  if [[ -z "${TGZ}" ]]; then
    echo "[ERROR] No encontré ni carpeta extraída 'l_openvino_toolkit_*_arm64'/'openvino_toolkit_*_arm64' ni .tgz ARM64 en ${DL_DIR}."
    echo "        Copia aquí el .tgz ARM64 de OpenVINO o descomprime uno y vuelve a ejecutar."
    exit 1
  fi
  echo "[INFO] No hay carpeta extraída. Extrayendo: ${TGZ}"
  tar -xf "${TGZ}"
  SRC_DIR="$(ls -dt l_openvino_toolkit_*_arm64 openvino_toolkit_*_arm64 2>/dev/null | head -n1)"
fi

if [[ -z "${SRC_DIR}" || ! -d "${SRC_DIR}" ]]; then
  echo "[ERROR] No pude determinar un directorio fuente válido."
  exit 1
fi

echo "[INFO] Directorio fuente detectado: ${SRC_DIR}"

# ---- 2) Deducir versión (e.g., 2024.2.0 / 2025.3.0) desde el nombre ----
# Intenta extraer la x.y.z del nombre de carpeta
VER="$(echo "${SRC_DIR}" | sed -E 's/.*_([0-9]+\.[0-9]+(\.[0-9]+)?).*/\1/')"
if [[ -z "${VER}" ]]; then
  echo "[WARN] No pude deducir versión desde el nombre. Usaré 'custom'."
  VER="custom"
fi
OV_VERSION_DIR="/opt/intel/openvino_${VER}"

echo "[INFO] Instalando en: ${OV_VERSION_DIR} (requiere sudo)"
sudo mkdir -p /opt/intel

# Si ya existía, reemplaza
if [[ -d "${OV_VERSION_DIR}" ]]; then
  echo "[WARN] ${OV_VERSION_DIR} ya existe. Lo reemplazaré."
  sudo rm -rf "${OV_VERSION_DIR}"
fi

# ---- 3) Mover instalación ----
sudo mv "${SRC_DIR}" "${OV_VERSION_DIR}"

# ---- 4) Instalar dependencias del sistema (si el script existe) ----
DEP_SCRIPT="${OV_VERSION_DIR}/install_dependencies/install_openvino_dependencies.sh"
if [[ -x "${DEP_SCRIPT}" ]]; then
  echo "[INFO] Instalando dependencias del sistema… (sudo)"
  sudo -E bash "${DEP_SCRIPT}"
else
  echo "[WARN] No se encontró ${DEP_SCRIPT}."
  echo "      Si falta algo al correr, instala manualmente:"
  echo "      sudo apt update && sudo apt install -y cmake g++ libtbb-dev libopencv-dev"
fi

# ---- 5) Crear/actualizar symlink estable ----
echo "[INFO] Creando/actualizando symlink: ${OV_SYMLINK} -> ${OV_VERSION_DIR}"
sudo ln -sfn "${OV_VERSION_DIR}" "${OV_SYMLINK}"

# # ---- 6) Export de variables de entorno ----
# BASHRC="${HOME}/.bashrc"
# LINE1='export OpenVINO_DIR=/opt/intel/openvino/runtime/cmake'
# LINE2='export LD_LIBRARY_PATH=/opt/intel/openvino/runtime/lib:$LD_LIBRARY_PATH'

# add_line_if_missing() {
#   local line="$1"
#   local file="$2"
#   grep -Fqx "${line}" "${file}" 2>/dev/null || echo "${line}" >> "${file}"
# }

# echo "[INFO] Añadiendo variables a ${BASHRC} (si no están)…"
# add_line_if_missing "${LINE1}" "${BASHRC}"
# add_line_if_missing "${LINE2}" "${BASHRC}"

# # Exportarlas para esta sesión actual también:
# export OpenVINO_DIR=/opt/intel/openvino/runtime/cmake
# export LD_LIBRARY_PATH=/opt/intel/openvino/runtime/lib:${LD_LIBRARY_PATH:-}

echo
echo "=============================================="
echo "[OK] OpenVINO instalado en: ${OV_VERSION_DIR}"
echo "[OK] Symlink actualizado:   ${OV_SYMLINK}"
echo "----------------------------------------------"
# echo "Variables exportadas para esta sesión."
# echo "También quedaron en tu ~/.bashrc:"
# echo "  ${LINE1}"
# echo "  ${LINE2}"
# echo "=============================================="
# echo
echo "Compila tu proyecto ahora con:"
echo "  cd /ruta/a/tu/proyecto"
echo "  cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DOpenVINO_DIR=\$OpenVINO_DIR"
echo "  cmake --build build -j\$(nproc)"
echo
echo "Si quieres verificar la lib, prueba:"
echo "  file /opt/intel/openvino/runtime/lib/libopenvino.so"
echo
