#!/usr/bin/env bash
# setup_openvino_opencv.sh
# Instala OpenCV + OpenVINO para C++, y compila el proyecto (CMake).
# Probado para Ubuntu/Debian recientes.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"

echo "==> Detectando gestor de paquetes..."
if ! command -v apt-get >/dev/null 2>&1; then
  echo "Este script está pensado para Ubuntu/Debian (requiere apt-get)." >&2
  exit 1
fi

echo "==> Actualizando índices APT..."
sudo apt-get update -y

echo "==> Instalando herramientas de compilación..."
sudo apt-get install -y --no-install-recommends \
  build-essential cmake ninja-build pkg-config git wget curl gnupg lsb-release

echo "==> Instalando OpenCV (dev) desde repositorios de Ubuntu..."
sudo apt-get install -y --no-install-recommends libopencv-dev

# Función para saber si un paquete existe en los repos actuales
apt_has_pkg() {
  local pkg="$1"
  if apt-cache show "$pkg" >/dev/null 2>&1; then
    return 0
  else
    return 1
  fi
}

OPENVINO_OK=0

echo "==> Buscando paquete libopenvino-dev en repos actuales..."
if apt_has_pkg "libopenvino-dev"; then
  echo "   -> Encontrado libopenvino-dev. Instalando runtime + headers..."
  sudo apt-get install -y --no-install-recommends libopenvino-dev
  OPENVINO_OK=1
else
  echo "   -> No existe libopenvino-dev en tus repos. Añadiendo repo oficial de Intel OpenVINO..."
  # Añade el repo oficial de OpenVINO (rama 2024). Si falla, revisa red/firewall.
  sudo apt-get install -y --no-install-recommends ca-certificates
  sudo mkdir -p /usr/share/keyrings

  # Clave y lista del repo (2024)
  if command -v gpg >/dev/null 2>&1; then
    wget -qO- https://apt.repos.intel.com/openvino/2024/GPG-PUB-KEY-INTEL-OPENVINO-2024 \
      | sudo gpg --dearmor -o /usr/share/keyrings/openvino-2024.gpg
  else
    echo "gpg no disponible; instalándolo..."
    sudo apt-get install -y gpg
    wget -qO- https://apt.repos.intel.com/openvino/2024/GPG-PUB-KEY-INTEL-OPENVINO-2024 \
      | sudo gpg --dearmor -o /usr/share/keyrings/openvino-2024.gpg
  fi

  echo "deb [arch=amd64 signed-by=/usr/share/keyrings/openvino-2024.gpg] https://apt.repos.intel.com/openvino/2024 all main" \
    | sudo tee /etc/apt/sources.list.d/intel-openvino-2024.list >/dev/null

  echo "==> Actualizando índices APT (con repo de Intel)..."
  sudo apt-get update -y || true

  # Paquetes típicos del repo Intel (los nombres pueden variar levemente por release)
  # Intentamos primero metapaquetes habituales; si no están, probamos alternativas.
  if apt_has_pkg "openvino-dev"; then
    sudo apt-get install -y openvino-dev
    OPENVINO_OK=1
  elif apt_has_pkg "openvino"; then
    sudo apt-get install -y openvino
    # Algunos sistemas separan -dev:
    if apt_has_pkg "openvino-dev"; then
      sudo apt-get install -y openvino-dev
    fi
    OPENVINO_OK=1
  elif apt_has_pkg "libopenvino-dev"; then
    sudo apt-get install -y libopenvino-dev
    OPENVINO_OK=1
  else
    echo "No se pudo localizar un paquete OpenVINO (openvino-dev / openvino / libopenvino-dev) en el repo Intel." >&2
    echo "Revisa conectividad o versión de tu distribución." >&2
    OPENVINO_OK=0
  fi
fi

if [[ "$OPENVINO_OK" -ne 1 ]]; then
  echo
  echo "⚠️  OpenVINO no se pudo instalar automáticamente."
  echo "   - Verifica tu versión de Ubuntu (recomendado 22.04/24.04)."
  echo "   - Alternativa: instalar manualmente desde binarios (.tgz) de https://docs.openvino.ai/"
  echo
  exit 1
fi

# Intenta agregar setupvars.sh si existe (suele estar en /opt/intel/openvino)
SETUPVARS="/opt/intel/openvino/setupvars.sh"
if [[ -f "$SETUPVARS" ]]; then
  echo "==> Detectado $SETUPVARS. Creando wrapper para cargar variables de entorno (solo sesión actual)..."
  # shellcheck disable=SC1090
  source "$SETUPVARS" || true
else
  echo "==> No se encontró setupvars.sh (normal si instalaste libopenvino-dev desde Ubuntu)."
fi

echo "==> Resumen de versiones:"
pkg-config --modversion opencv4 || echo "opencv4 (pkg-config) no reporta versión"
echo "OpenVINO headers (si instalados vía libopenvino-dev) en: $(dpkg -L libopenvino-dev 2>/dev/null | head -n 1 || echo 'revisar paquete')"

echo "==> Compilando el proyecto con CMake (Release)..."
rm -rf "${BUILD_DIR}"
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo
echo "✅ Listo. Dependencias instaladas y proyecto compilado."
echo "   Binario esperado: ${BUILD_DIR}/face_app"
echo "   Para ejecutar manualmente:"
echo "     ${BUILD_DIR}/face_app"
