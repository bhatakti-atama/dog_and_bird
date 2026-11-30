#!/usr/bin/env bash
# Install pinned C++ SDKs (MuJoCo 3.11.0 + ONNX Runtime 1.22.0) into $DOGBIRD_DATA/deps/.
# Idempotent; keeps binaries outside git and matches training/.venv's MuJoCo 3.11.0 ABI.
set -euo pipefail

DOGBIRD_DATA="${DOGBIRD_DATA:-$HOME/dogbird_data}"
DEPS_DIR="${DOGBIRD_DATA}/deps"
mkdir -p "${DEPS_DIR}"

MUJOCO_VER="3.11.0"
MUJOCO_DIR="${DEPS_DIR}/mujoco-${MUJOCO_VER}"
if [[ ! -f "${MUJOCO_DIR}/lib/libmujoco.so" ]]; then
  echo "[deps] Downloading MuJoCo ${MUJOCO_VER}..."
  tmp_mj="$(mktemp -d)"
  trap 'rm -rf "${tmp_mj}"' EXIT
  curl -fSL "https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VER}/mujoco-${MUJOCO_VER}-linux-x86_64.tar.gz" \
    -o "${tmp_mj}/mujoco.tar.gz"
  tar -xzf "${tmp_mj}/mujoco.tar.gz" -C "${DEPS_DIR}"
  rm -rf "${tmp_mj}"
  trap - EXIT
  echo "[deps] Installed MuJoCo ${MUJOCO_VER} -> ${MUJOCO_DIR}"
else
  echo "[deps] MuJoCo ${MUJOCO_VER} already installed at ${MUJOCO_DIR}"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDORED_ORT="${REPO_ROOT}/training/third_party/unitree_rl_mjlab/deploy/thirdparty/onnxruntime-linux-x64-1.22.0"

if [[ -f "${VENDORED_ORT}/include/onnxruntime_cxx_api.h" ]]; then
  ORT_DIR="${VENDORED_ORT}"
  echo "[deps] Using vendored ONNX Runtime 1.22.0 at ${ORT_DIR}"
else
  ORT_VER="1.22.0"
  ORT_DIR="${DEPS_DIR}/onnxruntime-linux-x64-${ORT_VER}"
  if [[ ! -f "${ORT_DIR}/lib/libonnxruntime.so" ]]; then
    echo "[deps] Downloading ONNX Runtime ${ORT_VER}..."
    tmp_ort="$(mktemp -d)"
    trap 'rm -rf "${tmp_ort}"' EXIT
    curl -fSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" \
      -o "${tmp_ort}/ort.tgz"
    tar -xzf "${tmp_ort}/ort.tgz" -C "${DEPS_DIR}"
    rm -rf "${tmp_ort}"
    trap - EXIT
    echo "[deps] Installed ONNX Runtime ${ORT_VER} -> ${ORT_DIR}"
  fi
fi

ln -sfn "${MUJOCO_DIR}" "${DEPS_DIR}/mujoco"
ln -sfn "${ORT_DIR}" "${DEPS_DIR}/onnxruntime"
echo "[deps] Ready: ${DEPS_DIR}/mujoco and ${DEPS_DIR}/onnxruntime"
