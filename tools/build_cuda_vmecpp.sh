#!/usr/bin/env bash
# Build and install a unified CUDA-enabled VMEC++ wheel into the target Python
# environment by combining the published open CUDA PR branches (#561, #1119,
# #1120 cuda-graphs-and-kernels, and #1121 cuda-nestor) inside an ephemeral
# temporary directory — without modifying any upstream repository or PR branch.
#
# Supports both online git clone and air-gapped offline builds (setting
# W7X_TWIN_VMECPP_LOCAL_DIR, W7X_TWIN_NESTOR_PATCH_DIR, and W7X_TWIN_OFFLINE_DEPS).
#
# Usage:
#   W7X_TWIN_CUDA_ARCH="86;89;90" ./tools/build_cuda_vmecpp.sh

set -euo pipefail

PYTHON_BIN="${W7X_TWIN_PYTHON:-$(command -v python3 || command -v python)}"
CUDA_ARCH="${W7X_TWIN_CUDA_ARCH:-70;80;86;89;90}"
FORK_URL="${W7X_TWIN_VMECPP_FORK:-https://github.com/CharlesCNorton/vmecpp.git}"
LOCAL_SRC="${W7X_TWIN_VMECPP_LOCAL_DIR:-}"
NESTOR_PATCH_DIR="${W7X_TWIN_NESTOR_PATCH_DIR:-}"
OFFLINE_DEPS="${W7X_TWIN_OFFLINE_DEPS:-}"
WHEEL_OUT_DIR="${W7X_TWIN_WHEEL_OUT:-}"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/vmecpp-cuda-unified.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

echo "[build_cuda_vmecpp] assembling unified #1120 + #1121 CUDA tree in ${WORK_DIR}"
if [[ -n "${LOCAL_SRC}" ]]; then
    mkdir -p "${WORK_DIR}/src"
    tar -C "${LOCAL_SRC}" --exclude='./build' --exclude='./dist' --exclude='./offline_deps' \
        --exclude='./.pytest_cache' -cf - . | tar -C "${WORK_DIR}/src" -xf -
    cd "${WORK_DIR}/src"
    if [[ -n "${NESTOR_PATCH_DIR}" ]]; then
        cp -f "${NESTOR_PATCH_DIR}/nestor_cuda.h" src/vmecpp/cpp/vmecpp/free_boundary/nestor/
        cp -f "${NESTOR_PATCH_DIR}/nestor_cuda.cu" src/vmecpp/cpp/vmecpp/free_boundary/nestor/
        cp -f "${NESTOR_PATCH_DIR}/nestor.h" src/vmecpp/cpp/vmecpp/free_boundary/nestor/
        cp -f "${NESTOR_PATCH_DIR}/nestor.cc" src/vmecpp/cpp/vmecpp/free_boundary/nestor/
        cp -f "${NESTOR_PATCH_DIR}/CMakeLists.txt" src/vmecpp/cpp/vmecpp/free_boundary/nestor/
        cp -f "${NESTOR_PATCH_DIR}/test_cuda_nestor.py" tests/
    fi
else
    git clone --depth 80 --branch cuda-graphs-and-kernels "${FORK_URL}" "${WORK_DIR}/src"
    cd "${WORK_DIR}/src"
    git fetch --depth 80 origin cuda-nestor:cuda-nestor-local
    git checkout cuda-nestor-local -- \
        src/vmecpp/cpp/vmecpp/free_boundary/nestor/nestor_cuda.h \
        src/vmecpp/cpp/vmecpp/free_boundary/nestor/nestor_cuda.cu \
        src/vmecpp/cpp/vmecpp/free_boundary/nestor/nestor.h \
        src/vmecpp/cpp/vmecpp/free_boundary/nestor/nestor.cc \
        src/vmecpp/cpp/vmecpp/free_boundary/nestor/CMakeLists.txt \
        tests/test_cuda_nestor.py
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    rm -rf .git
    export SETUPTOOLS_SCM_PRETEND_VERSION="${SETUPTOOLS_SCM_PRETEND_VERSION:-0.9.3+cuda}"
fi

"${PYTHON_BIN}" - <<'PY'
from pathlib import Path

vmec_h = Path("src/vmecpp/cpp/vmecpp/vmec/vmec/vmec.h")
text_h = vmec_h.read_text(encoding="utf-8")
if "nestor_cuda_" not in text_h:
    text_h = text_h.replace(
        '#include "vmecpp/free_boundary/nestor/nestor.h"',
        '#include "vmecpp/free_boundary/nestor/nestor.h"\n'
        '#ifdef VMECPP_USE_CUDA\n'
        '#include "vmecpp/free_boundary/nestor/nestor_cuda.h"\n'
        '#endif  // VMECPP_USE_CUDA',
        1,
    )
    text_h = text_h.replace(
        "Eigen::VectorXd vacuum_reduce_slots_;",
        "Eigen::VectorXd vacuum_reduce_slots_;\n\n"
        "#ifdef VMECPP_USE_CUDA\n"
        "  std::unique_ptr<NestorCudaState> nestor_cuda_;\n"
        "  std::vector<std::unique_ptr<NestorCudaState>> nestor_cuda_extra_;\n"
        "#endif  // VMECPP_USE_CUDA",
        1,
    )
    vmec_h.write_text(text_h, encoding="utf-8")

vmec_cc = Path("src/vmecpp/cpp/vmecpp/vmec/vmec/vmec.cc")
text_cc = vmec_cc.read_text(encoding="utf-8")
if "nestor_cuda_" not in text_cc:
    text_cc = text_cc.replace(
        "  fb_vac_.resize(vac_num_threads_);\n  tp_vac_.resize(vac_num_threads_);",
        "  fb_vac_.resize(vac_num_threads_);\n  tp_vac_.resize(vac_num_threads_);\n\n"
        "#ifdef VMECPP_USE_CUDA\n"
        "  if (indata_.free_boundary_method == FreeBoundaryMethod::NESTOR &&\n"
        "      mgrid_.IsLoaded() && !vacuum_s_.lasym && NestorCudaAvailable()) {\n"
        "    if (nestor_cuda_ == nullptr) {\n"
        "      nestor_cuda_ = std::make_unique<NestorCudaState>();\n"
        "    }\n"
        "  } else {\n"
        "    nestor_cuda_.reset();\n"
        "  }\n"
        "#endif  // VMECPP_USE_CUDA",
        1,
    )
    text_cc = text_cc.replace(
        "std::span<double>(vacuum_reduce_slots_.data(),\n                            vacuum_reduce_slots_.size()));",
        "std::span<double>(vacuum_reduce_slots_.data(),\n                            vacuum_reduce_slots_.size())\n"
        "#ifdef VMECPP_USE_CUDA\n"
        "              ,\n"
        "          mgrid_.IsLoaded() ? &mgrid_ : nullptr, nestor_cuda_.get()\n"
        "#endif  // VMECPP_USE_CUDA\n      );",
        1,
    )
    text_cc = text_cc.replace(
        "fb_extra_cfg_.resize(extra_count);",
        "fb_extra_cfg_.resize(extra_count);\n"
        "    nestor_cuda_extra_.resize(extra_count);",
        1,
    )
    text_cc = text_cc.replace(
        "std::span<double>(fb_reduce_slots_per_cfg_[c].data(),\n                            fb_reduce_slots_per_cfg_[c].size()));",
        "std::span<double>(fb_reduce_slots_per_cfg_[c].data(),\n                            fb_reduce_slots_per_cfg_[c].size()),\n"
        "          mgrid_.IsLoaded() ? &mgrid_ : nullptr,\n"
        "          (!vacuum_s_.lasym && mgrid_.IsLoaded() && NestorCudaAvailable())\n"
        "              ? (nestor_cuda_extra_[c] = std::make_unique<NestorCudaState>(), nestor_cuda_extra_[c].get())\n"
        "              : nullptr);",
        1,
    )
    vmec_cc.write_text(text_cc, encoding="utf-8")

import os
offline_deps = os.environ.get("OFFLINE_DEPS") or os.environ.get("W7X_TWIN_OFFLINE_DEPS") or ""
if offline_deps:
    cm = Path("CMakeLists.txt")
    ct = cm.read_text(encoding="utf-8")
    ct = ct.replace(
        "https://github.com/HDFGroup/hdf5/archive/refs/tags/hdf5-1_14_3.tar.gz",
        f"file://{offline_deps}/hdf5-1_14_3.tar.gz",
    )
    ct = ct.replace(
        "https://github.com/Unidata/netcdf-c/archive/refs/tags/v4.9.3.tar.gz",
        f"file://{offline_deps}/v4.9.3.tar.gz",
    )
    cm.write_text(ct, encoding="utf-8")
PY

EXTRA_CMAKE="-DVMECPP_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
if [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
    EXTRA_CMAKE="${EXTRA_CMAKE} -DCMAKE_CUDA_COMPILER=${CUDA_PATH}/bin/nvcc"
fi
if [[ -n "${OFFLINE_DEPS}" ]]; then
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_FULLY_DISCONNECTED=ON"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_ABSCAB-CPP=${OFFLINE_DEPS}/abscab-cpp-src"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=${OFFLINE_DEPS}/abseil-cpp-src"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_EIGEN=${OFFLINE_DEPS}/eigen-src"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_INDATA2JSON=${OFFLINE_DEPS}/indata2json-src"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=${OFFLINE_DEPS}/nlohmann_json-src"
    EXTRA_CMAKE="${EXTRA_CMAKE} -DFETCHCONTENT_SOURCE_DIR_PYBIND11=${OFFLINE_DEPS}/pybind11-src"
fi

echo "[build_cuda_vmecpp] building wheel (${EXTRA_CMAKE})"
if [[ -n "${WHEEL_OUT_DIR}" ]]; then
    mkdir -p "${WHEEL_OUT_DIR}"
    CMAKE_ARGS="${EXTRA_CMAKE}" "${PYTHON_BIN}" -m pip wheel --no-build-isolation --no-deps -w "${WHEEL_OUT_DIR}" .
    "${PYTHON_BIN}" -m pip install --no-deps --force-reinstall "${WHEEL_OUT_DIR}"/vmecpp-*.whl
else
    CMAKE_ARGS="${EXTRA_CMAKE}" "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps --upgrade .
fi

"${PYTHON_BIN}" -c "import vmecpp; print('[build_cuda_vmecpp] has_cuda=', vmecpp.has_cuda(), 'has_run_batch=', hasattr(vmecpp, 'run_batch'))"
