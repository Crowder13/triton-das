#!/bin/bash
set -euo pipefail

ACTION="${1:-}"
PYPI_URL="${PYPI_URL:?PYPI_URL is not set}"
RESOURCE_SERVER_URL="${RESOURCE_SERVER_URL:?RESOURCE_SERVER_URL is not set}"
TORCH_VERSION="2.11.0"

export TORCH_VERSION

source_dtk() {
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh
}

configure_pip() {
  local dtk_ver
  dtk_ver="$(cat /opt/dtk/.info/rocm_version | tr -d '.')"
  export PIP_INDEX_URL="${PYPI_URL}/nightly/dtk${dtk_ver}/+simple/"
  export PIP_TRUSTED_HOST="${PYPI_URL#*://}"
}

install_aicc() {
  wget "${RESOURCE_SERVER_URL}/ai_cc/Nightly/hcu_llvm_installer.sh"
  bash hcu_llvm_installer.sh
}

do_build() {
  source_dtk
  configure_pip
  install_aicc
  pip install --no-cache-dir torch==${TORCH_VERSION} patchelf==0.17.2.4 wheel
  bash scripts/hcu/build_hcu_wheel.sh
}

do_test() {
  source_dtk
  configure_pip
  install_aicc
  pip install --no-cache-dir --force-reinstall --no-deps dist/*manylinux*.whl
  pip install --no-cache-dir -r python/test-requirements.txt \
    -i https://mirrors.cloud.tencent.com/pypi/simple/ \
    --trusted-host mirrors.cloud.tencent.com
  pip install --no-cache-dir torch==${TORCH_VERSION} \
    numpy==2.1.0 patchelf==0.17.2.4 \
    "amdsmi==1.0.0+630c16a6.dirty"
  export PYTHON=python3
  export PYTHONIOENCODING=utf-8
  export PYTHONUNBUFFERED=1
  export PYTEST_ADDOPTS="-o junit_family=xunit1"
  mkdir -p reports
  status=0
  bash third_party/hcu/test/regression.sh \
    --junitxml=reports/junit-regression.xml || status=1
  python3 -m pytest -s third_party/hcu/test/test_hcutuner.py \
    --junitxml=reports/junit-hcutuner.xml || status=1
  python3 -m pytest -s third_party/hcu/test/test_fast_jit.py \
    --junitxml=reports/junit-fast-jit.xml || status=1
  exit $status
}

case "${ACTION}" in
  build) do_build ;;
  test) do_test ;;
  *) echo "Usage: $0 {build|test}" >&2; exit 2 ;;
esac
