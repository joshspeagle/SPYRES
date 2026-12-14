#!/usr/bin/env bash
# Shared environment initialization for MESA + MESA SDK (defaults: 26.4.1 / 26.6.1).
MESA_RELEASE="${MESA_RELEASE:-26.4.1}"
MESA_SDK_VERSION="${MESA_SDK_VERSION:-26.6.1}"
MESA_SDK_SHORT="${MESA_SDK_VERSION#x86_64-linux-}"
if [ "$MESA_RELEASE" = "26.4.1" ]; then
    _DEFAULT_MESA_DIR="$HOME/mesa-26.04.1"
else
    _DEFAULT_MESA_DIR="$HOME/mesa-${MESA_RELEASE}"
fi
export MESA_RELEASE
export MESA_SDK_VERSION
export PATH="${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/bin:${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/usr/bin:$PATH"
export LIBRARY_PATH="${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/usr/include:${MESA_SYSDEPS_DIR:-$HOME/mesasdk-sysdeps}/usr/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
export MESASDK_ROOT="${MESASDK_ROOT:-$HOME/mesasdk-${MESA_SDK_SHORT}}"
set +u
# shellcheck disable=SC1091
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
set -u
export MESA_DIR="${MESA_DIR:-$_DEFAULT_MESA_DIR}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
unset DISPLAY || true
