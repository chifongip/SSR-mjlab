#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT_DIR/cpp_bridge"
BUILD_DIR="$ROOT_DIR/build"
ROS_DISTRO_TARGET="${ROS_DISTRO:-humble}"
ROS_SETUP="/opt/ros/${ROS_DISTRO_TARGET}/setup.bash"

# 1. Source ROS 2 only if not already in AMENT_PREFIX_PATH (never touch ROS_DOMAIN_ID / DDS env)
if [[ ":${AMENT_PREFIX_PATH:-}:" != *":/opt/ros/${ROS_DISTRO_TARGET}:"* ]]; then
  if [[ -f "$ROS_SETUP" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$ROS_SETUP"
    set -u
  else
    echo "[build.sh] ERROR: ROS 2 setup not found at $ROS_SETUP" >&2
    exit 1
  fi
fi

# 2. Pick the caller's active Python (e.g. conda env ssr_stress)
PY_EXE="${PYTHON_EXECUTABLE:-$(command -v python3 || command -v python || true)}"
if [[ -z "$PY_EXE" || ! -x "$PY_EXE" ]]; then
  echo "[build.sh] ERROR: python3 not found in PATH." >&2
  exit 1
fi

echo "[build.sh] Active Python: $PY_EXE ($("$PY_EXE" --version 2>&1))"

# 3. Prefer container's own aimdk_msgs in AMENT_PREFIX_PATH/CMAKE_PREFIX_PATH;
#    only fall back to bundled third_party/aimdk_msgs_<arch> if missing.
EXTRA_PREFIXES=""
AIMDK_PREFIX=""
IFS=':' read -ra _P_LIST <<< "${AMENT_PREFIX_PATH:-}:${CMAKE_PREFIX_PATH:-}"
for p in "${_P_LIST[@]}"; do
  if [[ -n "$p" && -f "$p/share/aimdk_msgs/cmake/aimdk_msgsConfig.cmake" ]]; then
    AIMDK_PREFIX="$p"
    echo "[build.sh] Using container aimdk_msgs: $AIMDK_PREFIX"
    break
  fi
done

if [[ -n "$AIMDK_PREFIX" ]]; then
  EXTRA_PREFIXES="${EXTRA_PREFIXES:+$EXTRA_PREFIXES;}$AIMDK_PREFIX"
else
  ARCH="$(uname -m)"
  FALLBACK_AIMDK="$ROOT_DIR/third_party/aimdk_msgs_${ARCH}"
  if [[ -f "$FALLBACK_AIMDK/share/aimdk_msgs/cmake/aimdk_msgsConfig.cmake" ]]; then
    echo "[build.sh] Container aimdk_msgs not found; using bundled fallback: $FALLBACK_AIMDK"
    EXTRA_PREFIXES="${EXTRA_PREFIXES:+$EXTRA_PREFIXES;}$FALLBACK_AIMDK"
    export LD_LIBRARY_PATH="$FALLBACK_AIMDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  else
    echo "[build.sh] ERROR: aimdk_msgs CMake config not found in AMENT_PREFIX_PATH/CMAKE_PREFIX_PATH" >&2
    echo "           and no fallback under $FALLBACK_AIMDK." >&2
    echo "           Please source your aimdk_msgs ROS 2 workspace first." >&2
    exit 1
  fi
fi

# Always include AMENT_PREFIX_PATH in CMake prefix search path
if [[ -n "${AMENT_PREFIX_PATH:-}" ]]; then
  EXTRA_PREFIXES="${EXTRA_PREFIXES:+$EXTRA_PREFIXES;}${AMENT_PREFIX_PATH//:/;}"
fi

# 4. Append pip/conda pybind11 cmake dir if installed in active Python
PYBIND11_CMAKE_DIR="$("$PY_EXE" -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || true)"
if [[ -n "$PYBIND11_CMAKE_DIR" && -d "$PYBIND11_CMAKE_DIR" ]]; then
  echo "[build.sh] Found Python pybind11 CMake dir: $PYBIND11_CMAKE_DIR"
  EXTRA_PREFIXES="${EXTRA_PREFIXES:+$EXTRA_PREFIXES;}$PYBIND11_CMAKE_DIR"
fi

# 5. Always compile with system g++ (matches /opt/ros/humble C++ ABI) and a working cmake
CXX_COMPILER="${CXX:-/usr/bin/g++}"
if [[ ! -x "$CXX_COMPILER" ]]; then
  CXX_COMPILER="$(command -v g++)"
fi
echo "[build.sh] C++ compiler: $CXX_COMPILER ($("$CXX_COMPILER" --version | head -n 1))"

CMAKE_BIN="${CMAKE_BIN:-}"
if [[ -z "$CMAKE_BIN" ]] || ! "$CMAKE_BIN" --version >/dev/null 2>&1; then
  CMAKE_BIN=""
  for _c in "$(command -v cmake 2>/dev/null || true)" /usr/bin/cmake /usr/local/bin/cmake; do
    if [[ -n "$_c" && -x "$_c" ]] && "$_c" --version >/dev/null 2>&1; then
      CMAKE_BIN="$_c"
      break
    fi
  done
fi
if [[ -z "$CMAKE_BIN" ]]; then
  echo "[build.sh] ERROR: No working cmake binary found." >&2
  exit 1
fi
echo "[build.sh] CMake: $CMAKE_BIN ($("$CMAKE_BIN" --version | head -n 1))"

CMAKE_ARGS=(
  -S "$SRC_DIR"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CXX_COMPILER="$CXX_COMPILER"
  -DPython3_EXECUTABLE="$PY_EXE"
  -DSSR_BRIDGE_OUTPUT_DIR="$ROOT_DIR"
)
if [[ -n "$EXTRA_PREFIXES" ]]; then
  CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=${EXTRA_PREFIXES}${CMAKE_PREFIX_PATH:+;${CMAKE_PREFIX_PATH//:/;}}")
fi

# Clean stale CMake cache if switching Python interpreters / conda envs
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
  CACHED_PY="$(grep -E '^Python3_EXECUTABLE:FILEPATH=' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2 || true)"
  if [[ -n "$CACHED_PY" && "$CACHED_PY" != "$PY_EXE" ]]; then
    echo "[build.sh] Python changed ($CACHED_PY -> $PY_EXE); cleaning build dir..."
    rm -rf "$BUILD_DIR"
  fi
fi

"$CMAKE_BIN" "${CMAKE_ARGS[@]}"
"$CMAKE_BIN" --build "$BUILD_DIR" --parallel "$(nproc)"

# 6. Immediate import smoke test under the active Python (catches conda libstdc++ mismatch right away)
echo "[build.sh] Verifying extension import with $PY_EXE ..."
if ! (cd "$ROOT_DIR" && "$PY_EXE" -c "import _ssr_ros2_bridge as b; print('[build.sh] SUCCESS:', b.__file__, 'READ_ONLY=', b.READ_ONLY, 'joints=', len(b.CANONICAL_JOINT_NAMES))"); then
  echo "" >&2
  echo "[build.sh] Import failed! If you see a GLIBCXX / libstdc++.so.6 error inside conda," >&2
  echo "           run ONE of the following:" >&2
  echo "             1) conda install -c conda-forge libstdcxx-ng -y" >&2
  echo "             2) LD_PRELOAD=/usr/lib/$(uname -m)-linux-gnu/libstdc++.so.6 python3 stress_test_head_policy.py" >&2
  exit 1
fi
