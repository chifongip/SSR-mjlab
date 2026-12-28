#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$root/sim2sim"
venv="$project/.venv"
aimdk_dir="$project/.aimdk_msgs"
aimdk_repo="${AIMDK_MSGS_REPO:-https://github.com/chifongip/aimdk_msgs.git}"
aimdk_rev="${AIMDK_MSGS_REV:-342980b9008be866f7d6aa93ca0692be55f1a28e}"
ros_distro="${SSR_ROS_DISTRO:-humble}"
ros_setup="/opt/ros/$ros_distro/setup.bash"

usage() {
    cat <<'EOF'
Usage:
  sim2sim-env.sh setup [uv options]    Sync Python 3.10 sim2sim/.venv and fetch aimdk_msgs
  sim2sim-env.sh sim [args...]         Start the MuJoCo ROS 2 sim2sim simulator
  sim2sim-env.sh policy [args...]      Start the 50 Hz SSR ROS 2 ONNX policy
  sim2sim-env.sh run <command> [...]   Run a command in sim2sim/.venv with ROS 2 + aimdk_msgs

Environment overrides:
  UV_CACHE_DIR                 Reuse an existing uv cache
  SSR_ROS_DISTRO               ROS 2 distro under /opt/ros (default: humble)
  SSR_ROS_DOMAIN_ID            Default ROS_DOMAIN_ID when isolated (default: 0)
  SSR_SIM2SIM_KEEP_ROS_ENV=1   Keep host ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY / FASTRTPS profile
  AIMDK_MSGS_PREFIX            Path to an existing aimdk_msgs install/prebuilt prefix
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    setup|sim|policy|run) action=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

export PYTHONNOUSERSITE=1
export PYGAME_HIDE_SUPPORT_PROMPT=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD="${PYTEST_DISABLE_PLUGIN_AUTOLOAD:-1}"

_find_aimdk_prefix() {
    # 1. Explicit caller override
    if [[ -n "${AIMDK_MSGS_PREFIX:-}" && -d "$AIMDK_MSGS_PREFIX" ]]; then
        printf '%s\n' "$AIMDK_MSGS_PREFIX"
        return 0
    fi
    # 2. Already sourced in caller's AMENT_PREFIX_PATH
    if [[ -n "${AMENT_PREFIX_PATH:-}" ]]; then
        local IFS=:
        for entry in $AMENT_PREFIX_PATH; do
            if [[ -d "$entry/share/aimdk_msgs" ]]; then
                printf '%s\n' "$entry"
                return 0
            fi
        done
    fi
    # 3. Managed prebuilt checkout under sim2sim/.aimdk_msgs
    local arch
    arch=$(uname -m)
    local prebuilt="$aimdk_dir/prebuilt_$arch"
    if [[ -d "$prebuilt/share/aimdk_msgs" ]]; then
        printf '%s\n' "$prebuilt"
        return 0
    fi
    return 1
}

_setup_aimdk_msgs() {
    if prefix=$(_find_aimdk_prefix); then
        printf '[sim2sim-env] Using aimdk_msgs at %s\n' "$prefix"
        return 0
    fi
    printf '[sim2sim-env] Cloning aimdk_msgs (%s @ %s) into %s ...\n' \
        "$aimdk_repo" "${aimdk_rev:0:8}" "$aimdk_dir"
    if [[ ! -d "$aimdk_dir/.git" ]]; then
        rm -rf "$aimdk_dir"
        git clone "$aimdk_repo" "$aimdk_dir"
    fi
    git -C "$aimdk_dir" fetch --depth 1 origin "$aimdk_rev" >/dev/null 2>&1 || true
    git -C "$aimdk_dir" checkout --detach "$aimdk_rev" >/dev/null 2>&1 || \
        git -C "$aimdk_dir" checkout "$aimdk_rev"
    if ! prefix=$(_find_aimdk_prefix); then
        printf 'Error: prebuilt aimdk_msgs for %s not found under %s.\n' \
            "$(uname -m)" "$aimdk_dir" >&2
        exit 1
    fi
    printf '[sim2sim-env] aimdk_msgs ready at %s\n' "$prefix"
}

_configure_ros_env() {
    local keep_host_ros="${SSR_SIM2SIM_KEEP_ROS_ENV:-0}"
    local cli_domain_id=""
    local prev=""
    for arg in "$@"; do
        if [[ "$arg" == "--inherit-ros-env" ]]; then
            keep_host_ros=1
        elif [[ "$prev" == "--domain-id" ]]; then
            cli_domain_id="$arg"
        elif [[ "$arg" == --domain-id=* ]]; then
            cli_domain_id="${arg#--domain-id=}"
        fi
        prev="$arg"
    done

    local aimdk_prefix=""
    aimdk_prefix=$(_find_aimdk_prefix || true)

    unset PYTHONPATH
    if [[ -f "$ros_setup" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "$ros_setup"
        set -u
    else
        printf 'Warning: ROS 2 setup not found at %s; ROS 2 features will be unavailable.\n' \
            "$ros_setup" >&2
    fi

    if [[ -n "$aimdk_prefix" ]]; then
        export AMENT_PREFIX_PATH="$aimdk_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
        if [[ -d "$aimdk_prefix/lib" ]]; then
            export LD_LIBRARY_PATH="$aimdk_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        local py_paths=""
        for p in \
            "$aimdk_prefix/local/lib/python3.10/dist-packages" \
            "$aimdk_prefix/lib/python3.10/site-packages"; do
            if [[ -d "$p" ]]; then
                py_paths="${py_paths:+$py_paths:}$p"
            fi
        done
        if [[ -n "$py_paths" ]]; then
            export PYTHONPATH="$py_paths${PYTHONPATH:+:$PYTHONPATH}"
        fi
    fi

    if [[ "$keep_host_ros" != "1" ]]; then
        unset FASTRTPS_DEFAULT_PROFILES_FILE
        unset CYCLONEDDS_URI
        export ROS_LOCALHOST_ONLY=1
        export ROS_DOMAIN_ID="${cli_domain_id:-${SSR_ROS_DOMAIN_ID:-0}}"
    elif [[ -n "$cli_domain_id" ]]; then
        export ROS_DOMAIN_ID="$cli_domain_id"
    fi
}

if [[ "$action" == setup ]]; then
    unset PYTHONPATH
    export UV_PROJECT_ENVIRONMENT="$venv"
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$project/.uv-cache}"
    uv sync --project "$project" --locked --python 3.10 "$@"
    _setup_aimdk_msgs
    if [[ -f "$ros_setup" ]]; then
        _configure_ros_env
        "$venv/bin/python" -c "import rclpy; from aimdk_msgs.msg import JointCommandArray, JointStateArray, McLocomotionVelocity; print('[sim2sim-env] Verified rclpy + aimdk_msgs in Python 3.10')"
    fi
    exit 0
fi

if [[ ! -x "$venv/bin/python" ]]; then
    printf 'Sim2sim environment missing at %s. Run ./sim2sim-env.sh setup first.\n' "$venv" >&2
    exit 1
fi

_configure_ros_env "$@"

case "$action" in
    sim)
        exec "$venv/bin/python" -m ssr_mjlab.sim2sim.run_sim "$@"
        ;;
    policy)
        exec "$venv/bin/python" -m ssr_mjlab.sim2sim.run_policy "$@"
        ;;
    run)
        if [[ $# -eq 0 ]]; then
            usage >&2
            exit 2
        fi
        cmd="$1"
        shift
        if [[ -x "$venv/bin/$cmd" ]]; then
            exec "$venv/bin/$cmd" "$@"
        fi
        if command -v "$cmd" >/dev/null 2>&1; then
            exec "$cmd" "$@"
        fi
        printf 'Command %s not found in %s/bin or PATH.\n' "$cmd" "$venv" >&2
        exit 1
        ;;
esac
