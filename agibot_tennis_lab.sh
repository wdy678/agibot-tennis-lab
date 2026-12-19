#!/usr/bin/env bash

# 获取脚本所在目录的绝对路径并导出为环境变量
export AGIBOT_TENNIS_LAB_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"

# bash 命令行参数的自动补全
# task env name autocomplete
_agibot_tennis_lab_python_argcomplete_wrapper() {
    local IFS=$'\013'
    local SUPPRESS_SPACE=0

    if ! [[ -x "${CONDA_PREFIX:-}/bin/python" ]]; then
        return 0
    fi

    if compopt +o nospace 2> /dev/null; then
        SUPPRESS_SPACE=1
    fi

    COMPREPLY=( $(IFS="$IFS" \
                    COMP_LINE="$COMP_LINE" \
                    COMP_POINT="$COMP_POINT" \
                    COMP_TYPE="$COMP_TYPE" \
                    _ARGCOMPLETE=1 \
                    _ARGCOMPLETE_SUPPRESS_SPACE=$SUPPRESS_SPACE \
                    "${CONDA_PREFIX}/bin/python" "${AGIBOT_TENNIS_LAB_PATH}/scripts/rsl_rl/train.py" 8>&1 9>&2 1>/dev/null 2>/dev/null) )
}

_agibot_tennis_lab_register_completion() {
    if command -v complete &> /dev/null; then
        complete -o nospace -F _agibot_tennis_lab_python_argcomplete_wrapper "./agibot_tennis_lab.sh" 2> /dev/null || true
    fi
}

_agibot_tennis_lab_usage() {
    cat <<'EOF'
Usage: ./agibot_tennis_lab.sh [-i|--install] [-l|--list] [-t|--train] [-p|--play] [-h|--help]
EOF
}

_agibot_tennis_lab_require_python() {
    if [[ -z "${CONDA_PREFIX:-}" || ! -x "${CONDA_PREFIX}/bin/python" ]]; then
        echo "[Error] No active Conda environment with a usable Python interpreter. Please activate the Isaac Lab Conda environment first." >&2
        return 1
    fi

    python_exe="${CONDA_PREFIX}/bin/python"
}

# 设置 conda 环境
_agibot_setup_conda_env() {
    local activate_dir="${CONDA_PREFIX}/etc/conda/activate.d"
    local activate_script="${activate_dir}/agibot_tennis_lab.sh"

    mkdir -p "${activate_dir}"
    printf '%s\n' \
        '#!/usr/bin/env bash' \
        '# Register Agibot Tennis Lab environment helpers and completion.' \
        "source $(printf '%q' "${AGIBOT_TENNIS_LAB_PATH}/agibot_tennis_lab.sh")" \
        > "${activate_script}"
}

# Conda activation hooks source this file. Define helpers and completion only.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    _agibot_tennis_lab_register_completion
    return 0
fi

case "${1:-}" in
    # 安装
    -i|--install)
        _agibot_tennis_lab_require_python || exit 1
        if command -v git &> /dev/null && ! git lfs install 2> /dev/null; then
            echo "[Warning] Git LFS setup failed; continuing without it." >&2
        fi
        "${python_exe}" -m pip install -e "${AGIBOT_TENNIS_LAB_PATH}/source/agibot_tennis_lab/" || exit 1
        _agibot_setup_conda_env
        if command -v activate-global-python-argcomplete &> /dev/null && ! activate-global-python-argcomplete 2> /dev/null; then
            echo "[Warning] Global Python argcomplete setup failed; project-local completion remains available after reactivation." >&2
        fi
        echo "[Info] Installation complete. Deactivate and reactivate the Conda environment to load Agibot Tennis Lab helpers."
        ;;
    # 列出环境
    -l|--list)
        _agibot_tennis_lab_require_python || exit 1
        shift
        "${python_exe}" "${AGIBOT_TENNIS_LAB_PATH}/scripts/list_envs.py" "$@"
        ;;
    # 推理
    -p|--play)
        _agibot_tennis_lab_require_python || exit 1
        shift
        "${python_exe}" "${AGIBOT_TENNIS_LAB_PATH}/scripts/rsl_rl/play.py" "$@"
        ;;
    # 训练
    -t|--train)
        _agibot_tennis_lab_require_python || exit 1
        shift
        "${python_exe}" "${AGIBOT_TENNIS_LAB_PATH}/scripts/rsl_rl/train.py" --headless "$@"
        ;;
    -h|--help)
        _agibot_tennis_lab_usage
        ;;
    "")
        _agibot_tennis_lab_usage >&2
        exit 1
        ;;
    *)
        echo "[Error] Unknown option: $1" >&2
        _agibot_tennis_lab_usage >&2
        exit 1
        ;;
esac
