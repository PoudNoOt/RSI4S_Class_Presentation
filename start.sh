#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    check) args=(--check) ;;
    run) args=() ;;
    *) echo 'Usage: bash start.sh {check|run} [--rounds 40] [--seconds N] [--gpu 0] [--llm-gpu 1] [--model Qwen/Qwen3-8B|deepseek-flash] [--mode fixed|coevolve] [--memory-mode off|run|both] [--legacy-agents] [--no-publish] [--memory-snapshot N] [--memory-root DIR]'; exit 2 ;;
esac
shift
if [[ "$(uname -s)" != Linux || ! -x /usr/bin/bwrap ]]; then
    echo 'MAT_05 requires Linux and /usr/bin/bwrap (install the bubblewrap package).' >&2
    exit 1
fi
umask 077
src="$(cd "$(dirname "$0")" && pwd)"
base="${MAT05_HOME:-$HOME/.local/share/mat05-starter}"
if (( EUID == 0 )) && [[ -z "${MAT05_HOME:-}" ]]; then base=/opt/mat05-starter; fi
mkdir -p "$base"
base="$(realpath "$base")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${MAT05_PYTHON:-$base/venv/bin/python}"
if [[ -z "${MAT05_PYTHON:-}" ]]; then
    echo "Preparing Python dependencies..."
    if [[ ! -x "$py" ]]; then python3.12 -m venv "$base/venv"; fi
    "$py" -m pip --version >/dev/null || { echo "Install python3.12-venv, then run python3.12 -m venv $base/venv" >&2; exit 1; }
    "$py" -m pip install --disable-pip-version-check -q -r "$src/runtime/requirements.txt"
fi
bundle="${MAT05_BUNDLE:-$base/data/rsi4s_task48}"
if [[ -z "${MAT05_BUNDLE:-}" && ! -f "$base/data/.ready" ]]; then
    dl="$base/data/download"
    for f in archives.json files.jsonl.gz tools/unpack.py archives/MAT_05.tar.gz.part0000; do
        echo "Downloading $f from ModelScope..."
        curl -fsSL --create-dirs -o "$dl/$f" "https://modelscope.cn/api/v1/datasets/purshow/RSI4S-Bench/repo?Revision=master&FilePath=${f//\//%2F}"
    done
    echo "1d73a02e9ae1cd6321cdf313273780757b4f7a403a962bfc20a1e67f0d9576f8  $dl/tools/unpack.py" | sha256sum -c -
    "$py" -X utf8 "$dl/tools/unpack.py" --tasks MAT_05 --dest "$base/data" | sed '/^Next, in the RSI4S code checkout:/d'
    touch "$base/data/.ready"
fi
[[ -f "$bundle/packages/MAT_05/metadata.json" && -f "$bundle/sources/MAT_05/evaluation/evaluator.py" ]] || { echo "Missing MAT_05 in $bundle" >&2; exit 1; }
bundle="$(realpath "$bundle")"
work="$(mktemp -d "$base/job-XXXXXXXX")"
cp -R "$src/runtime/." "$work/"
cp -R "$src/agent" "$src/example/T00.py" "$src/example/T01.py" "$work/"
cd "$work"
echo "Workspace: $work"
exec "$py" -B -u main.py --bundle "$bundle" --memory-root "$base/memory" "${args[@]}" "$@"
