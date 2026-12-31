#!/usr/bin/env bash
# check_hven_detail.sh — CI lint: tycho uses hven's private headers and
# namespace (`hven/detail/`, `hven::detail`) in four files only:
#   src/solvers/pieces_nlp.cpp
#   include/tycho/detail/utils/thread_pool.h
#   src/bindings/solvers/hven_options_bind.cpp
#   include/tycho/detail/typedefs/super_scalar_traits.h
# The test file tests/cpp/utils/test_platform_residue.cpp may also use
# hven/detail/ipm/solver_init.h and hven::detail::ensure_solver_initialized, and
# tests/cpp/utils/test_thread_pool.cpp may define the accessor struct that hven's
# thread pool names as a friend, in namespace hven::detail.
#
# Scans src/, include/, extensions/, examples/, bench/ and tests/cpp/ (*.h,
# *.hpp, *.cpp). Prints any other use as path:line and exits 1, or prints one
# line and exits 0.
#
# Usage: scripts/check_hven_detail.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PATTERN='hven/detail/|hven::detail|namespace[[:space:]]+hven::detail|using[[:space:]]+namespace[[:space:]]+hven::detail'

ALLOWED_FILES=(
    "src/solvers/pieces_nlp.cpp"
    "include/tycho/detail/utils/thread_pool.h"
    "src/bindings/solvers/hven_options_bind.cpp"
    "include/tycho/detail/typedefs/super_scalar_traits.h"
)

TEST_FILE="tests/cpp/utils/test_platform_residue.cpp"
POOL_TEST_FILE="tests/cpp/utils/test_thread_pool.cpp"

raw="$(grep -rnE "${PATTERN}" src include extensions examples bench tests/cpp \
    --include='*.h' --include='*.hpp' --include='*.cpp' 2>/dev/null || true)"

found=0
while IFS= read -r line; do
    [[ -z "${line}" ]] && continue

    path="${line%%:*}"
    rest="${line#*:}"
    ln="${rest%%:*}"
    content="${rest#*:}"

    # Skip comment-only lines.
    if [[ "${content}" =~ ^[[:space:]]*// ]]; then
        continue
    fi

    allowed=0
    for f in "${ALLOWED_FILES[@]}"; do
        if [[ "${path}" == "${f}" ]]; then
            allowed=1
            break
        fi
    done
    if (( allowed )); then
        continue
    fi

    if [[ "${path}" == "${TEST_FILE}" ]]; then
        c="${content}"
        c="${c//hven\/detail\/ipm\/solver_init.h/}"
        c="${c//hven::detail::ensure_solver_initialized/}"
        if ! grep -qE "${PATTERN}" <<<"${c}"; then
            continue
        fi
    fi

    if [[ "${path}" == "${POOL_TEST_FILE}" &&
        "${content}" =~ ^(\}[[:space:]]*//[[:space:]]*)?namespace[[:space:]]+hven::detail ]]; then
        continue
    fi

    printf '%s:%s\n' "${path}" "${ln}"
    found=1
done <<<"${raw}"

if (( found )); then
    exit 1
fi

echo "check_hven_detail.sh: clean — hven::detail used only in the allowed files."
exit 0
