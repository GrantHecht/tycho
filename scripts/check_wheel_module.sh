#!/usr/bin/env bash
# Check the compiled module in a tycho wheel: which libraries it needs, and for
# Linux and macOS where it looks for them and which symbols it uses or exports.
#
# Usage: scripts/check_wheel_module.sh <wheel>
#
# Needs readelf and nm for a Linux wheel, otool and nm for a macOS wheel (run it
# on a Mac), and llvm-readobj for a Windows wheel. On macOS,
# MACOSX_DEPLOYMENT_TARGET must name the oldest macOS that the wheel promises to
# support.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <wheel>" >&2
  exit 2
fi
wheel="$1"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fail=0

# unpack <file>: take the compiled module out of the wheel. The bash of Git for
# Windows has no unzip, so Python unpacks the wheel there.
unpack() {
  if command -v unzip > /dev/null; then
    unzip -q "$wheel" "$1" -d "$tmp"
  else
    python -m zipfile -e "$wheel" "$tmp"
  fi
  module="$tmp/$1"
}

error() {
  echo "::error::$1"
  fail=1
}

check_linux() {
  # Relative to site-packages, this is where pip and uv put the library of the
  # package intel-openmp. Nothing else may be searched, above all no folder of
  # the building machine.
  local expected_rpath='$ORIGIN/../../../lib:$ORIGIN/lib'
  local allowed='libiomp5.so libm.so.6 libstdc++.so.6 libgcc_s.so.1 libc.so.6 ld-linux-x86-64.so.2 libdl.so.2 libpthread.so.0 librt.so.1'
  local rpath needed lib

  rpath=$(readelf -d "$module" | sed -nE 's/.*\((RPATH|RUNPATH)\).*Library (r|run)path: \[(.*)\]/\3/p')
  echo "RPATH/RUNPATH: ${rpath:-<none>}"
  if [ "$rpath" != "$expected_rpath" ]; then
    error "_tychopy RPATH/RUNPATH is not exactly $expected_rpath"
  fi

  needed=$(readelf -d "$module" | sed -nE 's/.*\(NEEDED\).*Shared library: \[(.*)\]/\1/p')
  echo "NEEDED:"
  printf '  %s\n' $needed
  for lib in $needed; do
    case " $allowed " in
      *" $lib "*) ;;
      *) error "_tychopy needs $lib, which is not in the allowed list" ;;
    esac
  done

  # MKL's functions must stay inside the module. Otherwise another MKL in the
  # process (Anaconda's NumPy) takes their place.
  nm -D --defined-only "$module" | awk '{print $3}' > "$tmp/exported.txt"
  if grep -iE '^(mkl_|pardiso|d?gemm_?$|dgetrf_?$|cblas_|lapacke_)' "$tmp/exported.txt" > "$tmp/mkl.txt"; then
    head -5 "$tmp/mkl.txt"
    error "_tychopy exports $(wc -l < "$tmp/mkl.txt") functions of MKL, such as those above"
  fi
}

check_macos() {
  local target="${MACOSX_DEPLOYMENT_TARGET:?must be set}"
  local minos

  echo "Needed libraries:"
  # The first line is the file itself.
  otool -L "$module" | tail -n +2 | tee "$tmp/needed.txt"
  if awk '{print $1}' "$tmp/needed.txt" | grep -v -e '^/usr/lib/' -e '^/System/Library/'; then
    error "_tychopy needs the libraries above, which other machines do not have"
  fi

  minos=$(otool -l "$module" | awk '$1 == "minos" {print $2}')
  echo "Oldest macOS: ${minos:-<none>}"
  if [ "$minos" != "$target" ]; then
    error "_tychopy is built for macOS ${minos:-<none>} and newer, expected $target"
  fi

  nm -m -u "$module" > "$tmp/undefined.txt"
  # The linker accepts every missing symbol, because those of Python are found
  # only at import. So a symbol that no library has would stop the import.
  if grep '(dynamically looked up)' "$tmp/undefined.txt" | grep -vE ' __?Py[A-Za-z0-9_]* '; then
    error "no library has the symbols above"
  fi
  # A function of the system that is newer than the deployment target is linked
  # weakly and is missing on older systems. Allowed are functions whose every call
  # is guarded: the code asks for the system's version before BLASSetThreading, as
  # does Apple's header before _SparseNumericFactorLU_Double (but not before
  # _SparseSymbolicFactorLU), and the compiler's own code for that question handles
  # a missing _availability_version_check. C++ symbols are weak for other reasons.
  local guarded='_BLASSetThreading|__SparseNumericFactorLU_Double|__availability_version_check'
  if grep ' weak external ' "$tmp/undefined.txt" | grep -vE " weak external (__Z[^ ]*|$guarded) "; then
    error "the symbols above are newer than macOS $target; add them to the list if each call is guarded"
  fi
  check_libcxx "$target"
}

# The module uses the system's libc++, but is compiled with the headers of a
# newer one (Homebrew's LLVM). Compare its symbols with LLVM's list for the
# libc++ that macOS 14.0 has (see libcxx/include/__configuration/availability.h).
check_libcxx() {
  local url=https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-16.0.6/libcxx/lib/abi/arm64-apple-darwin.libcxxabi.v1.stable.exceptions.nonew.abilist
  local sha256=adf8ccb3597b18276c0e2a922b2a8a2135e38d9822ee04ed790b1ce998dbaa14

  if [ "$1" != 14.0 ]; then
    error "the list of libc++ symbols is for macOS 14.0, not $1: choose the one that belongs to it"
    return
  fi
  curl -fsSL --retry 5 -o "$tmp/abilist.txt" "$url"
  echo "$sha256  $tmp/abilist.txt" | shasum -a 256 -c - > /dev/null
  sed -nE "s/^\{'is_defined': True, 'name': '([^']*)'.*/\1/p" "$tmp/abilist.txt" | sort -u > "$tmp/available.txt"
  sed -nE 's/.* external ([^ ]+) \(from libc\+\+(abi)?\).*/\1/p' "$tmp/undefined.txt" | sort -u > "$tmp/used.txt"
  echo "Symbols of libc++: $(wc -l < "$tmp/used.txt") used, $(wc -l < "$tmp/available.txt") available"
  if [ ! -s "$tmp/used.txt" ]; then
    error "nm shows no symbol of libc++, so this check has seen nothing"
  fi
  if comm -23 "$tmp/used.txt" "$tmp/available.txt" | grep .; then
    error "the libc++ of macOS $1 does not have the symbols above"
  fi
}

check_windows() {
  # Windows has KERNEL32.dll and the api-ms-win-crt files. Python brings python3.dll
  # and the vcruntime files, the package intel-openmp brings libiomp5md.dll.
  # None of them brings the two msvcp140 files: they belong to Microsoft's Visual
  # C++ runtime, which the user's machine must have.
  local allowed='python3.dll kernel32.dll vcruntime140.dll vcruntime140_1.dll libiomp5md.dll msvcp140.dll msvcp140_atomic_wait.dll'
  local needed lib

  needed=$(llvm-readobj --coff-imports "$module" | tr -d '\r' | awk '$1 == "Name:" {print tolower($2)}')
  echo "Needed libraries:"
  printf '  %s\n' $needed
  if [ -z "$needed" ]; then
    error "llvm-readobj shows no needed library, so this check has seen nothing"
  fi
  for lib in $needed; do
    case " $allowed " in
      *" $lib "*) continue ;;
    esac
    case "$lib" in
      api-ms-win-crt-*.dll) ;;
      *) error "_tychopy needs $lib, which is not in the allowed list" ;;
    esac
  done
}

case "$(basename "$wheel")" in
  *linux*) unpack _tychopy.abi3.so; check_linux ;;
  *macosx*) unpack _tychopy.abi3.so; check_macos ;;
  *win_amd64*) unpack _tychopy.pyd; check_windows ;;
  *) error "the name has no known platform tag: $wheel" ;;
esac

if [ "$fail" -eq 0 ]; then
  echo "OK: $(basename "$wheel")"
fi
exit "$fail"
