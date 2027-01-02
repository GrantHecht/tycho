#!/usr/bin/env bash
# Check the compiled module in a tycho wheel for Linux or macOS: where it looks
# for libraries, which ones it needs, and which symbols it uses or exports.
#
# Usage: scripts/check_wheel_module.sh <wheel>
#
# The tools decide what is checked: readelf and nm for a Linux wheel, otool and
# nm for a macOS wheel (run it on a Mac). On macOS, MACOSX_DEPLOYMENT_TARGET
# must name the oldest macOS that the wheel promises to support.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <wheel>" >&2
  exit 2
fi
wheel="$1"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
unzip -q "$wheel" _tychopy.abi3.so -d "$tmp"
module="$tmp/_tychopy.abi3.so"
fail=0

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
  # weakly and is missing on older systems. The code asks for the system's version
  # before it calls BLASSetThreading, and the compiler's own code for that question
  # handles a missing _availability_version_check. C++ symbols are weak for other
  # reasons.
  local guarded='_BLASSetThreading|__availability_version_check'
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

case "$(basename "$wheel")" in
  *linux*) check_linux ;;
  *macosx*) check_macos ;;
  *) error "not a wheel for Linux or macOS: $wheel" ;;
esac

if [ "$fail" -eq 0 ]; then
  echo "OK: $(basename "$wheel")"
fi
exit "$fail"
