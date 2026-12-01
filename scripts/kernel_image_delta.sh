#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
#
# The two things docs/contributing.md asks of every kernel PR ("Kernel structure
# and code size"), for the entries named on the command line or in a list file:
# a function map of each entry's image, and the image delta from a --gc-sections
# link.
#
# For each ref, the library's Include/ and Source/ are taken with git archive,
# every Source/ file is compiled into one archive with one section per function
# and per data object, and one program per entry is linked against it with
# --gc-sections, beside a floor program that references nothing of the library.
# An entry's program holds the entry's address in a volatile object, so the link
# keeps the entry and everything it reaches and nothing else of the library,
# whatever its arguments. A program given as a C file (a consumer of an inline
# body, say) is compiled and linked the same way. The script prints, per program:
#   - the function map at each ref: every function of the image that the library
#     archive defines, with its size from nm (a static inline body leaves no
#     symbol: its code is inside the function that includes it);
#   - each image's text, data and bss, the delta of text + data against the first
#     ref, and against the floor of the same ref (what the entry adds);
#   - the defined function symbols each image gains or loses against the first
#     ref, so a function the program does not need shows up by name;
#   - whether each intended symbol is in the image (by default the entry itself).
# A program that does not compile or link at a ref (an entry that ref does not
# have) is reported as absent there. Sizes are the linker's; nothing here runs or
# times the code.
#
# Usage:
#   scripts/kernel_image_delta.sh [options] <base-ref> <ref> [<ref>...]
#
# Options:
#   --entry <symbol>       measure this entry (repeatable)
#   --entries <file>       measure the entries and programs a list file names:
#                          one per line, `#` to the end of a line a comment;
#                            <symbol>
#                            program <name> <file.c> [<intended symbol>...]
#                          a program's file (a path relative to the list file)
#                          is read from the working tree, and main() is its own
#   --cpu <cpu>            -mcpu value (default cortex-m55+nomve)
#   --fpu <fpu>            -mfpu value (default: none, the cpu's own)
#   --opt <flags>          optimisation flags (default -O2)
#   --f16 <0|1>            ARM_NN_ENABLE_F16 (default 0; the header refuses
#                          float16 without an FPU half-precision extension,
#                          e.g. on +nomve)
#   --jobs <n>             parallel compiles (default 3)
#   --keep <dir>           build under <dir> and keep it (default: a temporary
#                          directory, removed on exit)
# With no --entry or --entries, the entries are arm_fully_connected_f32 and
# arm_argmax_f32.
#
# Exit status: 0; 1 an intended symbol is missing from an image of the last ref;
# 2 usage; 3 a tool is missing; 4 the library does not build at a ref.
#
# Needs git and arm-none-eabi-{gcc,ar,nm,size} on PATH.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

cpu="cortex-m55+nomve"
fpu=""
opt="-O2"
f16="0"
jobs="3"
keep=""
refs=()
entries=()
# Programs given as files: parallel arrays of name, source and intended symbols.
program_names=()
program_files=()
program_intended=()

usage() {
  sed -n '/^# Usage:/,/^# Needs/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

read_list() {
  local file="$1" line kind name source dir
  [[ -f "${file}" ]] || { echo "no list file ${file}" >&2; exit 2; }
  dir="$(cd "$(dirname "${file}")" && pwd)"
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%%#*}"
    read -r -a words <<< "${line}" || true
    [[ ${#words[@]} -eq 0 ]] && continue
    kind="${words[0]}"
    if [[ "${kind}" == "program" ]]; then
      [[ ${#words[@]} -ge 3 ]] || { echo "program needs a name and a file: ${line}" >&2; exit 2; }
      name="${words[1]}"
      source="${words[2]}"
      [[ "${source}" == /* ]] || source="${dir}/${source}"
      program_names+=("${name}")
      program_files+=("${source}")
      program_intended+=("${words[*]:3}")
    else
      entries+=("${kind}")
    fi
  done < "${file}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --entry) entries+=("$2"); shift 2 ;;
    --entries) read_list "$2"; shift 2 ;;
    --cpu) cpu="$2"; shift 2 ;;
    --fpu) fpu="$2"; shift 2 ;;
    --opt) opt="$2"; shift 2 ;;
    --f16) f16="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    --keep) keep="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) refs+=("$1"); shift ;;
  esac
done

if [[ ${#refs[@]} -lt 2 ]]; then
  usage >&2
  exit 2
fi
if [[ ${#entries[@]} -eq 0 && ${#program_names[@]} -eq 0 ]]; then
  entries=(arm_fully_connected_f32 arm_argmax_f32)
fi

for tool in git arm-none-eabi-gcc arm-none-eabi-ar arm-none-eabi-nm arm-none-eabi-size; do
  command -v "${tool}" >/dev/null || { echo "${tool} not on PATH" >&2; exit 3; }
done

if [[ -n "${keep}" ]]; then
  mkdir -p "${keep}"
  work="$(cd "${keep}" && pwd)"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/kernel_image_delta.XXXXXX")"
  trap 'rm -rf "${work}"' EXIT
fi

arch=(-mcpu="${cpu}" -mthumb -mfloat-abi=hard)
[[ -n "${fpu}" ]] && arch+=(-mfpu="${fpu}")
read -r -a opt_flags <<< "${opt}"
cflags=("${arch[@]}" "${opt_flags[@]}" -ffunction-sections -fdata-sections
        -DARM_NN_ENABLE_F32=1 -DARM_NN_ENABLE_F16="${f16}")

# Every program: the floor, one per entry, then the given files.
programs=(floor)
mkdir -p "${work}/programs"
cat > "${work}/programs/floor.c" <<'EOF'
volatile int image_delta_sink;
int main(void) { return image_delta_sink; }
EOF
intended=("")
for e in ${entries[@]+"${entries[@]}"}; do
  programs+=("${e}")
  intended+=("${e}")
  cat > "${work}/programs/${e}.c" <<EOF
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"
typedef void (*image_delta_function)(void);
volatile image_delta_function image_delta_keep = (image_delta_function)${e};
int main(void) { return image_delta_keep != 0; }
EOF
done
for i in ${program_names[@]+"${!program_names[@]}"}; do
  programs+=("${program_names[$i]}")
  intended+=("${program_intended[$i]}")
  cp "${program_files[$i]}" "${work}/programs/${program_names[$i]}.c"
done

# Called by the xargs workers below, through export -f.
# shellcheck disable=SC2329
compile_one() {
  local src="$1" obj
  obj="${build}/obj/$(echo "${src}" | tr / _).o"
  arm-none-eabi-gcc "${cflags[@]}" -I"${build}/src/Include" -c "${build}/src/${src}" -o "${obj}" \
    2>"${obj}.log" || { echo "FAIL ${src}"; cat "${obj}.log" >&2; }
}
export -f compile_one

labels=()
for ref in "${refs[@]}"; do
  label="$(git -C "${repo_root}" rev-parse --short=8 "${ref}^{commit}")"
  labels+=("${label}")
  build="${work}/${label}"
  rm -rf "${build}"
  mkdir -p "${build}/src" "${build}/obj" "${build}/elf"
  git -C "${repo_root}" archive "${label}" Include Source | tar -x -C "${build}/src"
  export build
  export cflags_line="${cflags[*]}"
  # The single quotes are deliberate: each worker expands its own arguments.
  # shellcheck disable=SC2016
  fails="$(cd "${build}/src" && find Source -name '*.c' | sort \
    | xargs -P "${jobs}" -n 1 bash -c 'read -r -a cflags <<< "${cflags_line}"; compile_one "$0"')"
  if [[ -n "${fails}" ]]; then
    echo "${fails}" >&2
    echo "library build failed at ${ref}" >&2
    exit 4
  fi
  arm-none-eabi-ar rcs "${build}/libheliacore.a" "${build}"/obj/*.o
  arm-none-eabi-nm --defined-only "${build}/libheliacore.a" 2>/dev/null | awk 'NF == 3 && $2 ~ /^[Tt]$/ {print $3}' \
    | sort -u > "${build}/library.functions"
  for p in "${programs[@]}"; do
    rm -f "${build}/elf/${p}.elf"
    if arm-none-eabi-gcc "${cflags[@]}" -I"${build}/src/Include" -c "${work}/programs/${p}.c" -o "${build}/elf/${p}.o" \
         >"${build}/elf/${p}.compile.log" 2>&1 &&
       arm-none-eabi-gcc "${arch[@]}" --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections \
         "${build}/elf/${p}.o" "${build}/libheliacore.a" -o "${build}/elf/${p}.elf" >"${build}/elf/${p}.link.log" 2>&1; then
      arm-none-eabi-nm --defined-only "${build}/elf/${p}.elf" | awk '$2 ~ /^[Tt]$/ {print $3}' | sort \
        > "${build}/elf/${p}.functions"
      # The library's functions in the image, with their sizes, largest first.
      arm-none-eabi-nm -S --size-sort --defined-only "${build}/elf/${p}.elf" | awk '$3 ~ /^[Tt]$/ {print $4, $2}' \
        | sort -k1,1 | join - "${build}/library.functions" | awk '{print $2, $1}' | sort -r > "${build}/elf/${p}.map"
    fi
  done
done

flash_of() {
  local text data
  read -r text data _ < <(arm-none-eabi-size -B "$1" | awk 'NR == 2')
  echo $((text + data))
}

echo "kernel image delta: ${arch[*]} ${opt} -ffunction-sections -fdata-sections ARM_NN_ENABLE_F32=1" \
  "ARM_NN_ENABLE_F16=${f16}; link --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections"
echo "compiler: $(arm-none-eabi-gcc --version | head -n 1)"
echo "refs: ${refs[*]} -> ${labels[*]}"
echo

missing=0
last="${labels[$((${#labels[@]} - 1))]}"
for idx in "${!programs[@]}"; do
  p="${programs[$idx]}"
  echo "== ${p}"
  for label in "${labels[@]}"; do
    elf="${work}/${label}/elf/${p}.elf"
    if [[ ! -f "${elf}" ]]; then
      echo "-- ${label}: absent (does not compile or link at this ref)"
      continue
    fi
    floor="$(flash_of "${work}/${label}/elf/floor.elf")"
    flash="$(flash_of "${elf}")"
    read -r text data bss _ < <(arm-none-eabi-size -B "${elf}" | awk 'NR == 2')
    line="-- ${label}: text ${text} data ${data} bss ${bss}; text+data ${flash}"
    [[ "${p}" != "floor" ]] && line="${line}, ${p} adds $((flash - floor)) over the floor"
    base_elf="${work}/${labels[0]}/elf/${p}.elf"
    if [[ "${label}" != "${labels[0]}" && -f "${base_elf}" ]]; then
      line="${line}; delta against ${labels[0]}: $((flash - $(flash_of "${base_elf}")))"
    fi
    echo "${line}"
    if [[ -s "${work}/${label}/elf/${p}.map" ]]; then
      echo "   function map (hex bytes, library functions in the image):"
      sed 's/^/     /' "${work}/${label}/elf/${p}.map"
    fi
    if [[ "${label}" != "${labels[0]}" && -f "${base_elf}" ]]; then
      diff_lines="$(comm -3 "${work}/${labels[0]}/elf/${p}.functions" "${work}/${label}/elf/${p}.functions" \
        | awk -F '\t' '{ if ($1 == "") print "+ " $2; else print "- " $1 }' | tr '\n' ' ')"
      echo "   functions gained (+) or lost (-) against ${labels[0]}: ${diff_lines:-(none)}"
    fi
    for want in ${intended[$idx]}; do
      if grep -qx "${want}" "${work}/${label}/elf/${p}.functions"; then
        echo "   intended ${want}: in the image"
      else
        echo "   intended ${want}: MISSING"
        [[ "${label}" == "${last}" ]] && missing=1
      fi
    done
  done
  echo
done
exit "${missing}"
