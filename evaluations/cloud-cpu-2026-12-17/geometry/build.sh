#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?SPERR pinned checkout}")
out=$(realpath "${2:?output directory}")
pin=9a16ab0ea3af8f4d534634a51d51d65acb9fcb37
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
sed -e 's/@SPERR_VERSION_MAJOR@/0/g' -e 's/@SPERR_VERSION_MINOR@/8/g' -e 's/@SPERR_VERSION_PATCH@/5/g' -e "s/@GIT_SHA1@/$pin/g" -e 's/@GIT_BRANCH@/main/g' -e '/^#cmakedefine USE_OMP/d' "$src/SperrConfig.h.in" >"$out/SperrConfig.h"
g++ -O3 -DNDEBUG -march=native -std=c++20 -fPIC -shared -I"$out" -I"$src/include" "$src"/src/*.cpp -o "$out/libSPERR.so"
