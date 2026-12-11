#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")/.."
native=app/minigo_lab/core/native
if [ "$(uname -s)" != Darwin ] || ! command -v clang >/dev/null 2>&1; then
    printf '%s\n' '原生加速未构建，继续使用 Python 棋规。' >&2
    exit 1
fi
out=$(mktemp "$native/.build.XXXXXX")
trap 'rm -f -- "$out"' EXIT HUP INT TERM
clang -dynamiclib -O3 -Wall -Wextra -Werror -o "$out" "$native/native_rules.c"
mv -f -- "$out" "$native/minigo_rules.dylib"
printf '%s\n' 'CPU 原生查气、批量判棋和棋盘编码已构建。重启服务后生效。'
