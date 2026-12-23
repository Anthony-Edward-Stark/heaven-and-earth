#!/bin/bash
# 一个镜头一个进程，渲完就释放内存
cd "$(dirname "$0")"; PY=${PY:-python}
for s in "$@"; do $PY render.py shot $s 2>&1 | grep -v -i -E "warn|sys.prefix"; done
