#!/bin/bash
# usage: bench.sh <label> <ctx> <cache MiB> <relevance MiB, 0 for the plain cache>
# generation speed on a logic, a code and a sci-fi prompt, one after another in the same server
here=$(cd "$(dirname "$0")" && pwd)
label=$1; ctx=$2; cache=$3; rel=$4
export LLAMA_MOE_RELEVANCE_MIB=$rel LLAMA_MOE_RELEVANCE_PRIOR="$here/../profile/prior.txt" LLAMA_MOE_RELEVANCE_START=0.5 LLAMA_MOE_RELEVANCE_SWAPS=4
"$here/serve.sh" 47950 "bench-$label.log" -c $ctx -ub 2 --no-op-offload --moe-cache-mib $cache
out="$label:"
for p in "Explain step by step whether this argument is valid: all bloops are razzies, some razzies are lazzies, so some bloops are lazzies." \
         "Write a Python function that merges overlapping intervals and explain its complexity." \
         "Describe how a generation ship could keep its crew alive for 400 years between stars."; do
  out="$out $(python "$here/ask.py" 47950 "$p" 200 | sed -E 's/^gen ([0-9.]+) tok.s.*/\1/')"
done
echo "$out tok/s"
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 47950 -State Listen | ForEach-Object { Stop-Process -Id \$_.OwningProcess -Force }" 2>/dev/null || pkill -f -- "--port 47950"
