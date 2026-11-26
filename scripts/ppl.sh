#!/bin/bash
# usage: ppl.sh <text file> <chunks> [VAR=value...]: perplexity of 512-token chunks, with LLAMA_MOE_RELEVANCE_* given as VAR=value
f=$1; n=$2; shift 2
cd "$LLAMA" && env "$@" ./llama-perplexity -m "$MODEL" -f "$f" -c 512 -b 512 -ub 512 -ngl 99 --n-cpu-moe 99 -fa on -t 4 --chunks $n \
  --override-kv inkling2_loop.expert_used_count=int:6 2>&1 | grep -oE "Final estimate: PPL = [0-9.]+" | sed 's/.*= //'
