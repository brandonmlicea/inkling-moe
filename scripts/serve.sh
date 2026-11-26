#!/bin/bash
# usage: serve.sh <port> <log> [extra llama-server args...]
# LLAMA: folder of llama.cpp b12633 (CUDA build) with the patched llama.dll; MODEL: the Inkling 2 Mini GGUF
# LLAMA_MOE_RELEVANCE_* variables pass through to the server
port=$1; log=$2; shift 2
cd "$LLAMA" && (./llama-server -m "$MODEL" --host 127.0.0.1 --port $port -np 1 --jinja -fa on -ctk q4_0 -ctv q4_0 \
  -ngl 99 -ot '\.ffn_(up|down|gate|gate_up)_exps\.weight=CPU' -t 4 --override-kv inkling2_loop.expert_used_count=int:6 -bs --samplers "penalties;top_k;temperature" "$@" > "$log" 2>&1 &)
until curl -s -m 3 127.0.0.1:$port/health | grep -q '"ok"'; do sleep 2; done
