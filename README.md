# inkling-moe

A C++ module for llama.cpp that runs [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) with its full 262,144-token context on an 8 GB GPU, by keeping only the experts the conversation is actually using on the card and unlocking the rest as the routing asks for them.

Inkling 2 Mini is a mixture of experts: every layer has 96 experts (after I slimmed it from 128), and each token is routed to 6 of them. All of them together are 5.2 GB. On an 8 GB card that leaves room for about 69,000 tokens of context, not 262,144. llama.cpp can keep the experts in RAM and cache the ones in use on the GPU, but a cache that has to fetch a missing expert in the middle of a token is slow: 8 to 13 tokens a second here.

So instead of letting any of the 96 experts be picked and hoping it is cached, the module decides which experts are allowed, puts exactly those on the GPU, and masks the rest out of the router. It starts from the experts a profile says matter for reasoning, code and sci-fi, watches where each token wanted to go, and swaps experts in and out between tokens. Nothing is fetched mid-token, so the GPU never waits on the CPU.

## Results

RTX 4060 (8 GB), Ryzen 7 5800X, 32 GB RAM, Windows 11, llama.cpp b12633 (CUDA 12.4). Unsloth's UD-IQ2_XXS file, slimmed to the 96 experts per layer its imatrix routes to most, 6 experts a token. Measured with Starteammate Desktop's bench (`bench/llm.mjs`: three prompts, five pass/fail checks, a fact hidden in a long prompt).

| Setup | Context | Tokens a second | Checks | Fact found |
|---|---|---|---|---|
| Whole model on the GPU (before) | 65,536 (about 69,000 at most) | 39 | 5/5 | |
| Experts in RAM, llama.cpp's MoE cache, 3.65 GB of it | 262,144 | 31 to 32 (96% hits) | | |
| **This module, 3.2 GB of experts pinned** | **262,144** | **37 to 38** | **5/5** | **9,540 tokens deep** |

Four times the context at 95% of the speed. Against the cache it replaces, at the same budget on the same card:

| GPU memory for experts | llama.cpp's MoE cache | Relevance mask on that cache | Pinned (this module) |
|---|---|---|---|
| 1 GB (GPU shared with other apps) | 7.7 to 8.4 | 19 to 21 | 24 to 25 |
| 2 GB (GPU otherwise idle, runs alternated) | 19.6 to 21.5 | | 34 to 39 |

The plain cache missed 7 to 11% of lookups and uploaded 30 to 44 GB over three answers; with the mask the same cache hit 99.1% and uploaded 3.7 GB, and pinning removes the lookups altogether.

## How it works

`src/llama-moe-relevance.cpp` (about 450 lines) hooks into llama.cpp's MoE graph right before the router picks its top 6:

1. **Mask.** Each layer has a mask of 96 numbers on the GPU: 0 for an allowed expert, -1e9 for a blocked one. It is added to the router's scores, so a blocked expert can never be picked and the model routes to its best allowed choice instead.
2. **Demand.** In the same graph it also computes, for every expert, how much router probability it would have gotten without the mask. That is the "where did this token want to go" signal, read back after each batch.
3. **Progressive unlocking.** Demand goes into a running average with a half-life of 512 tokens. Between batches, the blocked experts with the most demand per byte are unlocked, and if the budget is full they replace the allowed expert with the least demand, but only when they are wanted 1.25x more, so it does not thrash. Every layer keeps at least 8 experts.
4. **Pinned in the MoE cache.** With `--moe-cache-mib`, the allowed experts live in llama.cpp's MoE cache and the module decides what goes in each slot. The slot maps stay on the GPU and are only rewritten between batches, so a whole token runs on the GPU with no lookups on the host. That is the difference between 18 and 34 tokens a second.
5. **Prior.** At the start, half the budget is filled from `profile/prior.txt`; the other half is left for the conversation to unlock.

It is configured with environment variables, so llama-server needs no new flags:

| Variable | Meaning |
|---|---|
| `LLAMA_MOE_RELEVANCE_MIB` | turns it on; without `--moe-cache-mib` it is the budget of a mask with no cache (for testing quality) |
| `LLAMA_MOE_RELEVANCE_PRIOR` | the per-layer prior, one line of 96 numbers per layer |
| `LLAMA_MOE_RELEVANCE_START` | share of the budget filled from the prior at the start (0.5) |
| `LLAMA_MOE_RELEVANCE_SWAPS` | experts unlocked at most per batch (32; I use 4 with `-ub 2`) |
| `LLAMA_MOE_RELEVANCE_HALF_LIFE` | tokens over which demand halves (512) |
| `LLAMA_MOE_RELEVANCE_STATS` | writes every expert's demand to a file, to build profiles |

## Which experts are "not relevant"

I wanted to know if some experts mostly hold things I never ask a local model about, like celebrity trivia, so they could go first. I ran 25,600 tokens of four kinds of text through the model with `LLAMA_MOE_RELEVANCE_STATS` and counted where the router sent them: grade-school math word problems (GSM8K) for reasoning, TypeScript from my own projects for code, four H. G. Wells and Mary Shelley novels for sci-fi, and Wikipedia biographies of celebrities for trivia.

- Each kind of text uses 35 to 51 experts per layer for 90% of its routing (reasoning 44, code 51, sci-fi 35, trivia 42).
- 233 experts, about 10 per layer, take 29% of the trivia routing but only 4.7% of the reasoning, code and sci-fi routing. Those are the celebrity-facts experts, and the prior starts them blocked.

The prior is the average of the reasoning, code and sci-fi profiles (`scripts/prior.py`). Trivia still works when you ask for it: those experts unlock as soon as the conversation wants them, it just costs a few batches.

### What it costs in quality

Perplexity (lower is better) on held-out text of each kind, 20 chunks of 512 tokens, for a share of the 5.2 GB of experts, updating the experts every 512 tokens with up to 128 swaps (a slower pace than serving, which updates every 2 tokens). "Frozen" keeps the experts the prior picks and never changes them; "unlocking" is the module.

| Experts allowed | Reasoning | Code | Sci-fi | Trivia |
|---|---|---|---|---|
| All 96 per layer | 2.456 | 3.234 | 8.92 | 6.19 |
| 75%, unlocking | 2.48 (+1.0%) | 3.34 (+3.1%) | 9.13 (+2.3%) | 6.50 (+5.0%) |
| 75%, frozen | 2.49 | 3.67 (+13%) | 9.57 | 7.71 (+25%) |
| 60%, unlocking | 2.51 | 3.47 | 9.29 | 6.97 |
| 50%, unlocking | 2.55 (+3.9%) | 3.72 (+15%) | 9.63 (+8%) | 7.64 |
| 50%, frozen | 2.65 | 5.50 (+70%) | 12.21 | 12.26 |
| 40%, unlocking | 2.66 | 4.02 | 10.57 | 8.62 |
| 40%, frozen | 2.82 | 6.95 | 14.78 | 15.65 |

I also cut the 10 experts per layer that reasoning, code and sci-fi use least out of the file itself (`scripts/prune96.py`, ranked by the most any of the three uses each expert). They carry 1.1 to 1.8% of those domains' routing and 4.2% of trivia's. The file went from 6.67 to 6.10 GB, and perplexity moved +0.5% on reasoning, +1.1% on sci-fi, +3.8% on code and +6.7% on trivia. That is not free, and the module already keeps those experts off the GPU without losing them, so I kept all 96.

Cutting experts for good (frozen) hurts code most, because code reaches for the widest set of experts. Letting them unlock keeps most of it: at three quarters of the experts, everything is within 5% and reasoning within 1%. Trivia loses the most, which is the point.

## Memory on an 8 GB card at 262,144 tokens

| What | GPU memory |
|---|---|
| Weights other than the experts | 925 MB |
| KV cache, q4_0 (8 full-attention passes, the rest sliding window) | 2,360 MB |
| Compute buffer at `-ub 2` | 100 MB |
| CUDA itself and headroom | about 900 MB |
| **Experts** | **what is left: 3.2 GB of 5.2 GB on an idle card (62%)** |

The batch size matters more than it looks. From 3 tokens a batch up, CUDA's flash attention turns the whole quantized KV cache into F16 first, so the compute buffer jumps from 100 MB to 1,134 MB at `-ub 8` and 1,596 MB at `-ub 32`. A batch of 32 reads a prompt 3.7x faster (167 against 45 tokens a second), but costs 1.5 GB of experts, so I use `-ub 2` and keep the experts. Going past the card is worse than either: at 3.65 GB the experts spilled into shared memory and it fell to 10 tokens a second.

Swaps are capped at 4 a batch. At 128 a batch, a tight budget kept trading experts back and forth and generated at 6.5 tokens a second; at 4 it was 15 to 20 with the same 0.7 GB.

## Build it

The patch is against llama.cpp tag `b12633` and only touches `llama.dll`, so on Windows you can drop the rebuilt DLL into the official CUDA release of the same tag.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout b12633
git apply ../inkling-moe/patch/llama.cpp-b12633-moe-relevance.patch
cmake -B build -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU=OFF -DLLAMA_CURL=OFF
cmake --build build --config Release --target llama
```

Or take `llama.dll` from the release and put it next to `llama-server.exe` from `llama-b12633-bin-win-cuda-12.4-x64.zip`.

## Run it

```sh
LLAMA_MOE_RELEVANCE_MIB=1 LLAMA_MOE_RELEVANCE_PRIOR=profile/prior.txt LLAMA_MOE_RELEVANCE_SWAPS=4 \
llama-server -m Inkling-2-Mini-UD-IQ2_XXS.96e.gguf -c 262144 -ub 2 -np 1 --jinja -fa on -lm mmap \
  -ctk q4_0 -ctv q4_0 -ngl 99 -t 4 --override-kv inkling2_loop.expert_used_count=int:6 \
  -ot '\.ffn_(up|down|gate|gate_up)_exps\.weight=CPU' --no-op-offload --moe-cache-mib 3200
```

`-ot` keeps only the expert weights in RAM (their small scales stay on the GPU), and `--moe-cache-mib` is the GPU budget for experts: your free video memory minus about 4.3 GB at this context. It needs about 6.3 GB of RAM for the experts.

## Also in the patch

- **A fix for looped layers.** Inkling runs layers 6 to 17 three times. When llama.cpp copied host experts to the GPU for a big batch, it copied only the experts the first pass picked, so the later passes read uninitialized memory and perplexity came out as NaN. Experts read by more than one matmul are now copied whole.
- **The MoE cache dedupes looped layers.** Before, each pass of a looped layer got its own cache entries for the same weights, so the cache held half as many distinct experts. Deduped, 5,187 MiB of host experts instead of 10,532, and twice the hit rate at the same size.
- `LLAMA_MOE_CACHE_LOG_EVERY` logs the cache hit rate every N lookups.

## Files

- `patch/llama.cpp-b12633-moe-relevance.patch`: everything, against `b12633`
- `src/`: the module on its own, to read
- `profile/`: the four routing profiles and the prior
- `scripts/`: `serve.sh`, `bench.sh` (speed), `ppl.sh` (quality), `ask.py`, `prior.py`

I use it in Starteammate Desktop, which picks this mode for Inkling 2 Mini when the whole model and its context do not fit on the GPU.
