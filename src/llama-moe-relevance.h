#pragma once

#include "ggml-backend.h"

#include <memory>

struct llama_model;
class llama_moe_cache;

// restricts each MoE layer to an allowed set of experts that fits a memory budget, and unlocks the experts
// that the routing keeps asking for while blocked, so the allowed set follows the conversation
// configured with LLAMA_MOE_RELEVANCE_* environment variables, see llama-moe-relevance.cpp
class llama_moe_relevance {
public:
    // with a MoE cache, the allowed experts are pinned in its slots and the budget is the size of the cache
    static std::unique_ptr<llama_moe_relevance> from_env(const llama_model & model, bool no_alloc, llama_moe_cache * cache);
    ~llama_moe_relevance();

    // adds the demand of the blocked experts as a graph output and returns the selection with the blocked experts masked
    // experts is the first expert tensor of the layer, selection and probs are [n_expert, n_tokens]
    ggml_tensor * build(ggml_context * ctx, ggml_cgraph * gf, const ggml_tensor * experts, ggml_tensor * selection, ggml_tensor * probs, int64_t n_expert_used) const;

    // a new graph is being built
    void graph_reset() const;

    // after a ubatch of n_tokens is computed: reads the demand, then unlocks and locks experts
    void update(int64_t n_tokens);

    struct impl;

private:
    explicit llama_moe_relevance(std::unique_ptr<impl> pimpl);
    std::unique_ptr<impl> pimpl;
};
