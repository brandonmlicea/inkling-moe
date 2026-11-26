#include "llama-moe-relevance.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// LLAMA_MOE_RELEVANCE_MIB        budget of the allowed experts; 0 or unset: no mask, only statistics
//                                with --moe-cache-mib the allowed experts are pinned in the MoE cache, whose size is then the budget
// LLAMA_MOE_RELEVANCE_PRIOR      per layer and expert relevance, one line of n_expert numbers per MoE layer, from a profile
// LLAMA_MOE_RELEVANCE_STATS      file to write the demand of every expert to when the context is freed, for profiles
// LLAMA_MOE_RELEVANCE_START      share of the budget filled from the prior at the start, the rest is unlocked by demand (default 0.5)
// LLAMA_MOE_RELEVANCE_HALF_LIFE  tokens over which the demand of an expert halves (default 512)
// LLAMA_MOE_RELEVANCE_SWAPS      experts unlocked at most per ubatch (default 32)
// LLAMA_MOE_RELEVANCE_LOG        1 to log the unlocks

static constexpr float blocked_logit = -1e9f;
static constexpr float hysteresis    = 1.25f;

static double env_f(const char * name, double def) {
    const char * v = getenv(name);
    return v != nullptr && *v != '\0' ? atof(v) : def;
}

static std::string env_s(const char * name) {
    const char * v = getenv(name);
    return v != nullptr ? v : "";
}

struct llama_moe_relevance::impl {
    struct layer {
        const ggml_tensor * key;
        int32_t il;
        int32_t group;
        int32_t floor;
        double  bytes;
        ggml_tensor * mask = nullptr;
        std::vector<float>   ema;
        std::vector<double>  total;
        std::vector<float>   batch;
        std::vector<float>   mask_host;
        std::vector<uint8_t> allowed;
        std::vector<int32_t> slot;          // slot of each allowed expert in the MoE cache, if pinned
        int32_t n_allowed = 0;
        bool    dirty = false;
        mutable std::vector<ggml_tensor *> demand;
    };

    struct group {
        std::vector<int32_t> layers;
        double cap  = 0.0;
        double used = 0.0;
        int32_t cache_group = -1;
        std::vector<int32_t> free_slots;
    };

    llama_moe_cache * cache = nullptr; // not null if the allowed experts are pinned in it

    int32_t n_expert = 0;
    double  budget   = 0.0;
    double  half_life;
    int32_t swaps;
    bool    log;
    std::string stats_path;
    std::vector<layer> layers;
    std::vector<group> groups;
    std::unordered_map<const ggml_tensor *, int32_t> by_key;
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;
    int64_t tokens = 0;
    int64_t unlocks = 0;

    ~impl() {
        if (!stats_path.empty()) {
            if (FILE * f = fopen(stats_path.c_str(), "w")) {
                fprintf(f, "%zu %d %lld\n", layers.size(), n_expert, (long long) tokens);
                for (const layer & l : layers) {
                    for (int32_t e = 0; e < n_expert; ++e) {
                        fprintf(f, e ? " %.6g" : "%.6g", l.total[e]);
                    }
                    fprintf(f, "\n");
                }
                fclose(f);
            }
        }
        for (ggml_backend_buffer_t b : bufs) {
            ggml_backend_buffer_free(b);
        }
        for (ggml_context * c : ctxs) {
            ggml_free(c);
        }
        if (log) {
            LLAMA_LOG_INFO("llama_moe_relevance: %lld tokens, %lld experts unlocked\n", (long long) tokens, (long long) unlocks);
        }
    }

    double density(const layer & l, int32_t e) const {
        return l.ema[e]/l.bytes;
    }

    void set(layer & l, int32_t e, bool on) {
        if ((bool) l.allowed[e] == on) {
            return;
        }
        l.allowed[e]   = on;
        l.mask_host[e] = on ? 0.0f : blocked_logit;
        l.n_allowed   += on ? 1 : -1;
        groups[l.group].used += on ? l.bytes : -l.bytes;
        l.dirty = true;
        if (cache != nullptr) {
            std::vector<int32_t> & free = groups[l.group].free_slots;
            if (on) {
                l.slot[e] = free.back();
                free.pop_back();
            } else {
                free.push_back(l.slot[e]);
                l.slot[e] = -1;
            }
            cache->pin(l.key, e, l.slot[e]);
        }
    }

    void fill(double share) {
        for (layer & l : layers) {
            std::vector<int32_t> order(n_expert);
            for (int32_t e = 0; e < n_expert; ++e) {
                order[e] = e;
            }
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return l.ema[a] > l.ema[b]; });
            for (int32_t i = 0; i < l.floor; ++i) {
                set(l, order[i], true);
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            std::vector<std::pair<int32_t, int32_t>> order;
            for (int32_t il : groups[ig].layers) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (!layers[il].allowed[e]) {
                        order.push_back({ il, e });
                    }
                }
            }
            std::sort(order.begin(), order.end(), [&](auto a, auto b) { return density(layers[a.first], a.second) > density(layers[b.first], b.second); });
            for (const auto & [il, e] : order) {
                if (groups[ig].used + layers[il].bytes > groups[ig].cap*share) {
                    break;
                }
                set(layers[il], e, true);
            }
        }
    }

    void rebalance() {
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            std::vector<std::pair<int32_t, int32_t>> wanted;
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (!layers[il].allowed[e] && layers[il].ema[e] > 0.0f) {
                        wanted.push_back({ il, e });
                    }
                }
            }
            std::sort(wanted.begin(), wanted.end(), [&](auto a, auto b) { return density(layers[a.first], a.second) > density(layers[b.first], b.second); });
            int32_t done = 0;
            for (const auto & [il, e] : wanted) {
                if (done >= swaps) {
                    break;
                }
                layer & l = layers[il];
                if (g.used + l.bytes > g.cap) {
                    int32_t vl = -1;
                    int32_t ve = -1;
                    for (int32_t jl : g.layers) {
                        const layer & c = layers[jl];
                        if (c.n_allowed <= c.floor) {
                            continue;
                        }
                        for (int32_t f = 0; f < n_expert; ++f) {
                            if (c.allowed[f] && (vl < 0 || density(c, f) < density(layers[vl], ve))) {
                                vl = jl;
                                ve = f;
                            }
                        }
                    }
                    if (vl < 0 || density(l, e) <= hysteresis*density(layers[vl], ve)) {
                        break;
                    }
                    set(layers[vl], ve, false);
                    if (g.used + l.bytes > g.cap) {
                        continue;
                    }
                }
                set(l, e, true);
                unlocks++;
                done++;
                if (log) {
                    LLAMA_LOG_INFO("llama_moe_relevance: unlocked expert %d of layer %d at token %lld (%d allowed)\n", e, l.il, (long long) tokens, l.n_allowed);
                }
            }
        }
        for (layer & l : layers) {
            if (l.dirty && l.mask != nullptr) {
                ggml_backend_tensor_set(l.mask, l.mask_host.data(), 0, n_expert*sizeof(float));
                l.dirty = false;
            }
        }
        if (cache != nullptr) {
            cache->pin_flush();
        }
    }
};

static std::vector<ggml_tensor *> layer_experts(const llama_layer & l) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { l.ffn_gate_up_exps, l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || a[i]->ne[0] != b[i]->ne[0] || a[i]->ne[1] != b[i]->ne[1]) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<llama_moe_relevance> llama_moe_relevance::from_env(const llama_model & model, bool no_alloc, llama_moe_cache * cache) {
    const double mib = env_f("LLAMA_MOE_RELEVANCE_MIB", 0.0);
    const std::string stats = env_s("LLAMA_MOE_RELEVANCE_STATS");
    if ((mib <= 0.0 && stats.empty()) || model.hparams.n_expert == 0) {
        return nullptr;
    }
    auto p = std::make_unique<impl>();
    p->n_expert   = (int32_t) model.hparams.n_expert;
    p->budget     = mib*1024.0*1024.0;
    p->half_life  = std::max(1.0, env_f("LLAMA_MOE_RELEVANCE_HALF_LIFE", 512.0));
    p->swaps      = (int32_t) env_f("LLAMA_MOE_RELEVANCE_SWAPS", 32.0);
    p->log        = env_f("LLAMA_MOE_RELEVANCE_LOG", 0.0) > 0.0;
    p->stats_path = stats;

    std::vector<std::vector<ggml_tensor *>> group_ref;
    double total_bytes = 0.0;
    std::vector<double> group_bytes;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto experts = layer_experts(model.layers[il]);
        if (experts.empty() || p->by_key.count(experts[0])) {
            continue;
        }
        impl::layer l;
        l.key   = experts[0];
        l.il    = (int32_t) il;
        l.floor = std::min<int32_t>(p->n_expert, (int32_t) model.hparams.n_expert_used(il) + 2);
        l.bytes = 0.0;
        for (const ggml_tensor * t : experts) {
            l.bytes += (double) ggml_nbytes(t)/t->ne[2];
        }
        auto it = std::find_if(group_ref.begin(), group_ref.end(), [&](const auto & ref) { return same_layout(ref, experts); });
        if (it == group_ref.end()) {
            group_ref.push_back(experts);
            group_bytes.push_back(0.0);
            p->groups.emplace_back();
            it = group_ref.end() - 1;
        }
        l.group = (int32_t) (it - group_ref.begin());
        group_bytes[l.group] += l.bytes*p->n_expert;
        total_bytes += l.bytes*p->n_expert;
        p->groups[l.group].layers.push_back((int32_t) p->layers.size());
        for (const ggml_tensor * t : experts) {
            p->by_key[t] = (int32_t) p->layers.size();
        }
        l.ema.assign(p->n_expert, 0.0f);
        l.total.assign(p->n_expert, 0.0);
        l.batch.assign(p->n_expert, 0.0f);
        l.mask_host.assign(p->n_expert, blocked_logit);
        l.allowed.assign(p->n_expert, 0);
        p->layers.push_back(std::move(l));
    }

    std::vector<std::vector<float>> prior(p->layers.size(), std::vector<float>(p->n_expert, 1.0f));
    if (const std::string path = env_s("LLAMA_MOE_RELEVANCE_PRIOR"); !path.empty()) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("failed to open the MoE relevance prior " + path);
        }
        for (auto & row : prior) {
            for (float & v : row) {
                if (!(in >> v)) {
                    throw std::runtime_error("the MoE relevance prior " + path + " has fewer values than the model has experts");
                }
            }
        }
    }
    for (size_t i = 0; i < p->layers.size(); ++i) {
        impl::layer & l = p->layers[i];
        double sum = 0.0;
        for (float v : prior[i]) {
            sum += std::max(0.0f, v);
        }
        const double used = model.hparams.n_expert_used(l.il);
        for (int32_t e = 0; e < p->n_expert; ++e) {
            l.ema[e] = (float) (sum > 0.0 ? std::max(0.0f, prior[i][e])/sum*used*p->half_life : 0.0);
        }
    }

    if (p->budget > 0.0) {
        for (size_t ig = 0; ig < p->groups.size(); ++ig) {
            p->groups[ig].cap = p->budget*group_bytes[ig]/total_bytes;
        }

        // pinned: each group of layers gets the slots of the cache group that holds its experts
        bool pinned = cache != nullptr && !no_alloc;
        std::vector<int32_t> n_slots(p->groups.size(), -1);
        for (const impl::layer & l : p->layers) {
            int32_t cg = -1;
            const int32_t n = pinned ? cache->pinned_slots(l.key, &cg) : 0;
            impl::group & g = p->groups[l.group];
            pinned = pinned && n > 0 && (g.cache_group < 0 || g.cache_group == cg);
            g.cache_group = cg;
            n_slots[l.group] = n;
        }
        if (pinned) {
            p->cache = cache;
            p->budget = 0.0;
            for (size_t ig = 0; ig < p->groups.size(); ++ig) {
                impl::group & g = p->groups[ig];
                const impl::layer & first = p->layers[g.layers[0]];
                int32_t floors = 0;
                for (int32_t il : g.layers) {
                    floors += p->layers[il].floor;
                }
                if (floors > n_slots[ig]) {
                    throw std::runtime_error("the MoE cache is too small for the experts the relevance module keeps in every layer");
                }
                g.cap = (n_slots[ig] + 0.5)*first.bytes;
                p->budget += n_slots[ig]*first.bytes;
                for (int32_t s = n_slots[ig] - 1; s >= 0; --s) {
                    g.free_slots.push_back(s);
                }
            }
            for (impl::layer & l : p->layers) {
                l.slot.assign(p->n_expert, -1);
            }
        }
        std::map<ggml_backend_buffer_type_t, std::vector<impl::layer *>> by_buft;
        for (impl::layer & l : p->layers) {
            by_buft[ggml_backend_dev_buffer_type(model.dev_layer(l.il))].push_back(&l);
        }
        for (auto & [buft, ls] : by_buft) {
            ggml_init_params params = { ls.size()*ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(params);
            p->ctxs.push_back(ctx);
            for (impl::layer * l : ls) {
                l->mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, p->n_expert);
                ggml_format_name(l->mask, "moe_relevance.mask-%d", l->il);
            }
            if (!no_alloc) {
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                if (buf == nullptr) {
                    throw std::runtime_error("failed to allocate the MoE relevance masks");
                }
                p->bufs.push_back(buf);
            }
        }
        p->fill(std::clamp(env_f("LLAMA_MOE_RELEVANCE_START", 0.5), 0.0, 1.0));
        if (!no_alloc) {
            for (impl::layer & l : p->layers) {
                ggml_backend_tensor_set(l.mask, l.mask_host.data(), 0, p->n_expert*sizeof(float));
                l.dirty = false;
            }
            if (p->cache != nullptr) {
                p->cache->pin_flush();
            }
        }
        double allowed = 0.0;
        for (const auto & g : p->groups) {
            allowed += g.used;
        }
        LLAMA_LOG_INFO("%s: %zu MoE layers in %zu groups, %.2f MiB budget%s, %.2f MiB of experts allowed at the start\n", __func__,
            p->layers.size(), p->groups.size(), p->budget/1024.0/1024.0, p->cache != nullptr ? " pinned in the MoE cache" : "", allowed/1024.0/1024.0);
    }
    return std::unique_ptr<llama_moe_relevance>(new llama_moe_relevance(std::move(p)));
}

llama_moe_relevance::llama_moe_relevance(std::unique_ptr<impl> pimpl) : pimpl(std::move(pimpl)) {}

llama_moe_relevance::~llama_moe_relevance() = default;

ggml_tensor * llama_moe_relevance::build(ggml_context * ctx, ggml_cgraph * gf, const ggml_tensor * experts, ggml_tensor * selection, ggml_tensor * probs, int64_t n_expert_used) const {
    const auto it = pimpl->by_key.find(experts);
    if (it == pimpl->by_key.end() || selection->ne[0] != pimpl->n_expert) {
        return selection;
    }
    const impl::layer & l = pimpl->layers[it->second];
    const int64_t n_expert = selection->ne[0];
    const int64_t n_tokens = selection->ne[1];

    ggml_tensor * top  = ggml_argsort_top_k(ctx, selection, n_expert_used);
    ggml_tensor * vals = ggml_get_rows(ctx, ggml_reshape_3d(ctx, selection, 1, n_expert, n_tokens), top);
    ggml_tensor * kth  = ggml_cont(ctx, ggml_view_2d(ctx, vals, 1, n_tokens, vals->nb[2], (n_expert_used - 1)*vals->nb[1]));
    ggml_tensor * hit  = ggml_step(ctx, ggml_sub(ctx, selection, ggml_scale_bias(ctx, kth, 1.0f, -1e-6f)));
    ggml_tensor * want = ggml_mul(ctx, hit, probs);
    ggml_tensor * demand = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, want)));
    ggml_set_name(demand, "moe_relevance.demand");
    ggml_set_output(demand);
    ggml_build_forward_expand(gf, demand);
    l.demand.push_back(demand);

    return l.mask != nullptr ? ggml_add(ctx, selection, l.mask) : selection;
}

void llama_moe_relevance::graph_reset() const {
    for (const impl::layer & l : pimpl->layers) {
        l.demand.clear();
    }
}

void llama_moe_relevance::update(int64_t n_tokens) {
    impl & p = *pimpl;
    const float decay = (float) std::exp2(-(double) n_tokens/p.half_life);
    for (impl::layer & l : p.layers) {
        std::fill(l.batch.begin(), l.batch.end(), 0.0f);
        std::vector<float> part(p.n_expert);
        for (ggml_tensor * d : l.demand) {
            if (d->buffer == nullptr || ggml_nelements(d) != p.n_expert) {
                continue;
            }
            ggml_backend_tensor_get(d, part.data(), 0, p.n_expert*sizeof(float));
            for (int32_t e = 0; e < p.n_expert; ++e) {
                l.batch[e] += part[e];
            }
        }
        for (int32_t e = 0; e < p.n_expert; ++e) {
            l.ema[e]    = l.ema[e]*decay + l.batch[e];
            l.total[e] += l.batch[e];
        }
    }
    p.tokens += n_tokens;
    if (p.budget > 0.0) {
        p.rebalance();
    }
}
