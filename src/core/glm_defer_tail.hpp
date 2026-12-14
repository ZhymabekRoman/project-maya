// src/core/glm_defer_tail.hpp - MAYA_GLM_DEFER_TAIL's host side (tail deferral, after KTransformers' expert deferral).
//
// A route whose request carries defer_from > 0 (fast_layers asked for it: a MoE layer of the lone-token decode that is
// not its part's last) has its CPU-lane experts split by routing weight: those ranking defer_from or later among the
// route's k experts (gf::defer_tail_mask) are the light "tail".  The service thread answers the heavy ones into the
// usual CpuAnswer first - the device waits for that one before its down combine, as for the whole set - and then the
// tail into the deferred CpuAnswer, which the device adds to the residual streams after the NEXT layer's mixer
// (gf::moe_defer_wait_streams).  The deferred answer is published for every such route, with pad[0] = 0 when the route
// deferred nothing, so the device's deferred wait never waits for an answer that is not coming.
//
// With nothing deferred the heavy call is the very call the lane makes without tail deferral (the same experts in the
// same order): the same bits.
#pragma once

#include "maya/kernels/glm_fast.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace maya::core::glmfast {

/// A route's CPU-lane experts, split into the heavy ones (answered now) and the light tail (answered one layer late),
/// each list in route order.
struct TailSplit {
    const uint8_t* nb[8];
    float nw[8];
    int nn = 0;
    const uint8_t* lb[8];
    float lw[8];
    int nl = 0;
};

/// The split of the CPU-lane experts `cm` (entries 0..k-1 of the route: their RAM-tier blobs src[i], weights w[i]).
inline TailSplit tail_split(const unsigned long long* src, const float* w, unsigned int cm, int k, int defer_from) {
    TailSplit t;
    k = std::min(k, 8);
    const unsigned int tm = maya::kernels::glmf::defer_tail_mask(w, cm, k, defer_from);
    for (int i = 0; i < k; ++i) {
        if (!((cm >> i) & 1u)) continue;
        if ((tm >> i) & 1u) {
            t.lb[t.nl] = (const uint8_t*) src[i];
            t.lw[t.nl++] = w[i];
        } else {
            t.nb[t.nn] = (const uint8_t*) src[i];
            t.nw[t.nn++] = w[i];
        }
    }
    return t;
}

/// The deferred slot answered empty for route `seq` (a route that asked for deferral but whose path does not split).
inline void tail_answer_empty(maya::kernels::glmf::CpuAnswer* da, unsigned int seq) {
    da->pad[0] = 0u;
    std::atomic_thread_fence(std::memory_order_release);
    da->seq = seq;
}

/// Route `seq`'s two answers: compute(n, blobs, weights, out) writes the weighted sum of n experts into out (the lane's
/// fast_cpu_experts).  The heavy part into ans (published first), then the tail into da (pad[0] = its count).
template <class Compute>
inline void tail_answer(maya::kernels::glmf::CpuAnswer* ans, maya::kernels::glmf::CpuAnswer* da,
                        unsigned int seq, int n_embd, const TailSplit& t, Compute&& compute) {
    if (t.nl == 0) tail_answer_empty(da, seq);   // nothing deferred: the deferred slot answers at once
    if (t.nn > 0) compute(t.nn, t.nb, t.nw, ans->part);
    else std::fill_n(ans->part, n_embd, 0.0f);
    std::atomic_thread_fence(std::memory_order_release);
    ans->seq = seq;
    if (t.nl > 0) {   // the light ones, while the device runs the next layer's mixer
        compute(t.nl, t.lb, t.lw, da->part);
        da->pad[0] = (unsigned int) t.nl;
        std::atomic_thread_fence(std::memory_order_release);
        da->seq = seq;
    }
}

}  // namespace maya::core::glmfast
