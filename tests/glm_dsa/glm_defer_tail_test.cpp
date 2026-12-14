// tests/glm_dsa/glm_defer_tail_test.cpp - MAYA_GLM_DEFER_TAIL's host side, on the CPU (no device).
//
//   1. gf::defer_tail_mask: which CPU-lane experts are the light tail - weight rank >= defer_from among all k entries
//      (ties by entry order), only entries of the CPU mask, nothing for defer_from <= 0 or >= k;
//   2. glmfast::tail_split: the heavy and light lists keep route order, and nothing deferred gives the very list the
//      lane takes without tail deferral (so the same call and bits);
//   3. on real experts (Maya-M's IQ2_S gate/up, IQ3_XXS down at 6144 x 2048, ggml-cpu's rows): heavy + tail == the
//      whole CPU part within float summation order, and the residual streams after the deferred add equal the streams
//      the whole answer would have written (R[j] += post[j] * part is linear in the part);
//   4. the protocol between the service thread (tail_answer / tail_answer_empty) and the device's two waits, played
//      by two host threads over many layers and tokens with random routes: every wait is answered (no hang), the
//      deferred wait of a route that deferred nothing adds nothing, and the sums arrive where they belong.
#include "glm_defer_tail.hpp"

#include "maya/kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace gf = maya::kernels::glmf;
namespace gfm = maya::core::glmfast;
namespace kc = maya::kernels::cpu;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void fill(ggml_type t, uint8_t* p, size_t bytes, std::mt19937& rng) {
    for (size_t i = 0; i < bytes; ++i) p[i] = (uint8_t) rng();
    const size_t bb = ggml_type_size(t);
    for (size_t b = 0; b + bb <= bytes; b += bb) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(0.002f + 0.002f * (float) (rng() % 100) / 100.0f);
        std::memcpy(p + b, &h, 2);
    }
}

double max_rel(const float* a, const float* b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) num = std::max(num, (double) std::fabs(a[i] - b[i])), den = std::max(den, (double) std::fabs(b[i]));
    return den > 0 ? num / den : num;
}

void test_mask() {
    std::printf("defer_tail_mask\n");
    const float w[8] = {0.30f, 0.05f, 0.20f, 0.10f, 0.02f, 0.15f, 0.08f, 0.10f};
    // ranks: 0 -> 0, 2 -> 1, 5 -> 2, 3 -> 3, 7 -> 4 (tie with 3, later entry), 6 -> 5, 1 -> 6, 4 -> 7
    check(gf::defer_tail_mask(w, 0xffu, 8, 6) == ((1u << 1) | (1u << 4)), "defer_from 6: the two lightest (ranks 6, 7)");
    check(gf::defer_tail_mask(w, 0xffu, 8, 4) == ((1u << 7) | (1u << 6) | (1u << 1) | (1u << 4)),
          "defer_from 4: ranks 4..7, a tie ranked by entry order (entry 3 heavy, entry 7 light)");
    check(gf::defer_tail_mask(w, (1u << 0) | (1u << 4), 8, 4) == (1u << 4), "only CPU-lane entries are deferred");
    check(gf::defer_tail_mask(w, 0xffu, 8, 0) == 0u && gf::defer_tail_mask(w, 0xffu, 8, 8) == 0u &&
              gf::defer_tail_mask(w, 0xffu, 8, -1) == 0u,
          "defer_from 0, >= k or negative: nothing");
    check(gf::defer_tail_mask(w, 0x0fu, 4, 2) == ((1u << 1) | (1u << 3)), "k = 4: ranks among the first 4 entries");
    check(gf::defer_tail_mask(w, 0u, 8, 1) == 0u, "no CPU-lane experts: nothing");
}

void test_split() {
    std::printf("tail_split\n");
    const float w[8] = {0.30f, 0.05f, 0.20f, 0.10f, 0.02f, 0.15f, 0.08f, 0.10f};
    unsigned long long src[8];
    for (int i = 0; i < 8; ++i) src[i] = 0x1000ull * (unsigned long long) (i + 1);
    const unsigned int cm = (1u << 1) | (1u << 2) | (1u << 4) | (1u << 6);
    const gfm::TailSplit t = gfm::tail_split(src, w, cm, 8, 5);   // ranks: 1 -> 6, 2 -> 1, 4 -> 7, 6 -> 5
    check(t.nn == 1 && t.nl == 3, "heavy 1, light 3");
    check(t.nb[0] == (const uint8_t*) src[2] && t.nw[0] == w[2], "the heavy list: entry 2");
    check(t.lb[0] == (const uint8_t*) src[1] && t.lb[1] == (const uint8_t*) src[4] && t.lb[2] == (const uint8_t*) src[6] &&
              t.lw[0] == w[1] && t.lw[1] == w[4] && t.lw[2] == w[6],
          "the light list keeps route order (1, 4, 6)");
    const gfm::TailSplit n = gfm::tail_split(src, w, cm, 8, 7);   // only rank 7 (entry 4)
    const gfm::TailSplit z = gfm::tail_split(src, w, (1u << 0) | (1u << 2), 8, 6);   // heavy entries only: none deferred
    bool same = z.nl == 0 && z.nn == 2 && z.nb[0] == (const uint8_t*) src[0] && z.nb[1] == (const uint8_t*) src[2];
    check(n.nl == 1 && n.lb[0] == (const uint8_t*) src[4] && n.nn == 3, "defer_from 7: the lightest only");
    check(same, "nothing deferred: the heavy list is the lane's whole list, in its order");
}

// the weighted sum of n experts as the lane computes it (ggml-cpu's rows, one expert after the other)
struct Lane {
    kc::NativeFmt f;
    int E, FF;
    float lim;
    std::vector<uint8_t> act, hq;
    std::vector<float> ff, dn;
    void run(int n, const uint8_t* const* blob, const float* w, float* out) {
        std::fill_n(out, E, 0.0f);
        for (int i = 0; i < n; ++i) {
            const void* a[1] = {act.data()};
            float* o[1] = {ff.data()};
            kc::native_gu_rows_split(f, blob[i], blob[i] + f.up_off, a, 1, o, 0, FF, lim);
            kc::native_quant_h(f, ff.data(), hq.data());
            const void* hh[1] = {hq.data()};
            float* d[1] = {dn.data()};
            kc::native_down_rows_split(f, blob[i] + f.down_off, hh, 1, d, 0, E);
            for (int r = 0; r < E; ++r) out[r] += w[i] * dn[(size_t) r];
        }
    }
};

void test_experts() {
    std::printf("real experts (IQ2_S gate/up, IQ3_XXS down, 6144 x 2048)\n");
    if (!kc::native_experts_available()) {
        std::printf("  (no ggml-cpu in this build: skipped)\n");
        return;
    }
    std::mt19937 rng(5309);
    const int E = 6144, FF = 2048, K = 8, HC = 4;
    const ggml_type gu = GGML_TYPE_IQ2_S, dn = GGML_TYPE_IQ3_XXS;
    Lane L;
    std::string why;
    if (!kc::native_fmt(gu, dn, E, FF, L.f, why)) {
        check(false, "native_fmt: " + why);
        return;
    }
    L.E = E, L.FF = FF, L.lim = std::numeric_limits<float>::infinity();
    L.act.assign(kc::kNativeActBytes, 0);
    L.hq.assign(kc::kNativeHBytes, 0);
    L.ff.assign((size_t) FF, 0.0f);
    L.dn.assign((size_t) E, 0.0f);
    std::vector<std::vector<uint8_t>> blob((size_t) K, std::vector<uint8_t>(L.f.bytes));
    unsigned long long src[K];
    for (int i = 0; i < K; ++i) {
        fill(gu, blob[(size_t) i].data(), 2 * L.f.up_off, rng);
        fill(dn, blob[(size_t) i].data() + L.f.down_off, L.f.bytes - L.f.down_off, rng);
        src[i] = (unsigned long long) blob[(size_t) i].data();
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) E);
    for (auto& v : x) v = nd(rng);
    kc::native_quant_act(L.f, x.data(), L.act.data());
    const float w[K] = {0.24f, 0.04f, 0.18f, 0.11f, 0.03f, 0.16f, 0.07f, 0.17f};
    const unsigned int cm = 0xf6u;   // entries 1, 2, 4, 5, 6, 7 on the CPU lane (0 and 3 in VRAM)
    // the lane without tail deferral: every CPU-lane entry, in route order
    const uint8_t* ab[K];
    float aw[K];
    int an = 0;
    for (int i = 0; i < K; ++i)
        if ((cm >> i) & 1u) ab[an] = (const uint8_t*) src[i], aw[an++] = w[i];
    std::vector<float> whole((size_t) E);
    L.run(an, ab, aw, whole.data());
    auto compute = [&](int n, const uint8_t* const* b, const float* ww, float* out) { L.run(n, b, ww, out); };
    for (int from : {7, 6, 4, 1}) {
        gf::CpuAnswer* ans = new gf::CpuAnswer();
        gf::CpuAnswer* da = new gf::CpuAnswer();
        const gfm::TailSplit t = gfm::tail_split(src, w, cm, K, from);
        gfm::tail_answer(ans, da, 77u, E, t, compute);
        std::vector<float> sum((size_t) E);
        for (int e = 0; e < E; ++e) sum[(size_t) e] = ans->part[e] + (da->pad[0] > 0 ? da->part[e] : 0.0f);
        char b[64];
        std::snprintf(b, sizeof b, "%.1e", max_rel(sum.data(), whole.data(), E));
        check(ans->seq == 77u && da->seq == 77u && (int) da->pad[0] == t.nl,
              "defer_from " + std::to_string(from) + ": both answers published, " + std::to_string(t.nl) + " deferred");
        check(max_rel(sum.data(), whole.data(), E) < 1e-5, "defer_from " + std::to_string(from) +
                                                               ": heavy + tail vs the whole CPU part: " + b + " < 1e-5");
        // the streams: the FFN write with the heavy part, then the deferred add, against the write with the whole part
        std::vector<float> post(HC), R0((size_t) HC * E), Rw((size_t) HC * E), Rt((size_t) HC * E), gpu((size_t) E);
        for (auto& v : post) v = 0.5f + 0.25f * nd(rng);
        for (auto& v : R0) v = nd(rng);
        for (auto& v : gpu) v = 0.1f * nd(rng);
        for (int j = 0; j < HC; ++j)
            for (int e = 0; e < E; ++e) {
                const size_t o = (size_t) j * E + (size_t) e;
                Rw[o] = R0[o] + post[(size_t) j] * (gpu[(size_t) e] + whole[(size_t) e]);
                Rt[o] = R0[o] + post[(size_t) j] * (gpu[(size_t) e] + ans->part[e]);
                if (da->pad[0] > 0) Rt[o] += post[(size_t) j] * da->part[e];
            }
        std::snprintf(b, sizeof b, "%.1e", max_rel(Rt.data(), Rw.data(), HC * E));
        check(max_rel(Rt.data(), Rw.data(), HC * E) < 1e-5,
              "defer_from " + std::to_string(from) + ": streams after the deferred add vs the whole write: " + b);
        delete ans;
        delete da;
    }
    // nothing deferred (all CPU entries heavy): the heavy call is the whole call - the same bits
    {
        gf::CpuAnswer* ans = new gf::CpuAnswer();
        gf::CpuAnswer* da = new gf::CpuAnswer();
        const unsigned int heavy = (1u << 2) | (1u << 7);   // ranks 1 and 2
        const gfm::TailSplit t = gfm::tail_split(src, w, heavy, K, 4);
        gfm::tail_answer(ans, da, 9u, E, t, compute);
        std::vector<float> ref((size_t) E);
        const uint8_t* hb[2] = {(const uint8_t*) src[2], (const uint8_t*) src[7]};
        const float hw[2] = {w[2], w[7]};
        L.run(2, hb, hw, ref.data());
        check(t.nl == 0 && da->seq == 9u && da->pad[0] == 0u && std::memcmp(ans->part, ref.data(), (size_t) E * 4) == 0,
              "nothing deferred: the deferred slot answers empty, the heavy answer is the plain lane's bit for bit");
        delete ans;
        delete da;
    }
}

// the device's two waits and the service thread, on two host threads
void test_protocol() {
    std::printf("protocol: service thread vs the device's waits (two threads, random routes)\n");
    const int E = 16, K = 8, LAYERS = 40, TOKENS = 200;
    gf::CpuAnswer* ans = new gf::CpuAnswer();
    gf::CpuAnswer* da = new gf::CpuAnswer();
    struct Req {
        std::atomic<unsigned int> seq{0};
        unsigned int cpu_mask = 0;
        int defer_from = 0;
        float w[8];
        unsigned long long src[8];
    };
    std::vector<Req> ring(64);
    std::atomic<bool> stop{false};
    // an expert's "output": the constant (id + 1) in every element, so a sum says which experts arrived
    auto compute = [&](int n, const uint8_t* const* b, const float* w, float* out) {
        for (int e = 0; e < E; ++e) {
            float s = 0.0f;
            for (int i = 0; i < n; ++i) s += w[i] * (float) (uintptr_t) b[i];
            out[e] = s;
        }
    };
    std::thread svc([&] {
        unsigned int next = 1;
        while (!stop.load()) {
            Req& r = ring[next & 63u];
            if (r.seq.load(std::memory_order_acquire) != next) continue;
            if (r.cpu_mask != 0u) {   // (as the service thread: a route without CPU-lane experts is not answered)
                if (r.defer_from > 0) {
                    const gfm::TailSplit t = gfm::tail_split(r.src, r.w, r.cpu_mask, K, r.defer_from);
                    gfm::tail_answer(ans, da, next, E, t, compute);
                } else {
                    const gfm::TailSplit t = gfm::tail_split(r.src, r.w, r.cpu_mask, K, 0);
                    compute(t.nn, t.nb, t.nw, ans->part);
                    std::atomic_thread_fence(std::memory_order_release);
                    ans->seq = next;
                }
            }
            ++next;
        }
    });
    std::mt19937 rng(42);
    unsigned int seq = 0, cpu_seq = 0;
    bool ok = true, hang = false;
    long deferred_n = 0, routes = 0;
    const auto spin = [&](const gf::CpuAnswer* a, unsigned int need) {
        const auto t0 = std::chrono::steady_clock::now();
        while (a->seq != need)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    };
    for (int tok = 0; tok < TOKENS && !hang; ++tok) {
        const int from = tok % 3 == 0 ? 0 : 2 + tok % 5;   // some tokens without deferral, others from rank 2..6
        double pend = 0.0;                                   // the previous route's expected deferred sum
        bool prev_tail = false;
        for (int il = 0; il < LAYERS && !hang; ++il) {
            const bool tail = from > 0 && il + 1 < LAYERS;   // a part's last layer never defers
            // the deferred wait (after the mixer of layer il), for the previous layer's route
            if (prev_tail && cpu_seq != 0u) {
                if (!spin(da, cpu_seq)) { hang = true; break; }
                const float got = da->pad[0] > 0 ? da->part[0] : 0.0f;
                ok = ok && std::fabs(got - pend) < 1e-3 * std::max(1.0, std::fabs(pend)) && (da->pad[0] > 0) == (pend != 0.0);
            }
            // the route
            Req& r = ring[(seq + 1) & 63u];
            float ws = 0.0f;
            for (int i = 0; i < K; ++i) r.w[i] = 0.01f + (float) (rng() % 1000) / 1000.0f, ws += r.w[i];
            for (int i = 0; i < K; ++i) r.w[i] /= ws, r.src[i] = (unsigned long long) (i + 1 + 8 * (rng() % 4));
            r.cpu_mask = rng() % 4 == 0 ? 0u : (unsigned int) (rng() & 0xffu);
            r.defer_from = tail ? from : 0;
            ++seq;
            cpu_seq = r.cpu_mask != 0u ? seq : 0u;
            r.seq.store(seq, std::memory_order_release);
            ++routes;
            // expected: the heavy and the light sums
            const unsigned int tm = gf::defer_tail_mask(r.w, r.cpu_mask, K, r.defer_from);
            double now = 0.0;
            pend = 0.0;
            for (int i = 0; i < K; ++i) {
                if (!((r.cpu_mask >> i) & 1u)) continue;
                ((tm >> i) & 1u ? pend : now) += (double) r.w[i] * (double) r.src[i];
            }
            deferred_n += tm != 0u;
            // the plain wait before the down combine
            if (cpu_seq != 0u) {
                if (!spin(ans, cpu_seq)) { hang = true; break; }
                ok = ok && std::fabs(ans->part[0] - now) < 1e-3 * std::max(1.0, std::fabs(now));
            }
            prev_tail = tail;
        }
    }
    stop.store(true);
    svc.join();
    check(!hang, "every wait answered (" + std::to_string(routes) + " routes, " + std::to_string(deferred_n) +
                     " with a deferred part)");
    check(ok, "the heavy sums at the layer, the light sums one layer later, empty deferred answers add nothing");
    delete ans;
    delete da;
}

}  // namespace

int main() {
    test_mask();
    test_split();
    test_experts();
    test_protocol();
    std::printf("%s (%d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
