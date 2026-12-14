// src/kernels/cpu/native_expert.cpp - plan v0.3 P6: native (GGUF-form) experts on the CPU through ggml-cpu.
// See the header.  Nothing here is Strata arithmetic: the activation quantizers and the row dot products are
// ggml-cpu's, so an IQ expert computes what llama.cpp's CPU backend computes for it.
#include "maya/kernels/cpu/native_expert.hpp"
#include "maya/kernels/cpu/expert.hpp"
#include "maya/kernels/cpu/iq_avx512.hpp"
#include "maya/kernels/cpu/iq_avx512_one.hpp"
#include "maya/kernels/cpu/iq_avx2.hpp"
#include "maya/kernels/cpu/iq_avx1.hpp"
#include "maya/kernels/cpu/expert_layout.hpp"
#include "maya/kernels/cpu/glm_lane_row4.hpp"   // glm-dsa B14.9: MAYA_GLM_LANE_ROW4 lane hooks
#include "maya/kernels/cpu/iq2v_rows.hpp"       // the second-generation IQ2_XXS / IQ2_S rows (MAYA_GLM_CPU_V)
#include "maya/kernels/cpu/iq3v_rows.hpp"       // the second-generation IQ3_XXS rows (MAYA_GLM_CPU_V)

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <string>
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <vector>

namespace maya::kernels::cpu {
namespace {

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

// AVX without AVX2 (Sandy / Ivy Bridge): the 128-bit rows (iq_avx1.cpp), unless MAYA_NO_IQ128 is set (ggml-cpu's dots)
bool iq128_on() {
    static const bool on = cpu_avx1_ok() && std::getenv("MAYA_NO_IQ128") == nullptr;
    return on;
}

// iq512_rows / iq256_rows / iq128_rows
using RowsFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

// fn's rows against ggml-cpu's own dot, bit for bit: synthetic rows of `type` (random codes, every block's f16 scale
// - and a K-quant's min scale - a small normal value) and Q8_K activations from ggml's quantizer, `rows` rows for each
// token count of `nts` (the multi-token default 2, 5 and 11 - 11: the kernels' groups of 8 / 4 and their remainders).
// 306 results: a form off in a few % of them (Q5_K's fused min term under MSVC: ~7%) cannot pass by chance - 39 did
// in ~6% of starts
template <class Fn>
bool rows_match_ggml(Fn fn, int type, std::initializer_list<int> nts = {2, 5, 11}, int rows = 17) {
    const ggml_type t = (ggml_type) type;
    const ggml_type at = traits(type)->vec_dot_type;
    const int n = 2048;   // eight 256-value blocks
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(at, n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    const auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        if (t == GGML_TYPE_IQ1_M) {
            // Its FP16 scale is embedded in four high nibbles, not at the block's start.
            for (int j = 0; j < 4; ++j) {
                uint16_t word;
                std::memcpy(&word, &w[o + 48 + 2 * j], sizeof word);
                word = (word & 0x0fff) | (((d >> (4 * j)) & 15) << 12);
                std::memcpy(&w[o + 48 + 2 * j], &word, sizeof word);
            }
        } else {
            std::memcpy(&w[o], &d, sizeof d);
        }
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
            const ggml_fp16_t m = ggml_fp32_to_fp16(0.001f + 0.0005f * (float) (next() % 16));
            std::memcpy(&w[o + sizeof d], &m, sizeof m);
        }
    }
    // Check final IQ1_M delta rounding with subnormal accumulators too; other ggml builds may contract differently.
    const int shifts[] = {0, -120, -128};
    const int num_shifts = t == GGML_TYPE_IQ1_M ? 3 : 1;
    for (int shift_index = 0; shift_index < num_shifts; ++shift_index) for (int nt : nts) {
        const int shift = shifts[shift_index];
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            traits(at)->from_float(x.data(), a.data() + ab * (size_t) k, n);
            if (shift != 0) {
                for (size_t offset = ab * (size_t) k; offset < ab * (size_t) (k + 1); offset += ggml_type_size(at)) {
                    float scale;
                    std::memcpy(&scale, a.data() + offset, sizeof scale);
                    scale = std::ldexp(scale, shift);
                    std::memcpy(a.data() + offset, &scale, sizeof scale);
                }
            }
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        fn(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r)
                traits(type)->vec_dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

// ---- the second-generation rows (iq2v_rows.hpp, iq3v_rows.hpp) on the GLM lane: MAYA_GLM_CPU_V
//
// DeepSeek's lane (src/ds4/ds4_iq_cpu.cpp own()) already takes these forms for IQ2_XXS, IQ2_S and IQ3_XXS - ggml-cpu's
// vec_dot to the bit, the grid and sign words decoded a block ahead in vectors - but the GLM lane kept its own rows:
// for one token IQ2_S (Maya-M's gate / up) and IQ2_XXS (Maya-S's) went to the row4 kernel or ggml's dot, IQ3_XXS
// (their down) to iq256_rows1.  Here each form this CPU runs is checked against ggml-cpu's dot (rows_match_ggml, at
// the token counts of the mode) and timed against the rows the lane would take otherwise, one thread, on 64 MB of
// rows streamed from RAM as the lane reads an expert; the fastest is kept when it beats them by 5%.  All give the same
// bits, so the choice changes no answer - only the time.
// MAYA_GLM_CPU_V: unset = timed as above; 0 = never these forms (the rows as before); 1 = the widest form that passes
// the check, untimed.  MAYA_GLM_CPU_MT=0 (ggml's dots only) keeps them off too.  The log says what each type took:
// `native experts: IQ2_S rows, 1 token: form 1 ...`.
#if defined(__x86_64__) || defined(_M_X64)
struct VIsa {
    bool avx2 = false, vnni256 = false, z512 = false;
};
const VIsa& v_isa() {
    static const VIsa c = [] {
        VIsa v;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return v;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return v;   // OSXSAVE, AVX
        const bool fma = (r[2] >> 12) & 1u;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0x6) != 0x6) return v;
        cpuid(7, 0);
        const unsigned b = r[1], c7 = r[2];
        v.avx2 = fma && ((b >> 5) & 1u) && cpu_avx2_ok();
        // AVX-512 F, DQ, BW, VL + BMI2, VNNI, VBMI, BITALG (ds4_iq_cpu.cpp's z512)
        v.z512 = v.avx2 && (xcr0 & 0xE6) == 0xE6 && ((b >> 16) & 1u) && ((b >> 17) & 1u) && ((b >> 30) & 1u) &&
                 ((b >> 31) & 1u) && ((b >> 8) & 1u) && ((c7 >> 11) & 1u) && ((c7 >> 1) & 1u) && ((c7 >> 12) & 1u) &&
                 std::getenv("MAYA_NO_IQ512") == nullptr;   // (MAYA_NO_IQ512: the AVX-2 forms only)
        cpuid(7, 1);
        v.vnni256 = v.avx2 && ((r[0] >> 4) & 1u);   // AVX-VNNI
        return v;
    }();
    return c;
}

// the forms of a type and whether this CPU and this build run them: IQ2_XXS / IQ2_S 1 AVX2, 2 + AVX-VNNI, 3 AVX-512;
// IQ3_XXS 1 AVX2 (grid by gather), 2 that + AVX-VNNI, 3 AVX2 (grid by loads + blends), 4 that + AVX-VNNI, 5 AVX-512
bool v_form_ok(int type, int v) {
    const VIsa& c = v_isa();
    if (!c.avx2) return false;
    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S)
        return v == 1 || (v == 2 && c.vnni256 && iq2v::vnni_form()) || (v == 3 && c.z512);
    if (type == GGML_TYPE_IQ3_XXS)
        return v == 1 || v == 3 || ((v == 2 || v == 4) && c.vnni256 && iq3v::vnni_form()) || (v == 5 && c.z512);
    return false;
}
int v_forms(int type) { return type == GGML_TYPE_IQ3_XXS ? 5 : 3; }

// form v's rows in the lane's convention (out[t][r] for r in [r0, r1): the forms write out[t][r - r0])
void v_call(int type, int v, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out,
            int r0, int r1) {
    const auto run = [&](const void* const* a, int k, float* const* o) {
        if (type == GGML_TYPE_IQ2_XXS) iq2v::rows(v, w, rb, n, a, k, o, r0, r1);
        else if (type == GGML_TYPE_IQ2_S) iq2v::rows(10 + v, w, rb, n, a, k, o, r0, r1);
        else iq3v::rows_iq3xxs(v, w, rb, n, a, k, o, r0, r1);
    };
    if (r0 == 0) return run(act, nt, out);   // (every caller today)
    float* o[16];
    for (int t0 = 0; t0 < nt; t0 += 16) {
        const int k = std::min(16, nt - t0);
        for (int t = 0; t < k; ++t) o[t] = out[t0 + t] + r0;
        run(act + t0, k, o);
    }
}

// the form each type took, one token and several (0: none); written once, before its RowsFn is handed out
int g_v1[GGML_TYPE_COUNT], g_vn[GGML_TYPE_COUNT];
void v_rows1(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
             int r1) {
    v_call(type, g_v1[type], w, rb, n, act, nt, out, r0, r1);
}
void v_rowsn(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
             int r1) {
    v_call(type, g_vn[type], w, rb, n, act, nt, out, r0, r1);
}

int v_mode() {   // MAYA_GLM_CPU_V: -1 timed (unset), 0 off, 1 untimed
    static const int m = [] {
        const char* mt = std::getenv("MAYA_GLM_CPU_MT");
        if (mt != nullptr && std::atoi(mt) == 0) return 0;
        const char* v = std::getenv("MAYA_GLM_CPU_V");
        return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    return m;
}

// us for one pass of `calls` calls of fn over fresh rows (streamed from `buf`), the best of 5 timed rounds
template <class Fn>
double v_time(Fn fn, const std::vector<uint8_t>& buf, size_t rb, int n, int rows, const void* const* act, int nt,
              float* const* out) {
    const size_t per = (size_t) rows * rb, nset = std::max<size_t>(1, buf.size() / per);
    size_t at = 0;
    double best = 1e30;
    for (int round = 0; round < 6; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 8; ++rep) {
            fn(buf.data() + (at % nset) * per, act, nt, out);
            ++at;
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0) best = std::min(best, us);
    }
    return best;
}

// the RowsFn to use for `type` (multi: calls of 2+ tokens, else one token): one of the forms above, or `base` (the
// rows the lane takes without them; nullptr = ggml's dot, or row4's hook for one token)
RowsFn with_v_form(int type, RowsFn base, bool multi) {
    if (type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ3_XXS) return base;
    const int mode = v_mode();
    if (mode == 0) return base;
    init_once();
    const std::initializer_list<int> nts1 = {1}, ntsn = {2, 5, 11};
    bool ok[6] = {false, false, false, false, false, false};
    int widest = 0;
    for (int v = 1; v <= v_forms(type); ++v) {
        if (!v_form_ok(type, v)) continue;
        const auto fn = [v](int ty, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1) { v_call(ty, v, w, rb, n, act, nt, out, r0, r1); };
        ok[v] = rows_match_ggml(fn, type, multi ? ntsn : nts1, multi ? 17 : 306);
        if (ok[v]) widest = v;   // (the forms are numbered from the narrowest ISA up)
    }
    const char* tn = ggml_type_name((ggml_type) type);
    if (widest == 0) {
        std::fprintf(stderr, "native experts: %s rows, %s: no second-generation form gives ggml-cpu's bits here - "
                             "the rows as before\n", tn, multi ? "2+ tokens" : "1 token");
        return base;
    }
    int pick = widest;
    std::string rep;
    if (mode < 0) {
        // the weights streamed from more memory than the caches hold, as the lane reads an expert's
        const int n = 4096, rows = 64;
        const ggml_type t = (ggml_type) type;
        const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
        std::vector<uint8_t> buf(((size_t) 64 << 20) / (rb * rows) * (rb * rows));
        uint64_t st = 0x2545F4914F6CDD1Dull;
        for (size_t i = 0; i + 8 <= buf.size(); i += 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            std::memcpy(&buf[i], &st, 8);
        }
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        for (size_t o = 0; o + bb <= buf.size(); o += bb) std::memcpy(&buf[o], &d, sizeof d);   // (d first in all three)
        const int ntmax = multi ? 4 : 1;
        std::vector<uint8_t> a(ab * (size_t) ntmax);
        std::vector<float> x((size_t) n), y((size_t) rows * ntmax);
        std::vector<const void*> ap((size_t) ntmax);
        std::vector<float*> yp((size_t) ntmax);
        for (int k = 0; k < ntmax; ++k) {
            for (auto& v : x) {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                v = (float) ((int) (st >> 48) - 32768) / 32768.0f;
            }
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            yp[(size_t) k] = y.data() + (size_t) rows * k;
        }
        const ggml_vec_dot_t dot = traits(type)->vec_dot;
        const bool r4 = !multi && base == nullptr && lane_row4_takes(type);
        const auto base_fn = [&](const uint8_t* w, const void* const* act, int nt, float* const* out) {
            if (base != nullptr) return base(type, w, rb, n, act, nt, out, 0, rows);
            if (r4) return row4_rows(type, n, w, rb, act[0], out[0], 0, rows);
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < nt; ++k) dot(n, &out[k][r], 0, w + (size_t) r * rb, 0, act[k], 0, 1);
        };
        const auto time_both = [&](auto&& f) {   // (one token; several: 2 and 4 tokens, as a window's calls)
            return multi ? v_time(f, buf, rb, n, rows, ap.data(), 2, yp.data()) +
                               v_time(f, buf, rb, n, rows, ap.data(), 4, yp.data())
                         : v_time(f, buf, rb, n, rows, ap.data(), 1, yp.data());
        };
        double tb = 1e30, tv[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
        for (int it = 0; it < 3; ++it) {   // (in turns: other work on the machine hits them alike)
            tb = std::min(tb, time_both(base_fn));
            for (int v = 1; v <= v_forms(type); ++v)
                if (ok[v])
                    tv[v] = std::min(tv[v], time_both([&, v](const uint8_t* w, const void* const* act, int nt,
                                                            float* const* out) {
                        v_call(type, v, w, rb, n, act, nt, out, 0, rows);
                    }));
        }
        pick = 0;
        double best = tb * 0.95;
        for (int v = 1; v <= v_forms(type); ++v)
            if (ok[v] && tv[v] < best) best = tv[v], pick = v;
        char b[64];
        std::snprintf(b, sizeof b, "%s %.0f us", base != nullptr ? "lane rows" : r4 ? "row4" : "ggml's dot", tb);
        rep = b;
        for (int v = 1; v <= v_forms(type); ++v)
            if (ok[v]) {
                std::snprintf(b, sizeof b, ", form %d %.0f us", v, tv[v]);
                rep += b;
            }
    } else {
        rep = "untimed (MAYA_GLM_CPU_V=1)";
    }
    if (pick == 0) {
        std::fprintf(stderr, "native experts: %s rows, %s: the rows as before (%s)\n", tn,
                     multi ? "2+ tokens" : "1 token", rep.c_str());
        return base;
    }
    (multi ? g_vn : g_v1)[type] = pick;
    std::fprintf(stderr, "native experts: %s rows, %s: form %d (%s)\n", tn, multi ? "2+ tokens" : "1 token", pick,
                 rep.c_str());
    return multi ? v_rowsn : v_rows1;
}
#else
RowsFn with_v_form(int, RowsFn base, bool) { return base; }
#endif

RowsFn pick_rows_base(int type);
RowsFn pick_rows1_base(int type);
RowsFn pick_rows(int type) { return with_v_form(type, pick_rows_base(type), true); }
RowsFn pick_rows1(int type) { return with_v_form(type, pick_rows1_base(type), false); }

RowsFn pick_rows_base(int type) {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_CPU_MT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!on) return nullptr;
    init_once();
    // AVX-512 where cpu_avx512_ok() (VNNI and VBMI: Ice Lake / Zen 4 and later, which run 512-bit integer code at
    // full clock); on a Skylake-SP Xeon 6152 the AVX-2 rows were 7-13% faster (glm_cpu_bench, Maya-L, 2-16 tokens).
    // AVX without AVX2 (Sandy / Ivy Bridge): the 128-bit rows of the IQ2 / IQ3 / IQ4_XS / Q4_K / Q5_K types (iq_avx1.cpp, ggml's __AVX__
    // dots with the decode shared by the tokens)
    const bool avx512 = cpu_avx512_ok() && std::getenv("MAYA_NO_IQ512") == nullptr;
    const bool avx2 = cpu_avx2_ok() && std::getenv("MAYA_NO_IQ256") == nullptr;
    RowsFn fn = nullptr;
    void (*set_q5k)(bool) noexcept = nullptr;
    if (avx512 && iq512_supported(type)) {
        fn = iq512_rows;
        set_q5k = iq512_set_q5k_fused;
    } else if (avx2 && iq256_supported(type)) {
        fn = iq256_rows;
        set_q5k = iq256_set_q5k_fused;
    } else if (iq128_on() && iq128_supported(type)) {   // (ggml's __AVX__ dots' form: no FMA, nothing to set)
        fn = iq128_rows;
    }
    if (fn == nullptr) return nullptr;
    if (rows_match_ggml(fn, type)) return fn;
    if (type == GGML_TYPE_Q5_K && set_q5k != nullptr) {   // a ggml-cpu built without contraction (MSVC): its min term unfused
        set_q5k(false);
        if (rows_match_ggml(fn, type)) return fn;
        set_q5k(true);
    }
    std::fprintf(stderr, "native experts: the multi-token %s rows differ from ggml-cpu's dot in this build - "
                         "ggml's dots for them\n", ggml_type_name((ggml_type) type));
    return nullptr;
}

// the multi-token rows for a weight type when they are exact here, nullptr otherwise (picked and checked once)
RowsFn exact_rows(int type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) return nullptr;
    static std::once_flag once[GGML_TYPE_COUNT];
    static RowsFn fn[GGML_TYPE_COUNT];
    std::call_once(once[type], [type] { fn[type] = pick_rows(type); });
    return fn[type];
}

// The one-token rows (a decode step's CPU experts) for the formats whose ggml-cpu AVX2 dot rebuilds every value from
// lookups: IQ3_XXS's four keven_signs loads per 32 values, IQ3_S's 9-bit indices built in vectors and read back from
// memory.  iq256_rows1 is ggml's dot with two changes - IQ3_XXS's signs built in registers, IQ3_S's
// indices in scalar registers - so it is bit-identical to ggml's dot (checked here once, 306 results).  On every AVX-2
// CPU, like ggml-cpu's own dot (it has no AVX-512 form for these). IQ1_M and IQ2_XS use the same exact AVX2 row backend
// in both modes, their grid / scale / delta decode kept off the shuffle port (ggml's is bound by it on Broadwell). IQ2_XXS (Maya-S's gate/up) first tries the
// AVX-512 rows of iq_avx512_one.cpp (VBMI + BMI2: the grid as 2-bit codes in registers, the signs by pdep), checked
// the same way.  On AVX without AVX2 the 128-bit rows (iq_avx1.cpp) at one token too, checked the same way.
// MAYA_GLM_CPU_1T=0 keeps ggml's dot, MAYA_NO_IQ512 the AVX-2 rows, MAYA_NO_IQ128 ggml's dot on AVX without AVX2.
RowsFn pick_rows1_base(int type) {
    static const bool on = [] {
        const char* mt = std::getenv("MAYA_GLM_CPU_MT");
        const char* v = std::getenv("MAYA_GLM_CPU_1T");
        return (mt == nullptr || std::atoi(mt) != 0) && (v == nullptr || std::atoi(v) != 0);
    }();
    if (!on) return nullptr;
    if (std::getenv("MAYA_NO_IQ512") == nullptr && iq512_one_supported(type)) {
        init_once();
        if (rows_match_ggml(iq512_one_rows, type, {1}, 306)) return iq512_one_rows;
        std::fprintf(stderr, "native experts: the AVX-512 one-token %s rows differ from ggml-cpu's dot in this build - "
                             "not used\n", ggml_type_name((ggml_type) type));
    }
    if (iq128_on() && iq128_rows1_supported(type)) {   // (AVX without AVX2: the 128-bit rows at one token too)
        init_once();
        if (rows_match_ggml(iq128_rows, type, {1}, 306)) return iq128_rows;
        std::fprintf(stderr, "native experts: the one-token %s rows (AVX) differ from ggml-cpu's dot in this build - "
                             "ggml's dot for them\n", ggml_type_name((ggml_type) type));
        return nullptr;
    }
    if (!iq256_rows1_supported(type)) return nullptr;
    init_once();
    if (!cpu_avx2_ok() || std::getenv("MAYA_NO_IQ256") != nullptr) return nullptr;
    if (rows_match_ggml(iq256_rows1, type, {1}, 306)) return iq256_rows1;
    std::fprintf(stderr, "native experts: the one-token %s rows differ from ggml-cpu's dot in this build - "
                         "ggml's dot for them\n", ggml_type_name((ggml_type) type));
    return nullptr;
}

RowsFn exact_rows1(int type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) return nullptr;
    static std::once_flag once[GGML_TYPE_COUNT];
    static RowsFn fn[GGML_TYPE_COUNT];
    std::call_once(once[type], [type] { fn[type] = pick_rows1(type); });
    return fn[type];
}

// the exact rows for nt tokens of a weight type (nt >= 1), nullptr: ggml-cpu's dot
RowsFn exact_rows_nt(int type, int nt) { return nt >= 2 ? exact_rows(type) : exact_rows1(type); }

}  // namespace

bool native_experts_available() noexcept { return true; }

bool native_multi_rows_exact(int type) { return exact_rows(type) != nullptr; }

bool native_rows1_exact(int type) { return exact_rows1(type) != nullptr; }

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    if (gu_type < 0 || gu_type >= GGML_TYPE_COUNT || d_type < 0 || d_type >= GGML_TYPE_COUNT) {
        err = "native experts: type " + std::to_string(gu_type) + "/" + std::to_string(d_type) + " is not a ggml type";
        return false;
    }
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    if (tg == nullptr || tg->vec_dot == nullptr || td == nullptr || td->vec_dot == nullptr) {
        err = "native experts: ggml-cpu has no dot product for type " + std::to_string(tg && tg->vec_dot ? d_type : gu_type);
        return false;
    }
    const ggml_type_traits_cpu* ag = traits(tg->vec_dot_type);
    const ggml_type_traits_cpu* ad = traits(td->vec_dot_type);
    if (ag == nullptr || ag->from_float == nullptr || ad == nullptr || ad->from_float == nullptr) {
        err = "native experts: ggml-cpu cannot quantize an activation for this layer";
        return false;
    }
    if (n_embd % ggml_blck_size((ggml_type) gu_type) || n_ff % ggml_blck_size((ggml_type) d_type) ||
        n_embd % ggml_blck_size(tg->vec_dot_type) || n_ff % ggml_blck_size(td->vec_dot_type)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) tg->vec_dot_type;
    f.d_act = (int) td->vec_dot_type;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    f.d_row = ggml_row_size((ggml_type) d_type, n_ff);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = 2 * f.up_off;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    f.act_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    f.h_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    f.u_type = gu_type;
    f.u_row = f.gu_row;
    return true;
}

bool native_fmt_mixed(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f,
                      std::string& err) {
    if (!native_fmt(gate_type, d_type, n_embd, n_ff, f, err)) return false;
    if (up_type == gate_type) return true;
    NativeFmt u;
    if (!native_fmt(up_type, d_type, n_embd, n_ff, u, err)) return false;
    if (gate_type == 42 || up_type == 42) {   // the Q2_0 own kernels read gate and up as one type
        err = "native experts: Q2_0 gate/up cannot be mixed with another type";
        return false;
    }
    if (u.gu_act != f.gu_act) {
        err = "native experts: gate type " + std::to_string(gate_type) + " and up type " + std::to_string(up_type) +
              " quantize their activation differently";
        return false;
    }
    f.u_type = up_type;
    f.u_row = u.gu_row;
    f.down_off = f.up_off + f.u_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    return true;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    traits(f.gu_act)->from_float(x, dst, f.n_embd);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    traits(f.d_act)->from_float(h, dst, f.n_ff);
}

namespace {
// A mixed layer (gate and up of two types, one activation format): the gate rows by their type, the up rows by
// theirs - each with the exact multi-token rows when this CPU has them (bit for bit ggml-cpu's dot), else
// ggml-cpu's dot - then the same epilogue as native_gu_rows.  llama.cpp computes the two products the same way.
void mixed_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                   int r0, int r1) {
    if (r1 <= r0) return;
    const int n = (int) f.n_embd, nr = r1 - r0;
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    const auto part = [&](int type, const uint8_t* base, size_t row, float* const* out) {
        if (const RowsFn fn = exact_rows_nt(type, nt)) {
            fn(type, base + (size_t) r0 * row, row, n, act, nt, out, 0, nr);
            return;
        }
        const ggml_vec_dot_t dot = traits(type)->vec_dot;
        for (int r = 0; r < nr; ++r)
            for (int t = 0; t < nt; ++t) dot(n, &out[t][r], 0, base + (size_t) (r0 + r) * row, 0, act[t], 0, 1);
    };
    part(f.gu_type, blob, f.gu_row, go.data());
    part(f.u_type, blob + f.up_off, f.u_row, uo.data());
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < nr; ++r) {
            const float g = go[(size_t) t][r], u = uo[(size_t) t][r];
            ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
        }
}
}  // namespace

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (f.mixed()) {
        mixed_gu_rows(f, blob, act, nt, ff, r0, r1);
        return;
    }
    // the multi-token kernels decode the weights once for all tokens: 2.0-2.4x ggml-cpu at three tokens, no faster
    // at one (all are bound by the codebook lookups, ~5 GB/s per core), measured by native_expert_parity.  AVX-512
    // first, then the AVX-2 one (Zen 2/3, Intel 12th-14th gen).  MAYA_NO_IQ512 drops an AVX-512 CPU to the
    // AVX-2 kernel, MAYA_NO_IQ256 drops the AVX-2 kernel; ggml-cpu's single-token vec_dot is reached only with
    // both set (and on a CPU without AVX-512, MAYA_NO_IQ512 changes nothing).
    static const bool avx512 = cpu_avx512_ok() && std::getenv("MAYA_NO_IQ512") == nullptr;
    static const bool avx2 = cpu_avx2_ok() && std::getenv("MAYA_NO_IQ256") == nullptr;   // pre-AVX2: ggml's vec_dot
    if (nt >= 2 && iq512_supported(f.gu_type)) {   // one token: ggml-cpu is as fast or faster
        if (avx512) {
            iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2) {
            iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot;
    const int n = (int) f.n_embd;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot(n, &u, 0, ur, 0, act[t], 0, 1);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

void native_gu_rows_split(const NativeFmt& f, const uint8_t* gate_base, const uint8_t* up_base,
                          const void* const* act, int nt, float* const* ff, int r0, int r1,
                          float swiglu_limit) {
    const int n = (int) f.n_embd;
    const bool clamp = swiglu_limit != std::numeric_limits<float>::infinity();
    if (r1 > r0) {
        if (const RowsFn fn = exact_rows_nt(f.gu_type, nt)) {
            // every gate row of the range for all tokens (each row decoded once per group of tokens), then every up
            // row, then the same epilogue as below on the same values
            const int nr = r1 - r0;
            thread_local std::vector<float> buf;
            thread_local std::vector<float*> go, uo;
            buf.resize((size_t) 2 * nt * nr);
            go.resize((size_t) nt);
            uo.resize((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                go[(size_t) t] = buf.data() + (size_t) t * nr;
                uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
            }
            fn(f.gu_type, gate_base + (size_t) r0 * f.gu_row, f.gu_row, n, act, nt, go.data(), 0, nr);
            fn(f.gu_type, up_base + (size_t) r0 * f.gu_row, f.gu_row, n, act, nt, uo.data(), 0, nr);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < nr; ++r) {
                    float g = go[(size_t) t][r], u = uo[(size_t) t][r];
                    if (clamp) {
                        g = std::fmin(g, swiglu_limit);
                        u = std::fmin(std::fmax(u, -swiglu_limit), swiglu_limit);
                    }
                    ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
                }
            }
            return;
        }
    }
    if (nt == 1 && lane_row4_gu(f, gate_base, up_base, act[0], ff[0], r0, r1, swiglu_limit)) return;   // glm-dsa: MAYA_GLM_LANE_ROW4
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = gate_base + (size_t) r * f.gu_row;
        const uint8_t* ur = up_base + (size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot(n, &u, 0, ur, 0, act[t], 0, 1);
            if (clamp) {   // GLM's clamped swiglu (glm_ffn's semantics), matching the device path
                g = std::fmin(g, swiglu_limit);
                u = std::fmin(std::fmax(u, -swiglu_limit), swiglu_limit);
            }
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

void native_down_rows_split(const NativeFmt& f, const uint8_t* down_base, const void* const* hq,
                            int nt, float* const* out, int r0, int r1) {
    if (r1 > r0) {
        if (const RowsFn fn = exact_rows_nt(f.d_type, nt)) {
            thread_local std::vector<float*> o;
            o.resize((size_t) nt);
            for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
            fn(f.d_type, down_base + (size_t) r0 * f.d_row, f.d_row, (int) f.n_ff, hq, nt, o.data(), 0, r1 - r0);
            return;
        }
    }
    if (nt == 1 && lane_row4_down(f, down_base, hq[0], out[0], r0, r1)) return;   // glm-dsa B14.9: MAYA_GLM_LANE_ROW4
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    const int n = (int) f.n_ff;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = down_base + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = s;
        }
    }
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles and absolutises the weights once per
    // block instead of once per token; ggml-cpu's dot is single-token.  MAYA_NO_IQ4NL falls back to it.
#if defined(__x86_64__) || defined(_M_X64)
    static const bool iq4nl_mt = std::getenv("MAYA_NO_IQ4NL") == nullptr;
#else
    static const bool iq4nl_mt = false;
#endif
    if (nt >= 2 && f.d_type == 20 && iq4nl_mt) {
        iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    const int n = (int) f.n_ff;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = s;
        }
    }
}

}  // namespace maya::kernels::cpu
