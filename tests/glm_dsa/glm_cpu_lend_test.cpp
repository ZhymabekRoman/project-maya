// tests/glm_dsa/glm_cpu_lend_test.cpp - MAYA_GLM_CPU_LEND: glmfast::Workers lending an idle pool's workers to its
// peer (Workers::set_peer).  On the CPU, no device: two pools that lend to each other both ways, driven by two caller
// threads at once (a split's two service threads), with batch sizes that are and are not above a pool's own threads;
// every job of every batch must run exactly once, and a run() must not return before its jobs are done.  Then a lone
// caller (the other part idle) whose batch the peer's spinning workers should take part of.
#include "glm_fast_state.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

using namespace maya::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

// n batches of random sizes on pool P; every job counts itself in hits; false on a double or missed job
bool drive(glmfast::Workers& P, int batches, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::atomic<int>> hits(512);
    bool ok = true;
    for (int b = 0; b < batches; ++b) {
        const int n = 1 + (int) (rng() % 200);
        for (int i = 0; i < n; ++i) hits[(size_t) i].store(0, std::memory_order_relaxed);
        P.run(n, [&](int i) {
            hits[(size_t) i].fetch_add(1, std::memory_order_relaxed);
            volatile double x = 0;   // a little work, so the peer's workers get a chance at it
            for (int k = 0; k < 200 + (int) (i % 7) * 50; ++k) x = x + k * 0.5;
        });
        for (int i = 0; i < n; ++i)
            if (hits[(size_t) i].load(std::memory_order_relaxed) != 1) ok = false;
    }
    return ok;
}
}  // namespace

int main() {
    {
        // both parts busy at once, lending both ways
        glmfast::Workers A(3, 20000), B(3, 20000);
        A.set_peer(&B);
        B.set_peer(&A);
        bool ok_a = false, ok_b = false;
        std::thread ta([&] { ok_a = drive(A, 3000, 1); });
        std::thread tb([&] { ok_b = drive(B, 3000, 2); });
        ta.join();
        tb.join();
        check(ok_a && ok_b, "two pools lending to each other: every job exactly once");
    }
    {
        // the parts in turn (a decode's split): one caller alternates between the pools; with lending each batch
        // above a pool's own threads also runs on the other pool's spinning workers
        glmfast::Workers A(3, 20000), B(3, 20000);
        A.set_peer(&B);
        B.set_peer(&A);
        // right after a batch of its own a pool's workers spin (20 ms here), so it lends them; idle longer, they sleep
        // and it lends none (no futex wake on the borrower's path)
        bool lends = false;
        for (int t = 0; t < 50 && !lends; ++t) {
            B.run(8, [](int) {});
            const int l = A.lendable();
            check(l >= 0 && l <= 3, "lendable() is at most the peer's workers");
            lends = l > 0;
        }
        check(lends, "a peer that just ran a batch lends its spinning workers");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(A.lendable() == 0, "a peer idle past its spin lends nothing (its workers sleep)");
        bool ok = true;
        for (int r = 0; r < 500 && ok; ++r) {
            ok = drive(A, 2, 10 + r) && ok;
            ok = drive(B, 2, 20 + r) && ok;
        }
        check(ok, "alternating parts with lending: every job exactly once");
        // the peer's workers took jobs: count the distinct threads that ran a 64-job batch on A
        std::vector<std::atomic<size_t>> seen(16);
        for (auto& s : seen) s.store(0);
        int most = 0;
        for (int t = 0; t < 50; ++t) {
            for (auto& s : seen) s.store(0);
            A.run(64, [&](int) {
                const size_t h = std::hash<std::thread::id>{}(std::this_thread::get_id());
                for (auto& s : seen) {
                    size_t z = 0;
                    if (s.load() == h) break;
                    if (s.compare_exchange_strong(z, h)) break;
                }
                volatile double x = 0;
                for (int k = 0; k < 20000; ++k) x = x + k;
            });
            int d = 0;
            for (auto& s : seen) d += s.load() != 0;
            most = std::max(most, d);
        }
        std::printf("glm_cpu_lend_test: most distinct threads on a 4-thread pool's batch with a lending peer: %d\n", most);
        check(most > 4, "the idle peer's workers took part of the batch");
    }
    {
        // no peer: as before
        glmfast::Workers A(3, 300);
        check(A.lendable() == 0, "no peer: nothing to lend");
        check(drive(A, 500, 3), "no peer: every job exactly once");
    }
    if (g_fail != 0) {
        std::printf("glm_cpu_lend_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("glm_cpu_lend_test: all passed\n");
    return 0;
}
