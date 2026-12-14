// src/core/glm_slot_ring.hpp - the pinned bounce ring that slot_save, slot_load (glm_fast_path.cu) and
// slot_load_prefix (glm_prompt_cache_model.cu) copy a state through, so the GPU copies overlap the file I/O.
// Glm5Model::slot_bounce() owns the memory (kSlotBufs x kSlotBufFloats floats, pinned once); a SlotRing is one call's
// view of it.  Portable runtime calls only: a HIP build compiles it through hip_compat.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::core {

constexpr int64_t kSlotChunk = (int64_t) 16 << 20;   // floats: the bounce slot_save / slot_load copy a run through (64 MiB)
constexpr int kSlotBufs = 4;   // ... as this many buffers, so copies and file I/O overlap
constexpr int64_t kSlotBufFloats = kSlotChunk / kSlotBufs;   // floats a chunk (16 MiB)

// The bounce ring of one slot_save / slot_load / slot_load_prefix: buffer b is busy from the copy queued into (or out of) it until the
// file side is done with it; its event marks the copy's end.  Each copy goes on its half's compute stream (cs), so it
// follows that half's pending work without a host wait, and the halves' copies run on their GPUs at once.  Pageable
// (no pinned ring): one buffer, blocking copies.  The destructor waits for whatever is still queued (an error return:
// the next call reuses these buffers).
struct SlotRing {
    float* base = nullptr;
    int nb = 1;
    std::vector<float> page;
    std::vector<cudaEvent_t> ev;
    int next = 0;
    double t_wait = 0;   // ms the host waited for copies (what the overlap did not hide)
    explicit SlotRing(float* pinned) {
        if (pinned != nullptr) {
            base = pinned;
            nb = kSlotBufs;
        } else {
            page.resize((size_t) kSlotBufFloats);
            base = page.data();
        }
        ev.assign((size_t) nb, nullptr);
    }
    SlotRing(const SlotRing&) = delete;
    SlotRing& operator=(const SlotRing&) = delete;
    ~SlotRing() {
        for (int b = 0; b < nb; ++b) (void) wait(b);
    }
    float* buf(int b) const { return base + (size_t) b * (size_t) kSlotBufFloats; }
    int take() {
        const int b = next;
        next = (next + 1) % nb;
        return b;
    }
    bool wait(int b) {   // buffer b's copy is done
        cudaEvent_t& e = ev[(size_t) b];
        if (e == nullptr) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = cudaEventSynchronize(e) == cudaSuccess;
        cudaEventDestroy(e);
        e = nullptr;
        if (!ok) (void) cudaGetLastError();
        t_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
    bool wait_all() {
        bool ok = true;
        for (int b = 0; b < nb; ++b) ok = wait(b) && ok;
        return ok;
    }
    // queue a copy that reads or writes buffer b on st (the current device's); blocking when pageable
    bool copy(int b, void* dst, const void* src, size_t bytes, cudaStream_t st) {
        if (page.size() > 0) {
            if (cudaMemcpy(dst, src, bytes, cudaMemcpyDefault) == cudaSuccess) return true;
            (void) cudaGetLastError();
            return false;
        }
        cudaEvent_t e = nullptr;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        // (Default: a streamed layer's latents and a host snapshot are pinned host memory)
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, st) != cudaSuccess || cudaEventRecord(e, st) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize(st);   // (nothing may still read or write the buffer)
            cudaEventDestroy(e);
            return false;
        }
        ev[(size_t) b] = e;
        return true;
    }
};

}  // namespace maya::core
