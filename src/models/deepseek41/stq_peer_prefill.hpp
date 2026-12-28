// src/models/deepseek41/stq_peer_prefill.hpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer). The main card gathers the chunk's activations once and copies them over; the second card runs
// the same fused (small experts) and FP16-dequant + GEMM (large experts) products as the single-card prompt path with
// the existing kernels only, and copies each expert's rows back into the main card's row block. The split of the RAM
// experts is priced by the caller (prefill::peer_take); this class only executes what it is given.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::deepseek41 {

class StqPeerPrefill {
public:
    struct Dims {
        int main_device = 0;
        int peer_device = 1;
        int n_embd = 0;
        int n_ff = 0;
        int max_tokens = 0;               // prompt chunk cap (e.g. 4096)
        int64_t max_rows = 0;             // max total rows peer may compute in one layer
        size_t max_blob_bytes = 0;        // largest expert blob across layers
        uint64_t peer_reserve_bytes = 0;  // keep at least this free on peer after open()
        bool enable_reduce = false;       // allocate [max_tokens][n_embd] peer accumulator when VRAM permits
        bool allow_fp16_x = false;        // allow FP16-only d_x_ fallback when FP32 d_x_ does not fit on peer
    };

    struct Expert {
        const uint8_t* blob = nullptr;    // peer device ptr if on_peer, main device ptr if on_main, else pinned host ptr
        bool on_peer = false;
        bool on_main = false;             // true when blob resides on main_device (copied via P2P)
        kernels::NativeExpertLayout L{};
        uint64_t ebytes = 0;
        const int32_t* tok = nullptr;     // [n] token indices in [0, n_tokens)
        const int32_t* pair = nullptr;    // [n] flat indices into w_main (required when w_main != nullptr)
        int n = 0;                        // row count (> 0)
        int64_t out_off = 0;              // row offset into dst_main (unused when w_main != nullptr)
    };

    StqPeerPrefill();
    ~StqPeerPrefill();
    StqPeerPrefill(const StqPeerPrefill&) = delete;
    StqPeerPrefill& operator=(const StqPeerPrefill&) = delete;

    /// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so open() can fit at least its smallest chunk
    /// candidate plus runtime slack after peer slot/scratch allocation overhead (0 on invalid dimensions).
    static uint64_t min_reserve_bytes(const Dims& d);

    /// Picks the largest chunk_rows in {2048, 1024, 512} (clamped to max_rows) whose exact buffer footprint plus
    /// 64 MiB fits in the peer's free VRAM beside d.peer_reserve_bytes. On tight peer VRAM or any CUDA/cuBLAS
    /// allocation failure: cleans up completely (0 leaked allocations) and returns false so callers fall back
    /// gracefully to single-GPU copy.
    bool open(const Dims& d, std::string& err);
    void close();
    bool is_open() const;
    /// Maximum tokens per layer accepted by this instance (0 when closed).
    int max_tokens() const;
    /// True when peer-side weighted-sum reduction buffer [max_tokens][n_embd] is allocated.
    bool has_reduce() const;
    /// True when open() fell back to half-size FP16 activations (`d_x_`) on tight peer VRAM (callers must pass `x_f16_main`).
    bool fp16_x_only() const;
    int peer_device() const;
    const void* x_dev() const;
    const float* w_dev() const;
    void* x_on_peer_ev() const;
    float* acc_dev() const;
    float* recv_buf() const;
    int64_t recv_buf_elems() const;
    void* acc_ready_ev() const;
    void* acc_free_ev() const;
    void* out1_free_ev() const;
    void* out_stream() const;
    void* tree_ev(int idx) const;

    /// Synchronously queues the peer's activation copy (`d_x_`) on `copy_st_` from either `main_device` (`src_peer == nullptr`)
    /// or `src_peer->x_dev()` (2-hop P2P broadcast) and records `x_on_peer_ev_` so downstream peers may chain off it
    /// immediately on the caller thread without waiting for worker threads. When `src_peer != nullptr`, registers this
    /// peer's `x_on_peer_ev_` on `src_peer` so `src_peer` does not overwrite `d_x_` on the next layer before the copy lands.
    bool stage_x_from(const float* x_main, const uint16_t* x_f16_main, bool use_f16_x, int n_tokens,
                      void* main_stream, void* x_ready_ev, StqPeerPrefill* src_peer, std::string& err,
                      const float* w_main = nullptr, int w_len = 0, void* order_ev = nullptr);

    /// Launches one layer asynchronously on an internal worker thread (one persistent worker thread created in open(),
    /// joined in close() — never spawn a fresh std::thread per layer!).
    /// `x_main` is [n_tokens][n_embd] fp32 on main_device, ready on `main_stream`.
    /// Copies `experts` metadata and all `tok` indices synchronously into internal pinned staging BEFORE returning,
    /// so caller vectors may be destroyed right after `run()` returns.
    /// Writes each expert's output rows to `dst_main + e.out_off * n_embd` on main_device.
    /// When `x_f16_main` is non-null and every expert in `experts` uses the large FP16 GEMM path (> 24 rows),
    /// transfers pre-converted FP16 activations (half the P2P copy volume) and gathers directly in FP16.
    /// When `w_main` is non-null (`w_len > 0`) and `has_reduce()` is true, accumulates weighted expert outputs on the
    /// peer card into a single [n_tokens][n_embd] FP32 buffer and copies only that reduced buffer to `dst_main` at the
    /// end of the layer (or keeps it in `acc_dev()` when `keep_acc_on_peer` is true for multi-peer P2P tree reduction).
    bool run(const float* x_main, int n_tokens, float clamp_limit, const std::vector<Expert>& experts,
             float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main = nullptr,
             const float* w_main = nullptr, int w_len = 0, void* x_ready_ev = nullptr,
             bool x_pre_staged_on_peer = false, bool force_f16_x = false, bool keep_acc_on_peer = false);

    /// Waits on host only until the worker thread finishes queuing peer work & D2Main copies, then orders
    /// `main_stream` (on main_device) behind `layer_done_ev_` via `cudaStreamWaitEvent` (unless `main_stream == nullptr`,
    /// which only waits for queuing completion when the caller performs P2P tree reduction).
    /// Returns false with `err` if any CUDA/cuBLAS call failed on the worker.
    bool join(void* main_stream, std::string& err);

private:
    struct Impl;
    Impl* m_ = nullptr;
};

}  // namespace basalt::models::deepseek41