// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::model { struct PrefillCallbacks; }

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;

class Prefill {
public:
    virtual ~Prefill() = default;
    /// One session's contiguous text slice inside a packed multi-session prefill pass (`run_packed`).
    struct PackedSeg {
        LayerOps* ops[2] = {nullptr, nullptr};
        const int32_t* tokens = nullptr;
        int n_tokens = 0;
        int64_t pos0 = 0;
        std::vector<int32_t>* hist = nullptr;
        std::function<void(int layer, const float* x_seg, int T_seg, void* stream)> layer_tap;
        std::function<bool(int T_seg, int64_t pos0, std::string& err)> seg_done;
    };
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const model::PrefillCallbacks& callbacks,
                     const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// One micro-batch of packed sessions inside a 2-stage pipelined prefill pass (`run_packed_pipeline`).
    struct PackedMicroBatch {
        std::vector<PackedSeg> segs;
    };
    /// Runs `n_segs` sessions' contiguous text slices (sum of n_tokens <= capacity()) in a single packed forward pass:
    /// shared embeddings/Engram/dense/MoE across all tokens, strictly isolated per-segment Engram n-grams & KV caches.
    virtual bool run_packed(const PackedSeg* segs, int n_segs, std::string& err) {
        (void) segs; (void) n_segs;
        err = "deepseek41: packed prefill not implemented";
        return false;
    }
    /// Runs multiple packed micro-batches across a 2-stage split pipeline, overlapping Stage 0 (card 0, layers 0..cut-1)
    /// of micro-batch m with Stage 1 (card 1, layers cut..n_layers-1) of micro-batch m-1 across disjoint peer groups.
    virtual bool run_packed_pipeline(const std::vector<PackedMicroBatch>& batches, std::string& err) {
        for (const PackedMicroBatch& b : batches)
            if (!run_packed(b.segs.data(), (int) b.segs.size(), err)) return false;
        return true;
    }
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                                const model::PrefillCallbacks& callbacks) = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens, bool allow_skip = true) {
        (void) total_tokens;
        (void) allow_skip;
    }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
    /// Token capacity this workspace was allocated for.
    virtual int capacity() const = 0;
    /// Rebinds this workspace to another session's LayerOps and streams without reallocating device memory.
    virtual bool rebind(LayerOps* const ops[2], void* const stream[2], std::string& err) = 0;
    /// Detaches from the current session's LayerOps, streams, and callbacks while keeping device workspaces alive.
    virtual void detach() = 0;
};

/// `ops` and `stream` (a cudaStream_t) outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err);

/// With gpu-mode split: the layers below `model.split_at()` run on `ops[0]` and `stream[0]`, the rest on `ops[1]` and
/// `stream[1]` (cudaStream_t); the chunks' state crosses the cut through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err);

}  // namespace basalt::models::deepseek41
