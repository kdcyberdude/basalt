// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "models/deepseek41/prefill.hpp"

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_internal.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int kMinSplitShareTokens = 128;
constexpr uint64_t kSplitShareHeadroom = 128ull << 20;

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const ops[2], void* const stream[2], int cap)
        : m_(m), g_(m.geo()), cap_(cap) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        xcut_ = m_.split_at();
        for (int c = 0; c < nc_; ++c) {
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            dev_[c] = m_.card_device(c);
        }
    }
    ~PrefillImpl() override {
        detach();
        for (int il = 0; il < g_.n_layers && (size_t) il * 3 + 2 < ev_.size(); ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (ev_[(size_t) il * 3 + q]) cudaEventDestroy(ev_[(size_t) il * 3 + q]);
        }
        if (!ev_.empty() && ev_.back()) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_.back());
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            cd_[c].release_gpu();
        }
        if (ev_link_) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_link_);
        }
        if (ev_in_) {
            core::OnDevice here(dev_[1]);
            cudaEventDestroy(ev_in_);
        }
        if (ev_handoff_done_) {
            core::OnDevice here(dev_[1]);
            cudaEventDestroy(ev_handoff_done_);
        }
        if (h_x_) cudaFreeHost(h_x_);
        if (h_c_) cudaFreeHost(h_c_);
    }

    bool init(std::string& err) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            peer_ = core::can_access_peer(dev_[0], dev_[1]) && core::can_access_peer(dev_[1], dev_[0]);
            if (!peer_ && dev_[0] != dev_[1]) {
                if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                    cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                    err = "out of pinned memory for the split hand-off";
                    return false;
                }
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err);
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            // Alias buffers with strictly disjoint single-stream layer lifetimes (19*C*n -> 11*C*n):
            // - kv_dev [5*C*n] is live only in Engram (before attention); x2 [4*C*n] and attn/moe [C*n] live strictly after it.
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur holds only the first attention input, consumed before the shared FFN writes sh.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, C * 5 * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
            if (ok) {
                cd.x2 = cd.kv_dev;
                cd.attn = cd.kv_dev + C * 4 * n;
                cd.moe = cd.attn;
                cd.sh = cd.cur;
                cd.sum = cd.normed;
            }
            if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
                cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
                err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
                return false;
            }
            // the host slots and rows_all start out free
            cudaEventRecord(cd.stage_host[0], cd.stage_st);
            cudaEventRecord(cd.stage_host[1], cd.stage_st);
            cudaEventRecord(cd.stage_free, st_[c]);
            const EngramInfo& en0 = m_.pack().engram;
            if (!en0.layers.empty()) {
                cd.stage_raw_bytes = (size_t) cap_ * (size_t) en0.hash.n_cols() * en0.row_bytes;
                if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                    err = "out of device memory for the Engram rows";
                    return false;
                }
            }
            cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
            for (cudaEvent_t& e : cd.wait_ev)
                if (cudaEventCreate(&e) != cudaSuccess) {
                    err = "cannot create a CUDA event";
                    return false;
                }
        }
        ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
        for (int il = 0; il < g_.n_layers; ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                    err = "deepseek41: cannot create prefill timing events";
                    return false;
                }
        }
        {
            core::OnDevice here(dev_[0]);
            if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
        }
        if (nc_ > 1) {
            {
                core::OnDevice here(dev_[0]);
                if (cudaEventCreate(&ev_link_) != cudaSuccess) ev_link_ = nullptr;
            }
            {
                core::OnDevice here(dev_[1]);
                if (cudaEventCreate(&ev_in_) != cudaSuccess) ev_in_ = nullptr;
                if (cudaEventCreateWithFlags(&ev_handoff_done_, cudaEventDisableTiming) != cudaSuccess)
                    ev_handoff_done_ = nullptr;
            }
            if (!ev_link_ || !ev_in_ || !ev_handoff_done_) {
                err = "cannot create a CUDA event";
                return false;
            }
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const model::PrefillCallbacks& callbacks,
             const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, callbacks, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                        const model::PrefillCallbacks& callbacks) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err, callbacks);
    }

    bool run_packed(const PackedSeg* segs, int n_segs, std::string& err) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        err_.clear();
        if (n_segs < 1) return true;
        int T_tot = 0;
        std::vector<int> seg_off((size_t) n_segs, 0);
        std::vector<size_t> hist_before((size_t) n_segs, 0);
        for (int s = 0; s < n_segs; ++s) {
            if (!segs[s].tokens || !segs[s].hist || segs[s].n_tokens < 1 || !segs[s].ops[0] ||
                (nc_ > 1 && !segs[s].ops[1])) {
                err = "deepseek41: invalid packed prefill segment";
                return false;
            }
            if (segs[s].pos0 == 0) {
                segs[s].hist->clear();
                for (int c = 0; c < nc_; ++c) segs[s].ops[c]->reset();
            }
            if ((int64_t) segs[s].hist->size() != segs[s].pos0) {
                err = "positions must be consecutive from 0 (the session keeps one sequence)";
                return false;
            }
            seg_off[(size_t) s] = T_tot;
            hist_before[(size_t) s] = segs[s].hist->size();
            T_tot += segs[s].n_tokens;
        }
        if (T_tot > cap_) {
            err = "deepseek41: packed prefill tokens exceed workspace capacity";
            return false;
        }
        struct MultiHistRollback {
            const PackedSeg* segs;
            int n_segs;
            const std::vector<size_t>& before;
            bool commit = false;
            ~MultiHistRollback() {
                if (!commit)
                    for (int s = 0; s < n_segs; ++s) segs[s].hist->resize(before[(size_t) s]);
            }
        } rollback{segs, n_segs, hist_before, false};

        const size_t n = (size_t) g_.n_embd;
        std::vector<int32_t> packed_tok((size_t) T_tot);
        for (int s = 0; s < n_segs; ++s) {
            std::copy_n(segs[s].tokens, segs[s].n_tokens, packed_tok.data() + seg_off[(size_t) s]);
            segs[s].hist->insert(segs[s].hist->end(), segs[s].tokens, segs[s].tokens + segs[s].n_tokens);
        }

        // Upload token embeddings for all T_tot packed tokens into cd_[0].x.
        {
            core::OnDevice here(dev_[0]);
            const int rows = prefillp::kEmbedRows;
            float* const emb = host_->embed.data();
            for (int t0 = 0; t0 < T_tot; t0 += rows) {
                const int nt = std::min(rows, T_tot - t0);
                for (int i = 0; i < nt; ++i) {
                    if (!m_.embedding_row(packed_tok[(size_t) (t0 + i)], emb + (size_t) i * n, err)) return false;
                }
                if (cudaMemcpyAsync(cd_[0].cur, emb, (size_t) nt * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]) != cudaSuccess) {
                    err = "deepseek41: packed embedding H2D failed";
                    return false;
                }
                broadcast_streams(cd_[0].cur, cd_[0].x + (size_t) t0 * kHcMult * n, nt, (int) n, st_[0]);
                if (cudaStreamSynchronize(st_[0]) != cudaSuccess) {
                    err = "deepseek41: packed embedding sync failed";
                    return false;
                }
            }
        }

        // Issue Engram reads with strictly isolated per-segment n-gram hashes (never crossing segment boundaries).
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        EngramReads cur;
        struct Close {
            PrefillImpl* s;
            EngramReads* r;
            ~Close() { s->finish_reads(*r); }
        } close_reads{this, &cur};
        if (!en.layers.empty()) {
            cur.pos0 = -1;
            cur.T = T_tot;
            cur.set = 0;
            cur.tickets.assign(en.layers.size(), {});
            cur.open.assign(en.layers.size(), 1);
            const int np = en.hash.n_gram - 1;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                std::vector<int32_t> ids((size_t) T_tot * (size_t) n_cols);
                for (int s = 0; s < n_segs; ++s) {
                    int32_t prev[8] = {0};
                    const int64_t p0 = segs[s].pos0;
                    for (int j = 0; j < np; ++j) {
                        const int64_t q = p0 - np + j;
                        prev[j] = q >= 0 ? (*segs[s].hist)[(size_t) q] : 0;
                    }
                    engram_hash(en.hash, (int) k, segs[s].tokens, segs[s].n_tokens, p0, p0 == 0 ? nullptr : prev,
                                ids.data() + (size_t) seg_off[(size_t) s] * (size_t) n_cols);
                }
                std::vector<uint32_t> rows(ids.begin(), ids.end());
                cur.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(cur, k));
            }
        }

        const int n_run = g_.n_layers;
        const int n_ffn = g_.n_layers - (dump_dir_.empty() ? 1 : 0);
        {
            std::vector<int> layer_tokens((size_t) n_ffn, T_tot);
            const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
            if (cd_[0].ffn && n0 > 0)
                cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin(), layer_tokens.begin() + (ptrdiff_t) n0));
            if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
                cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
        }

        std::vector<LayerOps::PackedAttnOp> attn_ops[2];
        for (int c = 0; c < nc_; ++c) {
            attn_ops[c].resize((size_t) n_segs);
            for (int s = 0; s < n_segs; ++s) {
                attn_ops[c][(size_t) s].ops = segs[s].ops[c];
                attn_ops[c][(size_t) s].pos0 = segs[s].pos0;
                attn_ops[c][(size_t) s].offset = seg_off[(size_t) s];
                attn_ops[c][(size_t) s].n_tokens = segs[s].n_tokens;
            }
        }

        EngramTiming timing;
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, false);
        std::vector<uint8_t> staged(en.layers.size(), 0);
        const auto next_unstaged = [&]() {
            for (size_t i : eng_order)
                if (!staged[i]) return i;
            return en.layers.size();
        };
        const auto stage_one = [&](size_t k) -> bool {
            if (!stage_engram(k, m_.card_of(en.layers[k]), T_tot, en, n_cols, cur, timing)) return false;
            staged[k] = 1;
            return true;
        };
        bool held[2] = {false, false};
        const auto stage_ahead = [&](int il) -> bool {
            const size_t nk = next_unstaged();
            if (nk >= en.layers.size() || en.layers[nk] == il) return true;
            const int c = m_.card_of(en.layers[nk]);
            if (held[c] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
            if (!stage_one(nk)) return false;
            held[c] = true;
            return true;
        };

        float* pre_prev = nullptr;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        const int K = g_.n_used;

        struct DrainOnFailure {
            PrefillImpl* owner;
            ~DrainOnFailure() { if (owner) owner->sync_streams(); }
        } drain{this};

        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        for (int il = 0; il < n_run; ++il) {
            core::progress_beat();
            core::progress_at("deepseek41 packed prefill: submitting layer", il, T_tot);
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            if (nc_ > 1 && il == xcut_ && !hand_off(T_tot, pre_prev)) {
                err = err_.empty() ? "deepseek41: packed prefill hand_off failed" : err_;
                return false;
            }
            if (!stage_ahead(il)) {
                err = err_.empty() ? "deepseek41: packed prefill Engram stage_ahead failed" : err_;
                return false;
            }
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                if (!staged[k] && !stage_one(k)) {
                    err = err_.empty() ? "deepseek41: packed prefill Engram stage failed" : err_;
                    return false;
                }
                cudaEventRecord(cd.wait_ev[2 * k], st);
                if (cudaStreamWaitEvent(st, cd.stage_ready, 0) != cudaSuccess) {
                    err = "deepseek41: packed prefill wait stage_ready failed";
                    return false;
                }
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!kvw || !gw) {
                    err = "layer " + std::to_string(il) + " has no Engram tensors";
                    return false;
                }
                const int in = n_cols * 256;
                if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T_tot, cd.kv_dev, st)))
                    for (int t0 = 0; t0 < T_tot; t0 += 8) {
                        const int nc = std::min(8, T_tot - t0);
                        dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                  (int) (5 * n), nc, st);
                    }
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T_tot, ea, cd.x, st);
                if (cudaEventRecord(cd.stage_free, st) != cudaSuccess) {
                    err = "deepseek41: packed prefill record stage_free failed";
                    return false;
                }
                held[card] = false;
                if (!stage_ahead(il)) {
                    err = err_.empty() ? "deepseek41: packed prefill Engram stage_ahead failed" : err_;
                    return false;
                }
            }

            if (cd.ffn && il < n_ffn && !cd.ffn->prime_files(il, T_tot, err)) return false;
            for (int s = 0; s < n_segs; ++s) {
                if (segs[s].layer_tap)
                    segs[s].layer_tap(il, cd.x + (size_t) seg_off[(size_t) s] * 4 * n, segs[s].n_tokens, st);
            }
            hc_mixes_prompt(cd.x, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                            wf(il, "hc_attn_base.weight"), T_tot, hca, cd.hc_ws, cd.coef_a, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T_tot, (int) n, g_.rms_eps,
                                nullptr, cd.normed, st);
            } else {
                hc_pre_first(cd, T_tot, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T_tot, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            const bool upload_pos = (il == 0) || (nc_ > 1 && il == xcut_);
            if (!op_[card]->attention_batch_packed(il, attn_ops[card].data(), n_segs, T_tot, upload_pos,
                                                   cd.normed, cd.attn, (int) n, st, err))
                return false;
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (il < n_ffn) {
                hc_post(cd.attn, cd.x, cd.coef_a, kHcCoef, T_tot, (int) n, cd.x2, st);
                float* coef_f = cd.coef_f[il & 1];
                hc_mixes_prompt(cd.x2, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), T_tot, hca, cd.hc_ws, coef_f, st);
                hc_pre_rms_norm(cd.x2, cd.coef_a, kHcCoef, wf(il, "ffn_norm.weight"), T_tot, (int) n, g_.rms_eps,
                                nullptr, cd.normed, st);
                const float* bias = wf(il, "exp_probs_b.bias");
                const float* nx = cd.normed;
                route_tokens(m_, il, nx, bias, T_tot, ra, cd.rlogits, cd.ids, cd.rw, st, T_tot >= 256 && n % 32 == 0);
                if (cd.ffn) {
                    if (!cd.ffn->prepare_routed(il, T_tot, cd.ids, st, nx, err)) return false;
                    if (!cd.ffn->routed(il, T_tot, nx, cd.ids, cd.rw, cd.moe, st, err, cd.sh)) return false;
                } else {
                    if (!op_[card]->routed_experts_batch(il, 0, T_tot, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return false;
                    if (!op_[card]->shared_expert_batch(il, 0, T_tot, nx, cd.sh, (int) n, st, err)) return false;
                }
                add(cd.moe, cd.sh, cd.sum, (int) (T_tot * n), st);
                hc_post(cd.sum, cd.x2, coef_f, kHcCoef, T_tot, (int) n, cd.x, st);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cudaStreamSynchronize(st_[c]) != cudaSuccess) {
                err = "deepseek41: packed prefill stream sync failed";
                return false;
            }
        }
        drain.owner = nullptr;
        for (int s = 0; s < n_segs; ++s) {
            if (segs[s].seg_done && !segs[s].seg_done(segs[s].n_tokens, segs[s].pos0, err)) return false;
        }
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {
            const int c = m_.card_of(en.layers[i]);
            core::OnDevice there(dev_[(size_t) c]);
            timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
        }
        float attn_ms = 0, ffn_ms = 0, all_ms = 0;
        for (int il = 0; il < n_run; ++il) {
            attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
            ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
        }
        const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
        all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
        if (nc_ > 1 && n_run > xcut_) all_ms += elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
        basalt::log::info("basalt deepseek41", "packed prefill chunk of %d tokens (%d sessions): attention %.0f ms, ffn %.0f ms, engram %.0f ms, total %.0f ms",
                          T_tot, n_segs, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, all_ms);
        rollback.commit = true;
        return true;
    }

    bool run_packed_pipeline(const std::vector<PackedMicroBatch>& batches, std::string& err) override {
        static const bool pipe_on = [] {
            const char* v = std::getenv("BASALT_PACK_PIPE");
            return !v || std::strcmp(v, "0") != 0;
        }();
        const EngramInfo& en = m_.pack().engram;
        const bool all_engram_stage0 = std::all_of(en.layers.begin(), en.layers.end(),
                                                   [&](int il) { return m_.card_of(il) == 0; });
        bool any_file_reads = false;
        {
            std::string te;
            for (int c = 0; c < nc_; ++c)
                if (const core::ExpertTier* tc = op_[c] ? op_[c]->expert_tier(te) : nullptr; tc && tc->reads_open())
                    any_file_reads = true;
        }
        const bool can_pipe = pipe_on && batches.size() >= 2 && nc_ == 2 && dev_[0] != dev_[1] && peer_ &&
                              !split_stq_[0] && !split_stq_[1] && !split_share_[0] && !split_share_[1] &&
                              dump_dir_.empty() && !any_file_reads && all_engram_stage0 &&
                              xcut_ > 0 && xcut_ < g_.n_layers;
        if (!can_pipe) {
            for (const PackedMicroBatch& b : batches)
                if (!run_packed(b.segs.data(), (int) b.segs.size(), err)) return false;
            return true;
        }

        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        err_.clear();
        const auto wall_t0 = std::chrono::steady_clock::now();

        struct HistSnap {
            std::vector<int32_t>* h = nullptr;
            size_t before = 0;
        };
        std::vector<HistSnap> snaps;
        auto track_hist = [&](std::vector<int32_t>* h) {
            for (const HistSnap& hs : snaps)
                if (hs.h == h) return;
            snaps.push_back({h, h->size()});
        };
        int grand_tokens = 0;
        int grand_segs = 0;
        const int M = (int) batches.size();
        std::vector<int> batch_T((size_t) M, 0);
        std::vector<std::vector<int>> batch_off((size_t) M);
        for (int m = 0; m < M; ++m) {
            const auto& segs = batches[(size_t) m].segs;
            if (segs.empty()) {
                err = "deepseek41: empty packed pipeline micro-batch";
                return false;
            }
            int T_m = 0;
            batch_off[(size_t) m].resize(segs.size(), 0);
            for (size_t s = 0; s < segs.size(); ++s) {
                if (!segs[s].tokens || !segs[s].hist || segs[s].n_tokens < 1 || !segs[s].ops[0] || !segs[s].ops[1]) {
                    err = "deepseek41: invalid packed pipeline segment";
                    return false;
                }
                track_hist(segs[s].hist);
                batch_off[(size_t) m][s] = T_m;
                T_m += segs[s].n_tokens;
            }
            if (T_m > cap_) {
                err = "deepseek41: packed pipeline micro-batch exceeds workspace capacity";
                return false;
            }
            batch_T[(size_t) m] = T_m;
            grand_tokens += T_m;
            grand_segs += (int) segs.size();
        }

        struct PipeHistRollback {
            const std::vector<HistSnap>& snaps;
            bool commit = false;
            ~PipeHistRollback() {
                if (!commit)
                    for (const HistSnap& hs : snaps) hs.h->resize(hs.before);
            }
        } rollback{snaps, false};

        const size_t n = (size_t) g_.n_embd;
        const int n_run = g_.n_layers;
        const int n_ffn = g_.n_layers - 1;
        const int n_cols = en.hash.n_cols();
        const int K = g_.n_used;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = K;
        ra.weight_scale = g_.weight_scale;

        struct Stage1Job {
            int m = -1;
            int T = 0;
            float* pre_prev = nullptr;
            std::vector<LayerOps::PackedAttnOp> attn_ops;
        };
        std::mutex s1_mu;
        std::condition_variable s1_cv;
        bool s1_stop = false;
        bool s1_busy = false;
        bool s1_ok = true;
        std::string s1_err;
        Stage1Job s1_job;

        auto run_stage1_body = [&](const Stage1Job& job, std::string& lerr) -> bool {
            const auto& segs = batches[(size_t) job.m].segs;
            const auto& seg_off = batch_off[(size_t) job.m];
            const int T_m = job.T;
            const int n_segs_m = (int) segs.size();
            core::OnDevice here(dev_[1]);
            Card& cd = cd_[1];
            cudaStream_t st = st_[1];
            if (cd.ffn && n_ffn > xcut_)
                cd.ffn->chunk_layers(std::vector<int>((size_t) (n_ffn - xcut_), T_m));
            float* pre_prev = job.pre_prev;
            for (int il = xcut_; il < n_run; ++il) {
                for (int s = 0; s < n_segs_m; ++s) {
                    if (segs[(size_t) s].layer_tap)
                        segs[(size_t) s].layer_tap(il, cd.x + (size_t) seg_off[(size_t) s] * 4 * n,
                                                   segs[(size_t) s].n_tokens, st);
                }
                hc_mixes_prompt(cd.x, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                                wf(il, "hc_attn_base.weight"), T_m, hca, cd.hc_ws, cd.coef_a, st);
                hc_pre_rms_norm(cd.x, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T_m, (int) n, g_.rms_eps,
                                nullptr, cd.normed, st);
                const bool upload_pos = (il == xcut_);
                if (!op_[1]->attention_batch_packed(il, job.attn_ops.data(), n_segs_m, T_m, upload_pos,
                                                    cd.normed, cd.attn, (int) n, st, lerr))
                    return false;
                if (il < n_ffn) {
                    hc_post(cd.attn, cd.x, cd.coef_a, kHcCoef, T_m, (int) n, cd.x2, st);
                    float* coef_f = cd.coef_f[il & 1];
                    hc_mixes_prompt(cd.x2, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                    wf(il, "hc_ffn_base.weight"), T_m, hca, cd.hc_ws, coef_f, st);
                    hc_pre_rms_norm(cd.x2, cd.coef_a, kHcCoef, wf(il, "ffn_norm.weight"), T_m, (int) n, g_.rms_eps,
                                    nullptr, cd.normed, st);
                    const float* bias = wf(il, "exp_probs_b.bias");
                    const float* nx = cd.normed;
                    route_tokens(m_, il, nx, bias, T_m, ra, cd.rlogits, cd.ids, cd.rw, st, T_m >= 256 && n % 32 == 0);
                    if (cd.ffn) {
                        if (!cd.ffn->prepare_routed(il, T_m, cd.ids, st, nx, lerr)) return false;
                        if (!cd.ffn->routed(il, T_m, nx, cd.ids, cd.rw, cd.moe, st, lerr, cd.sh)) return false;
                    } else {
                        if (!op_[1]->routed_experts_batch(il, 0, T_m, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, lerr))
                            return false;
                        if (!op_[1]->shared_expert_batch(il, 0, T_m, nx, cd.sh, (int) n, st, lerr)) return false;
                    }
                    add(cd.moe, cd.sh, cd.sum, (int) (T_m * n), st);
                    hc_post(cd.sum, cd.x2, coef_f, kHcCoef, T_m, (int) n, cd.x, st);
                    pre_prev = coef_f;
                }
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                lerr = "deepseek41: packed pipeline stage-1 stream sync failed";
                return false;
            }
            return true;
        };

        std::thread s1_worker([&] {
            for (;;) {
                Stage1Job job;
                {
                    std::unique_lock<std::mutex> lk(s1_mu);
                    s1_cv.wait(lk, [&] { return s1_busy || s1_stop; });
                    if (s1_stop && !s1_busy) return;
                    job = s1_job;
                }
                std::string lerr;
                const bool ok = run_stage1_body(job, lerr);
                {
                    std::lock_guard<std::mutex> lk(s1_mu);
                    s1_ok = ok;
                    if (!ok) s1_err = std::move(lerr);
                    s1_busy = false;
                }
                s1_cv.notify_one();
            }
        });

        bool s1_launched = false;
        auto wait_stage1 = [&]() -> bool {
            if (!s1_launched) return true;
            std::unique_lock<std::mutex> lk(s1_mu);
            s1_cv.wait(lk, [&] { return !s1_busy; });
            s1_launched = false;
            if (!s1_ok) {
                err = s1_err.empty() ? "deepseek41: packed pipeline stage 1 failed" : s1_err;
                return false;
            }
            return true;
        };

        struct WorkerGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            bool& stop;
            bool& busy;
            std::thread& th;
            PrefillImpl* owner;
            ~WorkerGuard() {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !busy; });
                    stop = true;
                }
                cv.notify_one();
                if (th.joinable()) th.join();
                if (owner) owner->sync_streams();
            }
        } wguard{s1_mu, s1_cv, s1_stop, s1_busy, s1_worker, this};

        std::vector<int> flushed_batches;
        auto flush_done_batch = [&](int bm) -> bool {
            for (const PackedSeg& seg : batches[(size_t) bm].segs)
                if (seg.seg_done && !seg.seg_done(seg.n_tokens, seg.pos0, err)) return false;
            return true;
        };
        auto batches_share_session = [&](int a, int b) -> bool {
            for (const PackedSeg& sa : batches[(size_t) a].segs)
                for (const PackedSeg& sb : batches[(size_t) b].segs)
                    if (sa.ops[0] == sb.ops[0]) return true;
            return false;
        };

        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, xcut_, false);
        const int pf = (xcut_ - 1) & 1;

        for (int m = 0; m < M; ++m) {
            if (m > 0 && batches_share_session(m - 1, m)) {
                if (!wait_stage1()) return false;
                for (int bm : flushed_batches)
                    if (!flush_done_batch(bm)) return false;
                flushed_batches.clear();
            }

            const auto& segs = batches[(size_t) m].segs;
            const auto& seg_off = batch_off[(size_t) m];
            const int T_m = batch_T[(size_t) m];
            const int n_segs_m = (int) segs.size();

            std::vector<int32_t> packed_tok((size_t) T_m);
            for (int s = 0; s < n_segs_m; ++s) {
                if (segs[(size_t) s].pos0 == 0) {
                    segs[(size_t) s].hist->clear();
                    segs[(size_t) s].ops[0]->reset();
                    segs[(size_t) s].ops[1]->reset();
                }
                if ((int64_t) segs[(size_t) s].hist->size() != segs[(size_t) s].pos0) {
                    err = "positions must be consecutive from 0 (the session keeps one sequence)";
                    return false;
                }
                std::copy_n(segs[(size_t) s].tokens, segs[(size_t) s].n_tokens,
                            packed_tok.data() + seg_off[(size_t) s]);
                segs[(size_t) s].hist->insert(segs[(size_t) s].hist->end(), segs[(size_t) s].tokens,
                                              segs[(size_t) s].tokens + segs[(size_t) s].n_tokens);
            }

            EngramReads cur;
            struct CloseCur {
                PrefillImpl* s;
                EngramReads* r;
                ~CloseCur() { s->finish_reads(*r); }
            } close_cur{this, &cur};
            if (!en.layers.empty()) {
                cur.pos0 = -1;
                cur.T = T_m;
                cur.set = 0;
                cur.tickets.assign(en.layers.size(), {});
                cur.open.assign(en.layers.size(), 1);
                const int np = en.hash.n_gram - 1;
                for (size_t k = 0; k < en.layers.size(); ++k) {
                    std::vector<int32_t> ids((size_t) T_m * (size_t) n_cols);
                    for (int s = 0; s < n_segs_m; ++s) {
                        int32_t prev[8] = {0};
                        const int64_t p0 = segs[(size_t) s].pos0;
                        for (int j = 0; j < np; ++j) {
                            const int64_t q = p0 - np + j;
                            prev[j] = q >= 0 ? (*segs[(size_t) s].hist)[(size_t) q] : 0;
                        }
                        engram_hash(en.hash, (int) k, segs[(size_t) s].tokens, segs[(size_t) s].n_tokens, p0,
                                    p0 == 0 ? nullptr : prev, ids.data() + (size_t) seg_off[(size_t) s] * (size_t) n_cols);
                    }
                    std::vector<uint32_t> rows(ids.begin(), ids.end());
                    cur.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(cur, k));
                }
            }

            {
                core::OnDevice here(dev_[0]);
                const int rows = prefillp::kEmbedRows;
                float* const emb = host_->embed.data();
                bool waited_handoff = !s1_launched;
                for (int t0 = 0; t0 < T_m; t0 += rows) {
                    const int nt = std::min(rows, T_m - t0);
                    for (int i = 0; i < nt; ++i)
                        if (!m_.embedding_row(packed_tok[(size_t) (t0 + i)], emb + (size_t) i * n, err)) return false;
                    if (!waited_handoff) {
                        if (cudaStreamWaitEvent(st_[0], ev_handoff_done_, 0) != cudaSuccess) {
                            err = "deepseek41: packed pipeline wait ev_handoff_done failed";
                            return false;
                        }
                        waited_handoff = true;
                    }
                    if (cudaMemcpyAsync(cd_[0].cur, emb, (size_t) nt * n * sizeof(float), cudaMemcpyHostToDevice,
                                        st_[0]) != cudaSuccess) {
                        err = "deepseek41: packed pipeline embedding H2D failed";
                        return false;
                    }
                    broadcast_streams(cd_[0].cur, cd_[0].x + (size_t) t0 * kHcMult * n, nt, (int) n, st_[0]);
                    if (cudaStreamSynchronize(st_[0]) != cudaSuccess) {
                        err = "deepseek41: packed pipeline embedding sync failed";
                        return false;
                    }
                }
                if (cd_[0].ffn) cd_[0].ffn->chunk_layers(std::vector<int>((size_t) xcut_, T_m));
            }

            std::vector<LayerOps::PackedAttnOp> attn_ops0((size_t) n_segs_m), attn_ops1((size_t) n_segs_m);
            for (int s = 0; s < n_segs_m; ++s) {
                attn_ops0[(size_t) s] = {segs[(size_t) s].ops[0], segs[(size_t) s].pos0, seg_off[(size_t) s],
                                         segs[(size_t) s].n_tokens};
                attn_ops1[(size_t) s] = {segs[(size_t) s].ops[1], segs[(size_t) s].pos0, seg_off[(size_t) s],
                                         segs[(size_t) s].n_tokens};
            }

            EngramTiming timing;
            std::vector<uint8_t> staged(en.layers.size(), 0);
            const auto next_unstaged = [&]() {
                for (size_t i : eng_order)
                    if (!staged[i]) return i;
                return en.layers.size();
            };
            const auto stage_one = [&](size_t k) -> bool {
                if (!stage_engram(k, 0, T_m, en, n_cols, cur, timing)) return false;
                staged[k] = 1;
                return true;
            };
            bool held0 = false;
            const auto stage_ahead = [&](int il) -> bool {
                const size_t nk = next_unstaged();
                if (nk >= en.layers.size() || en.layers[nk] == il) return true;
                if (held0 || !m_.engram_reader().ready(cur.tickets[nk])) return true;
                if (!stage_one(nk)) return false;
                held0 = true;
                return true;
            };

            float* pre_prev0 = nullptr;
            {
                core::OnDevice here(dev_[0]);
                Card& cd = cd_[0];
                cudaStream_t st = st_[0];
                for (int il = 0; il < xcut_; ++il) {
                    core::progress_beat();
                    core::progress_at("deepseek41 packed pipeline stage 0: layer", il, T_m);
                    if (!stage_ahead(il)) {
                        err = err_.empty() ? "deepseek41: packed pipeline Engram stage_ahead failed" : err_;
                        return false;
                    }
                    for (size_t k = 0; k < en.layers.size(); ++k) {
                        if (en.layers[k] != il) continue;
                        if (!staged[k] && !stage_one(k)) {
                            err = err_.empty() ? "deepseek41: packed pipeline Engram stage failed" : err_;
                            return false;
                        }
                        if (cudaStreamWaitEvent(st, cd.stage_ready, 0) != cudaSuccess) {
                            err = "deepseek41: packed pipeline wait stage_ready failed";
                            return false;
                        }
                        const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                        const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                        if (!kvw || !gw) {
                            err = "layer " + std::to_string(il) + " has no Engram tensors";
                            return false;
                        }
                        const int in = n_cols * 256;
                        if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T_m,
                                                           cd.kv_dev, st)))
                            for (int t0 = 0; t0 < T_m; t0 += 8) {
                                const int nc = std::min(8, T_m - t0);
                                dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n,
                                          in, (int) (5 * n), nc, st);
                            }
                        EngramArgs ea;
                        ea.n_embd = (int) n;
                        engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T_m, ea, cd.x, st);
                        if (cudaEventRecord(cd.stage_free, st) != cudaSuccess) {
                            err = "deepseek41: packed pipeline record stage_free failed";
                            return false;
                        }
                        held0 = false;
                        if (!stage_ahead(il)) {
                            err = err_.empty() ? "deepseek41: packed pipeline Engram stage_ahead failed" : err_;
                            return false;
                        }
                    }

                    for (int s = 0; s < n_segs_m; ++s) {
                        if (segs[(size_t) s].layer_tap)
                            segs[(size_t) s].layer_tap(il, cd.x + (size_t) seg_off[(size_t) s] * 4 * n,
                                                       segs[(size_t) s].n_tokens, st);
                    }
                    hc_mixes_prompt(cd.x, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                                    wf(il, "hc_attn_base.weight"), T_m, hca, cd.hc_ws, cd.coef_a, st);
                    if (pre_prev0) {
                        hc_pre_rms_norm(cd.x, pre_prev0, kHcCoef, wf(il, "attn_norm.weight"), T_m, (int) n, g_.rms_eps,
                                        nullptr, cd.normed, st);
                    } else {
                        hc_pre_first(cd, T_m, n, st);
                        rms_norm(cd.cur, wf(il, "attn_norm.weight"), T_m, (int) n, g_.rms_eps, cd.normed, st);
                    }
                    if (!op_[0]->attention_batch_packed(il, attn_ops0.data(), n_segs_m, T_m, il == 0,
                                                        cd.normed, cd.attn, (int) n, st, err))
                        return false;
                    hc_post(cd.attn, cd.x, cd.coef_a, kHcCoef, T_m, (int) n, cd.x2, st);
                    float* coef_f = cd.coef_f[il & 1];
                    hc_mixes_prompt(cd.x2, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                    wf(il, "hc_ffn_base.weight"), T_m, hca, cd.hc_ws, coef_f, st);
                    hc_pre_rms_norm(cd.x2, cd.coef_a, kHcCoef, wf(il, "ffn_norm.weight"), T_m, (int) n, g_.rms_eps,
                                    nullptr, cd.normed, st);
                    const float* bias = wf(il, "exp_probs_b.bias");
                    const float* nx = cd.normed;
                    route_tokens(m_, il, nx, bias, T_m, ra, cd.rlogits, cd.ids, cd.rw, st, T_m >= 256 && n % 32 == 0);
                    if (cd.ffn) {
                        if (!cd.ffn->prepare_routed(il, T_m, cd.ids, st, nx, err)) return false;
                        if (!cd.ffn->routed(il, T_m, nx, cd.ids, cd.rw, cd.moe, st, err, cd.sh)) return false;
                    } else {
                        if (!op_[0]->routed_experts_batch(il, 0, T_m, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err))
                            return false;
                        if (!op_[0]->shared_expert_batch(il, 0, T_m, nx, cd.sh, (int) n, st, err)) return false;
                    }
                    add(cd.moe, cd.sh, cd.sum, (int) (T_m * n), st);
                    hc_post(cd.sum, cd.x2, coef_f, kHcCoef, T_m, (int) n, cd.x, st);
                    pre_prev0 = coef_f;
                }
                if (cudaEventRecord(ev_link_, st) != cudaSuccess) {
                    err = "deepseek41: packed pipeline record ev_link failed";
                    return false;
                }
            }

            if (!wait_stage1()) return false;

            {
                core::OnDevice here(dev_[1]);
                const size_t xb = (size_t) T_m * kHcMult * n * sizeof(float);
                const size_t czb = (size_t) T_m * kHcCoef * sizeof(float);
                if (cudaStreamWaitEvent(st_[1], ev_link_, 0) != cudaSuccess ||
                    cudaMemcpyPeerAsync(cd_[1].x, dev_[1], cd_[0].x, dev_[0], xb, st_[1]) != cudaSuccess ||
                    cudaMemcpyPeerAsync(cd_[1].coef_f[pf], dev_[1], cd_[0].coef_f[pf], dev_[0], czb, st_[1]) !=
                        cudaSuccess ||
                    cudaEventRecord(ev_handoff_done_, st_[1]) != cudaSuccess) {
                    err = "deepseek41: packed pipeline P2P handoff failed";
                    return false;
                }
            }

            {
                std::lock_guard<std::mutex> lk(s1_mu);
                s1_job.m = m;
                s1_job.T = T_m;
                s1_job.pre_prev = cd_[1].coef_f[pf];
                s1_job.attn_ops = std::move(attn_ops1);
                s1_busy = true;
            }
            s1_launched = true;
            s1_cv.notify_one();
            flushed_batches.push_back(m);
        }

        if (!wait_stage1()) return false;
        {
            core::OnDevice here(dev_[0]);
            if (cudaStreamSynchronize(st_[0]) != cudaSuccess) {
                err = "deepseek41: packed pipeline stage-0 final sync failed";
                return false;
            }
        }
        wguard.owner = nullptr;
        for (int bm : flushed_batches)
            if (!flush_done_batch(bm)) return false;

        const double wall_ms = ms_since(wall_t0, std::chrono::steady_clock::now());
        basalt::log::info("basalt deepseek41",
                          "packed pipelined prefill: %d tokens across %d micro-batches (%d sessions) in %.0f ms (%.0f tok/s)",
                          grand_tokens, M, grand_segs, wall_ms, wall_ms > 0.0 ? (double) grand_tokens * 1000.0 / wall_ms : 0.0);
        rollback.commit = true;
        return true;
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens, bool allow_skip = true) override {
        if (nc_ < 2 || dev_[0] == dev_[1] || total_tokens < kMinSplitShareTokens) return;
        if (split_share_[0] || split_share_[1] || split_stq_[0] || split_stq_[1]) {
            if (!split_share_skip_ || allow_skip) return;
            close_split_shares();
        }
        const size_t slot = m_.prompt_host().slot;
        if (slot == 0) return;
        bool all_exl3 = !m_.pack().experts.empty();
        bool any_exl3 = false;
        uint64_t max_stq_blob[2] = {0, 0};
        for (size_t il = 0; il < m_.pack().experts.size(); ++il) {
            const ExpertLayer& e = m_.pack().experts[il];
            bool exl3 = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
            if (!exl3)
                for (int t : e.expert_gu_type)
                    if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { exl3 = true; break; }
            if (exl3) {
                any_exl3 = true;
                const int c = m_.card_of((int) il);
                for (int i = 0; i < g_.n_expert; ++i)
                    max_stq_blob[(size_t) c] = std::max<uint64_t>(max_stq_blob[(size_t) c], e.blob_size(i));
            } else {
                all_exl3 = false;
            }
        }
        const double macs = 3.0 * (double) g_.n_embd * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(dev_[0]), core::device_rates(dev_[1])};
        prefill::ShareRates rates[2]{};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            rates[c].link0 = rm.link_bytes;
            rates[c].link1 = rp.link_bytes;
            rates[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = rm.sm_hz;
        }
        uint64_t floor_c[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
        }
        if (any_exl3) {
            const int max_t = std::min(cap_, total_tokens);
            for (int c = 0; c < 2; ++c) {
                if (max_stq_blob[c] == 0) continue;
                std::string te;
                if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer()) continue;
                const int p = 1 - c;
                StqPeerPrefill::Dims d;
                d.main_device = dev_[c];
                d.peer_device = dev_[p];
                d.n_embd = g_.n_embd;
                d.n_ff = g_.n_ff_exp;
                d.max_tokens = max_t;
                d.max_rows = (int64_t) max_t * g_.n_used;
                d.max_blob_bytes = (size_t) max_stq_blob[c];
                d.peer_reserve_bytes = std::max(kSplitShareHeadroom, floor_c[p]);
                d.enable_reduce = true;
                d.allow_fp16_x = true;
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string ignore;
                if (!sp->open(d, ignore)) continue;
                split_stq_[c] = std::move(sp);
                if (cd_[c].ffn) cd_[c].ffn->set_split_stq(split_stq_[c].get(), rates[c]);
            }
            if (split_stq_[0] || split_stq_[1])
                basalt::log::info("basalt deepseek41",
                                  "split prompt StqPeerPrefill: card 0->1 %s%s, card 1->0 %s%s (up to %d tokens)",
                                  split_stq_[0] ? "active" : "off",
                                  (split_stq_[0] && split_stq_[0]->has_reduce()) ? "+reduce" : "",
                                  split_stq_[1] ? "active" : "off",
                                  (split_stq_[1] && split_stq_[1]->has_reduce()) ? "+reduce" : "", max_t);
        }
        if (all_exl3) return;
        const int max_t = std::min(cap_, total_tokens);
        const int yl = allow_skip ? skip_layer() : -1;
        const int64_t past_yl = yl > 0 ? (int64_t) (g_.n_layers - yl) * (kWindow - 1) + kWindow : (int64_t) cap_;
        int max_t_c[2] = {max_t, max_t};
        uint64_t ahead_need[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            if (yl > 0 && m_.tier_lo(c) >= yl)
                max_t_c[c] = std::min<int>(max_t, (int) std::min<int64_t>(cap_, past_yl));
            if ((int64_t) max_t_c[c] * (int64_t) g_.n_used >= prefillp::kAheadPairs)
                ahead_need[c] = prefillp::ahead_bytes(m_.prompt_dims());
        }
        const auto make_dims = [&](int lexp, int lrows, int bufs, int stage_bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_embd;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = lexp;
            d.launch_rows = lrows;
            d.stage_bufs = stage_bufs;
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = basalt::prefill::mmq::q8_bytes(cap_, g_.n_embd);
            d.max_tokens = cap_;
            d.max_rows = (int64_t) cap_ * g_.n_used;
            d.n_expert = g_.n_expert;
            return d;
        };
        const auto try_open = [&](int c, int lexp, int lrows, int bufs) -> bool {
            const int p = 1 - c;
            const uint64_t base_peer_keep = ahead_need[p] + std::max(kSplitShareHeadroom, floor_c[p]);
            const uint64_t need_main = basalt::prefill::mmq::q8_bytes(2048, g_.n_embd) + ahead_need[c] +
                                       std::max(kSplitShareHeadroom, floor_c[c]);
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev_[p], free_p, tot, why) || !core::device_memory(dev_[c], free_m, tot, why) ||
                free_m < need_main)
                return false;
            const int min_sb = std::min(bufs, 2);
            const prefill::PeerShare::Dims d0 = make_dims(lexp, lrows, bufs, 0), d1 = make_dims(lexp, lrows, bufs, 1);
            const uint64_t per_sb = prefill::PeerShare::peer_bytes(d1) - prefill::PeerShare::peer_bytes(d0);
            const uint64_t acc_keep = (uint64_t) max_t_c[c] * (uint64_t) g_.n_embd * 4 + (32ull << 20);
            const uint64_t fixed_p = prefill::PeerShare::peer_bytes(d0) + base_peer_keep;
            int sb = min_sb;
            if (per_sb > 0 && free_p > fixed_p + acc_keep + (uint64_t) min_sb * per_sb) {
                const DevTensor* qb = m_.tensor(m_.tier_lo(c), "attn_q_b.weight");
                const double pre_cyc = (qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8 : prefillp::kPreRouteCycles;
                const double lead_s = rates[c].sm_hz0 > 0 ? (double) max_t_c[c] * pre_cyc / rates[c].sm_hz0 : 0.0;
                const int lead_g = (d1.group_bytes > 0 && rates[c].link1 > 0)
                                       ? (int) std::ceil(lead_s * rates[c].link1 / (double) d1.group_bytes) + 2 : min_sb;
                const int max_sb = std::max(min_sb, std::min(prefill::PeerShare::kMaxStageBufs, (g_.n_expert + lexp - 1) / lexp));
                const int room_g = (int) std::min<uint64_t>((free_p - fixed_p - acc_keep) / per_sb, (uint64_t) max_sb);
                sb = std::clamp(std::min(lead_g, room_g), min_sb, max_sb);
            }
            const prefill::PeerShare::Dims d = make_dims(lexp, lrows, bufs, sb);
            if (free_p < prefill::PeerShare::peer_bytes(d) + base_peer_keep) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev_[c], dev_[p], d, ignore)) return false;
            split_share_[c] = std::move(sh);
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(split_share_[c].get(), rates[c]);
            return true;
        };
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (!try_open(c, 6, 2048, 3)) (void) try_open(c, 6, 1024, 2);
        }
        split_share_skip_ = allow_skip;
        if (split_share_[0] || split_share_[1])
            basalt::log::info("basalt deepseek41", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_);
    }

    void close_split_shares() override {
        if (!split_share_[0] && !split_share_[1] && !split_stq_[0] && !split_stq_[1]) return;
        sync_streams();
        for (int c = 0; c < nc_; ++c) {
            if (cd_[c].ffn) {
                cd_[c].ffn->set_split_share(nullptr, {});
                cd_[c].ffn->set_split_stq(nullptr, {});
            }
        }
        split_share_[0].reset();
        split_share_[1].reset();
        split_stq_[0].reset();
        split_stq_[1].reset();
        split_share_skip_ = false;
    }

    int capacity() const override { return cap_; }

    void detach() override {
        sync_streams();
        close_split_shares();
        cancel_ahead();
        layer_tap = {};
        chunk_done = {};
        cut_ = 0;
        left_rows_ = false;
        err_.clear();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
            if (cd_[c].ffn) cd_[c].ffn->detach();
            if (cd_[c].batch_open && op_[c]) op_[c]->close_batch();
            cd_[c].batch_open = false;
            op_[c] = nullptr;
            st_[c] = nullptr;
        }
    }

    bool rebind(LayerOps* const ops[2], void* const stream[2], std::string& err) override {
        if (op_[0] == ops[0] && st_[0] == (cudaStream_t) stream[0] &&
            (nc_ < 2 || (op_[1] == ops[1] && st_[1] == (cudaStream_t) stream[1])) &&
            cd_[0].batch_open && (nc_ < 2 || cd_[1].batch_open)) return true;
        detach();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            if (cd_[c].ffn && !cd_[c].ffn->rebind(*op_[c], err)) {
                detach();
                return false;
            }
            cd_[c].batch_open = op_[c]->open_batch(cap_, err);
            if (!cd_[c].batch_open) {
                detach();
                return false;
            }
            if (cd_[c].stage_free) cudaEventRecord(cd_[c].stage_free, st_[c]);
        }
        return true;
    }

    bool left_rows() const override { return left_rows_; }

    // The first ratio-1 layer when it is the last to own compressed rows and no Engram sits past it, else -1.
    int skip_layer() const {
        if (!m_.tiers().prompt_skip) return -1;
        int yl = -1;
        for (int il = 0; il < g_.n_layers && yl < 0; ++il)
            if (g_.compress_ratio[(size_t) il] == 1) yl = il;
        if (yl <= 0) return -1;
        for (int il = yl; il < g_.n_layers; ++il)
            if (g_.compress_ratio[(size_t) il] != 1) return -1;
        for (int l : m_.pack().engram.layers)
            if (l >= yl) return -1;
        return yl;
    }

    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const model::PrefillCallbacks& callbacks,
                  const int32_t* next_tokens = nullptr, int next_n = 0) {
        if (pos0 == 0) {
            cancel_ahead();
            hist.clear();
            for (int c = 0; c < nc_; ++c) op_[c]->reset();
        }
        if ((int64_t) hist.size() != pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        for (int off = 0; off < n; off += cap_) {
            const int T = std::min(cap_, n - off);
            err_.clear();
            const int rem = n - off - T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (tokens) {
                if (rem > 0) {
                    next_ptr = tokens + off + T;
                    next_T = std::min(cap_, rem);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            }
            core::progress_at("deepseek41 prefill: preparing chunk from token", pos0 + off);
            // Queued layer ticks borrow this call's live callback until the streams finish.
            struct DrainOnFailure {
                PrefillImpl* owner;
                ~DrainOnFailure() { if (owner) owner->sync_streams(); }
            } drain{this};
            if (!chunk(tokens ? tokens + off : nullptr, embd ? embd + (size_t) off * g_.n_embd : nullptr, T, pos0 + off,
                       off, hist, next_ptr, next_T, callbacks.live)) {
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            drain.owner = nullptr;
            if (callbacks.progress) callbacks.progress(off + T);
            if (callbacks.stop && callbacks.stop()) {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                break;
            }
        }
        return true;
    }

private:
    using EngramReads = prefill_detail::EngramReads;
    using EngramTiming = prefill_detail::EngramTiming;

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Reads into the set `other` does not hold.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        finish_reads(r);
        r.pos0 = pos0;
        r.T = T;
        r.hash = prefill_detail::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        r.set = other.set == 0 ? 1 : 0;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 1);
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            std::vector<int32_t> ids((size_t) T * n_cols);
            engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
            std::vector<uint32_t> rows(ids.begin(), ids.end());
            r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
        }
    }

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32`)
    // crosses as its own bytes and is dequantized there; any other expands on the CPU into two pinned pieces, a piece's
    // slot refilled only once its own copy is done. The layer's stream waits on stage_ready where it reads the rows;
    // the work waits on stage_free, the previous user of rows_all.
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t) {
        Card& cd = cd_[(size_t) card];
        core::OnDevice here(dev_[(size_t) card]);
        const size_t nr = (size_t) T * (size_t) n_cols;
        const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;   // rows one host piece holds
        float* const base = host_->engram_rows;
        cur.open[k] = 0;
        const auto io0 = std::chrono::steady_clock::now();
        if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
        t.io += ms_since(io0, std::chrono::steady_clock::now());
        const size_t raw_bytes = nr * en.row_bytes;
        DS_CUDA(cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0));
        if (nr > 0 && en.type == kEngramMxfp8 && en.row_values == 256 && en.row_bytes == 264 &&
            raw_bytes <= cd.stage_raw_bytes) {
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            dequant_engram_mxfp8_f32(cd.stage_raw, (int64_t) nr * 8, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        if (nr > 0 && en.row_values == 256 && en.row_bytes == kernels::iq_row_bytes(en.type, 256) &&
            kernels::embed_type_supported(en.type) && raw_bytes <= cd.stage_raw_bytes) {
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
            const size_t np = std::min(piece, nr - p0);
            float* const rows_f = base + (q & 1) * piece * 256;
            const auto slot0 = std::chrono::steady_clock::now();
            DS_CUDA(cudaEventSynchronize(cd.stage_host[q & 1]));
            auto dequant = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    engram_row_f32(en.type, en.row_values, raw(cur, k) + (p0 + r) * en.row_bytes, rows_f + r * 256);
            };
            const auto dq0 = std::chrono::steady_clock::now();
            {
                std::vector<std::thread> th;
                const size_t step = np / kEngramThreads + 1;
                for (size_t r0 = step; r0 < np; r0 += step) th.emplace_back(dequant, r0, std::min(np, r0 + step));
                dequant(0, std::min(np, step));
                for (std::thread& th0 : th) th0.join();
            }
            const auto dq1 = std::chrono::steady_clock::now();
            t.dequant += ms_since(dq0, dq1);
            DS_CUDA(cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float), cudaMemcpyHostToDevice,
                                    cd.stage_st));
            DS_CUDA(cudaEventRecord(cd.stage_host[q & 1], cd.stage_st));
            t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
        }
        DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
        return true;
    }

    std::vector<prefill_detail::Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    static constexpr size_t kEngramThreads = 8;

    using Card = prefill_detail::Card;

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        for (int c = 0; c < nc_; ++c) {
            if (!st_[c]) continue;
            core::OnDevice here(dev_[c]);
            cudaStreamSynchronize(st_[c]);
        }
    }

    // The chunk's rows and the last FFN's pre-mix cross to card 1, which runs layer `xcut_` on from here: over the
    // peer link where the cards reach each other's memory, or on one device (--diag-gpu-same) as a plain
    // device-to-device copy behind card 0's stream, or through pinned staging when neither works. Card 0's part is
    // whole before the copy starts; the chunk syncs both streams at its end, so the staging is free again next chunk.
    bool hand_off(int T, float*& pre_prev) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) T * kHcMult * n * sizeof(float), czb = (size_t) T * kHcCoef * sizeof(float);
        Card& a = cd_[0];
        Card& b = cd_[1];
        const int pf = (xcut_ - 1) & 1;   // the parity of the layer whose FFN mix card 0 last wrote
        float* const ca = a.coef_f[pf];
        float* const cb = b.coef_f[pf];
        if (peer_ || dev_[0] == dev_[1]) {
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaEventRecord(ev_link_, st_[0]));   // card 0's part, queued to here
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaStreamWaitEvent(st_[1], ev_link_, 0));
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));   // card 1's part of the chunk starts here
            for (int q = 0; q < 2; ++q) {
                const float* src = q ? ca : a.x;
                float* dst = q ? cb : b.x;
                const size_t bytes = q ? czb : xb;
                if (peer_)
                    DS_CUDA(cudaMemcpyPeerAsync(dst, dev_[1], src, dev_[0], bytes, st_[1]));
                else
                    DS_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_[1]));
            }
        } else {   // no link: out to pinned staging, drained, then in on card 1's stream
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaMemcpyAsync(h_x_, a.x, xb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaMemcpyAsync(h_c_, ca, czb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaStreamSynchronize(st_[0]));   // the staging is whole before card 1 reads it
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));
            DS_CUDA(cudaMemcpyAsync(b.x, h_x_, xb, cudaMemcpyHostToDevice, st_[1]));
            DS_CUDA(cudaMemcpyAsync(cb, h_c_, czb, cudaMemcpyHostToDevice, st_[1]));
        }
        pre_prev = cb;   // card 1 reads its own copy of the mix
        return true;
    }

    // `embd` set: the chunk is input embeddings, not tokens (picture rows).
    // `next` and `next_T`: the chunk after this one, whose Engram reads start now.
    bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T, const std::function<void(int)>& live) {
        const size_t n = (size_t) g_.n_embd;
        std::string err;
        const std::vector<int32_t> dead((size_t) (embd ? T : 0), -1);
        const int32_t* tokens = embd ? dead.data() : tokens_in;
        const size_t hist_before = hist.size();
        struct HistRollback {
            std::vector<int32_t>& h;
            size_t before;
            bool commit = false;
            ~HistRollback() {
                if (!commit) h.resize(before);
            }
        } rollback{hist, hist_before, false};

        // cur is free until the first layer. Upload each row once and expand it into x on the same stream.
        {
            core::OnDevice here(dev_[0]);
            const int rows = prefillp::kEmbedRows;
            float* const emb = host_->embed.data();
            for (int t0 = 0; t0 < T; t0 += rows) {
                const int nt = std::min(rows, T - t0);
                for (int i = 0; i < nt; ++i) {
                    const int t = t0 + i;
                    float* row = emb + (size_t) i * n;
                    if (embd) std::copy(embd + (size_t) t * n, embd + (size_t) (t + 1) * n, row);
                    else if (!m_.embedding_row(tokens[t], row, err)) return fail(err);
                }
                DS_CUDA(cudaMemcpyAsync(cd_[0].cur, emb, (size_t) nt * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
                broadcast_streams(cd_[0].cur, cd_[0].x + (size_t) t0 * kHcMult * n, nt, (int) n, st_[0]);
                DS_CUDA(cudaStreamSynchronize(st_[0]));
            }
        }
        hist.insert(hist.end(), tokens, tokens + T);

        // Engram rows for every Engram layer: this chunk's were requested a chunk ago, so their SSD reads overlapped it
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        EngramReads cur;
        struct Close {
            PrefillImpl* s;
            EngramReads* r;
            ~Close() { s->finish_reads(*r); }
        } close_reads{this, &cur};
        if (!en.layers.empty() && !embd) {
            const uint64_t cur_hash = prefill_detail::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
            if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
                cur = std::move(ahead_);
                ahead_ = EngramReads{};
            } else {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                issue_reads(cur, ahead_, tokens, T, pos0, hist);
            }
            if (next && next_T > 0) issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
        }

        // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
        const int yl = skip_layer();
        const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
        const int n_run = cut == T ? yl + 1 : g_.n_layers;
        // Nothing reads what leaves the last layer here (the prompt's last token runs as a decode step): once its
        // attention has written the cache, the chunk is done. A dump still gets all of it.
        const int n_ffn = cut == T ? yl : g_.n_layers - (dump_dir_.empty() ? 1 : 0);
        {
            std::vector<int> layer_tokens((size_t) n_ffn);
            for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
            // the FFNs take their card's layers in its order: card 0's entries are layer 0 up, card 1's the cut up
            const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
            if (cd_[0].ffn && n0 > 0)
                cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin(), layer_tokens.begin() + (ptrdiff_t) n0));
            if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
                cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
        }

        EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
        // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
        // Picture rows (`embd != nullptr`) skip Engram completely, so none are staged or timed.
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
        std::vector<uint8_t> staged(en.layers.size(), 0);
        const auto next_unstaged = [&]() {
            for (size_t i : eng_order)
                if (!staged[i]) return i;
            return en.layers.size();
        };
        const auto stage_one = [&](size_t k) -> bool {
            if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing)) return false;
            staged[k] = 1;
            return true;
        };
        // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
        // once the staged one has been used, or its copies would land under the layer still reading them.
        bool held[2] = {false, false};
        const auto stage_ahead = [&](int il) -> bool {
            const size_t nk = next_unstaged();
            if (nk >= en.layers.size() || en.layers[nk] == il) return true;
            const int c = m_.card_of(en.layers[nk]);
            if (held[c] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
            if (!stage_one(nk)) return false;
            held[c] = true;
            return true;
        };
        float* pre_prev = nullptr;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        const int K = g_.n_used;

        // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
        // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
        ticks_.resize((size_t) n_run);
        for (int il = 0; il < n_run; ++il) {
            core::progress_at("deepseek41 prefill: submitting layer", il, pos0);
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            if (nc_ > 1 && il == xcut_ && !hand_off(T, pre_prev)) return false;   // the layers from here run on card 1
            // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
            // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
            if (!embd && !stage_ahead(il)) return false;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il || embd) continue;   // picture rows get no Engram contribution
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                cudaEventRecord(cd.wait_ev[2 * k], st);
                DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                const int in = n_cols * 256;
                if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nc = std::min(8, T - t0);
                    dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                             (int) (5 * n), nc, st);
                }
                op_[card]->adapt_chunk(il, At::Engram, cd.rows_all, cd.kv_dev, T, st);
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T, ea, cd.x, st);
                DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
                held[card] = false;
                if (!stage_ahead(il)) return false;
            }

            // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
            const int r0 = yl > 0 && il > yl ? cut : 0;
            const int r1 = yl > 0 && il >= yl ? cut : 0;
            const int Ta = T - r0, Tf = T - r1;
            if (cd.ffn && il < n_ffn && !cd.ffn->prime_files(il, Tf, err)) return fail(err);
            if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
            // attention sublayer
            hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                            wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r0 * n, st);
            } else {
                hc_pre_first(cd, T, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
            if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n, cd.attn + (size_t) r1 * n, (int) n, st, err))
                return fail(err);
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (Tf > 0 && il < n_ffn) {
                dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
                hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x2 + (size_t) r1 * 4 * n, st);

                // FFN sublayer
                float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
                hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
                hc_pre_rms_norm(cd.x2 + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r1 * n, st);
                // picture rows select experts with the image bias
                const float* bias = embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
                if (!bias) bias = wf(il, "exp_probs_b.bias");
                const float* nx = cd.normed + (size_t) r1 * n;
                route_tokens(m_, il, nx, bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st, Tf >= 256 && n % 32 == 0);
                if (cd.ffn) {
                    if (!cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx, err)) return fail(err);
                    if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err, cd.sh)) return fail(err);
                } else {
                    if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                    if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
                }
                dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
                dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
                add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
                hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
                op_[card]->adapt_chunk(il, At::Stream, cd.x + (size_t) r1 * 4 * n, cd.x + (size_t) r1 * 4 * n, Tf, st);
                dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
            if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
                ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
                DS_CUDA(cudaLaunchHostFunc(st, &prefill_detail::tick, &ticks_[(size_t) il]));
            }
        }
        for (int c = 0; c < nc_; ++c) {
            core::progress_at("deepseek41 prefill: waiting for CUDA device", dev_[c], pos0);
            DS_CUDA(cudaStreamSynchronize(st_[c]));
        }
        core::progress_at("deepseek41 prefill: finishing chunk from token", pos0);
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
            const int c = m_.card_of(en.layers[i]);
            core::OnDevice there(dev_[(size_t) c]);
            timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
        }
        if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
        {
            float attn_ms = 0, ffn_ms = 0, all_ms = 0;
            for (int il = 0; il < n_run; ++il) {
                attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
                ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
            }
            // the whole is each card's span, end to end; events only time across one card's timeline
            const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
            all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
            // the first layer also carries the one-time tier load; the rest scale to a whole pass
            float rest_ms = all_ms;
            if (last0 > 0) rest_ms = elapsed_ms(ev_[2], ev_[(size_t) last0 * 3 + 2]);
            if (nc_ > 1 && n_run > xcut_) {
                const float t = elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
                all_ms += t;
                rest_ms += t;
            }
            const float pass_ms = n_run > 1 ? rest_ms * (float) n_run / (float) (n_run - 1) : all_ms;
            char far_note[48] = "";   // not `far`: a macro on Windows
            if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
            basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                         "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                         T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                         timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
        }
        rollback.commit = true;
        return true;
    }

    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
        prefill_detail::dump_rows_to_dir(dump_dir_, name, layer, pos0, T, dev, width, dev_[card], st_[card]);
    }

    // First layer: the collapse input is the stream 0 of each token.
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st) {
        cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, 4 * n * sizeof(float), n * sizeof(float), (size_t) T,
                          cudaMemcpyDeviceToDevice, st);
    }

    DsModel& m_;
    const Geometry& g_;
    int cap_;
    int nc_ = 1;      // the cards the run divides its layers over
    int xcut_ = 0;    // the first layer card 1 runs
    bool peer_ = false;   // the cards can copy to each other's memory directly
    LayerOps* op_[2] = {nullptr, nullptr};
    cudaStream_t st_[2] = {nullptr, nullptr};
    int dev_[2] = {0, 0};
    Card cd_[2];
    std::unique_ptr<prefill::PeerShare> split_share_[2];   // [0]: card 0->1, [1]: card 1->0 temporary prompt helpers
    bool split_share_skip_ = false;
    std::unique_ptr<StqPeerPrefill> split_stq_[2];         // [0]: card 0->1, [1]: card 1->0 temporary STQ prompt helpers
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_ = nullptr;   // card 0's part, queued to the hand-off (recorded on card 0)
    cudaEvent_t ev_in_ = nullptr;     // card 1's part: its span's start (recorded and timed on card 1)
    cudaEvent_t ev_handoff_done_ = nullptr;   // card 1's P2P handoff finished reading cd_[0].x (recorded on card 1)
    float* h_x_ = nullptr;   // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[2] = { &ops, &ops };
    void* st[2] = { stream, stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
