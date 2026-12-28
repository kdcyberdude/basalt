// src/models/deepseek41/session_batch.cpp - Session batch windows: reserve, stage, take and draw, and the batch layer passes.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// a decode window with tensor dumps runs in turn
bool Session::batch_ready() const {
    std::string e;
    if (!dump_dir_.empty()) return false;
    for (int c = 0; c < nc_; ++c) {
        const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (!t || !op_[(size_t) c]->graph_capable()) return false;
    }
    return true;
}

// What step() does before the layers, on this session's stream: the draw, the drafter's rows of the last window, the
// history, the positions staged (the last window's compressor commit), the rows' embeddings and their Engram reads.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    const int T = r.n_tokens;
    if (T > kMaxWindow || (!r.row_tokens && (r.next_token || r.logits) && T > 1)) {
        err = "a batch window of " + std::to_string(T) + " rows without row picks";
        return false;
    }
    if (!prepare_draw(r, err)) return false;
    err_.clear();
    if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/false)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    const int T = r.n_tokens;
    if (T > kMaxWindow || (!r.row_tokens && (r.next_token || r.logits) && T > 1)) {
        err = "a batch window of " + std::to_string(T) + " rows without row picks";
        return false;
    }
    core::OnDevice on0(cs_[0].dev);
    err_.clear();
    if (skip_draft_features_) {
        feat_n_ = 0;
        staged_ = false;
    } else if (!flush_features(r.pos, err_)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    if (!batch_prologue(r.tokens, T, r.pos, /*card0_only=*/true)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    return true;
}

bool Session::batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) {
    core::OnDevice on1(cs_[(size_t) head_].dev);
    if (r.pos == 0) op_[(size_t) head_]->reset();
    if (!prepare_draw(r, err)) return false;
    std::string se;
    if (!op_[(size_t) head_]->stage_token(r.pos, r.n_tokens, stream_on(head_), se)) {
        err = se.empty() ? "deepseek41: stage 1 token staging failed" : se;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    batch_cells_.clear();
    for (int i = 0; i < v.n; ++i)
        batch_cells_.emplace_back(static_cast<Session*>(v.ss[i]), v.reqs[i].pos + v.reqs[i].n_tokens);
    const size_t n = (size_t) g_.n_embd;
    ToCard c0(*this, 0);   // the rows feed layer 0, which the first card runs: with a split they ride its stream
    const cudaStream_t st = split_ ? stream_ : (cudaStream_t) v.stream;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (cudaMemcpyAsync(cur_ + (size_t) sg.row0 * n, s->h_emb_, (size_t) sg.rows * n * sizeof(float), cudaMemcpyHostToDevice,
                            st) != cudaSuccess) {
            err = "the embeddings' copy failed";
            return false;
        }
    }
    if (need_x0()) broadcast_streams(cur_, x_, v.w.rows, (int) n, st);
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this);
    if (batch_layers(v)) return true;
    err = err_.empty() ? "deepseek41: the batch window failed" : err_;
    return false;
}

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (batch_layers_stage0(v)) return true;
    err = err_.empty() ? "deepseek41: stage 0 failed" : err_;
    return false;
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this, head_, head_ + 1);
    if (batch_layers_stage1(v)) return true;
    err = err_.empty() ? "deepseek41: stage 1 failed" : err_;
    return false;
}

// segment i's head rows into its logits, as its solo window leaves them (every row of a verify window), and its
// drafter rows' bookkeeping
void Session::batch_take(const model::BatchView& v, int i) {
    ToCard hc(*this, head_);   // the head rows stand with the head card
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const int h = v.head[i];
    const size_t V = (size_t) g_.n_vocab;
    if (drafter_ && !skip_draft_features_) {
        feat_pos0_ = r.pos;
        feat_n_ = r.n_tokens;
    } else if (drafter_) {
        feat_n_ = 0;
        staged_ = false;
    }
    if (h == 0) return;
    const int row0_h = sg.row0 + sg.rows - h;
    const float* src = lead->blogits_ + (size_t) row0_h * V;
    cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    head_vstate_.record(lead->batch_head_approx_, h);
    if (head_vstate_.approx && head_q8_ && lead->rows_[(size_t) head_] && lead->rows_[(size_t) head_]->q8) {
        const size_t qrow = kernels::native_q8_1_bytes((int) g_.n_embd, 1);
        const auto* qsrc = (const uint8_t*) lead->rows_[(size_t) head_]->q8 + (size_t) row0_h * qrow;
        cudaMemcpyAsync(head_q8_, qsrc, (size_t) h * qrow, cudaMemcpyDeviceToDevice, v.stream);
    }
    if (r.logits) cudaMemcpyAsync(r.logits, logits_, (size_t) (r.n_tokens > 1 ? h : 1) * V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// its draws, as step() draws a window's (every row) or one token's
const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    ToCard hc(*this, head_);   // the sampler reads the head card's logits
    const int h = v.head[i];
    void* st = v.stream;
    if (h > 1) {
        if (draw_kernel_) {
            if (sampling_.n_drawn > 0 &&
                cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, (cudaStream_t) st) !=
                    cudaSuccess) {
                err = "the drawn drafts upload failed";
                return nullptr;
            }
            kernels::sample_tokens(logits_, h, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
        } else {
            argmax_rows(logits_, h, g_.n_vocab, am_dev_, am_ws_, st);
        }
    } else if (draw_kernel_) {
        kernels::SamplerParams sp = sampling_;
        sp.n_drawn = 0;
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, am_dev_, st);
    } else {
        argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
    }
    if (cudaMemcpyAsync(h_next_, am_dev_, (size_t) h * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
        err = "the picks' copy failed";
        return nullptr;
    }
    return h_next_;
}

bool Session::batch_draw_together(const model::BatchView& v) {
    if (v.n < 2) return false;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const int V = g_.n_vocab;
    const auto row_ok = [&](const kernels::SamplerParams& p) {
        return !p.greedy && p.temperature > 0.0f && p.penalty_last_n <= 0 && p.think_temperature < 0.0f &&
               p.logit_bias == nullptr && p.allow_mask == nullptr && p.top_ids == nullptr && p.n_top == 0 &&
               p.xtc_prob <= 0.0f && p.dyna_low == p.dyna_high && p.smooth_factor == 0.0f && p.tfs_z <= 0.0f &&
               p.typical_p <= 0.0f && p.top_a <= 0.0f && p.row_offsets == nullptr &&
               kernels::sampler_list_len(p.top_k, V) == V;
    };
    int total = 0;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (!s->draw_kernel_ || s->history_len_ > 0 || sg.rows < 1 || v.head[i] != sg.rows ||
            sg.row0 != s0.row0 + total || total + sg.rows > kMaxRows || !row_ok(s->sampling_))
            return false;
        if (i > 0 && !kernels::sampler_rows_share(lead->sampling_, s->sampling_)) return false;
        total += sg.rows;
    }
    return total > 0;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    ToCard hc(*this, head_);
    WindowRows& wr = *rows_[(size_t) head_];
    if (!wr.h_bdraw && !wr.host(wr.h_bdraw, 1)) {
        err = "out of pinned host memory for batch draw";
        return false;
    }
    if (!wr.d_bdraw && !wr.buf(wr.d_bdraw, 1)) {
        err = "out of device memory for batch draw";
        return false;
    }
    WindowRows::BatchDrawBuf& hb = *wr.h_bdraw;
    WindowRows::BatchDrawBuf& db = *wr.d_bdraw;
    int off[kMaxSegs] = {};
    uint8_t slot_of[kMaxRows] = {};
    uint8_t local_row[kMaxRows] = {};
    int total = 0;
    bool any_drawn = false;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        const int h = v.head[i];
        off[i] = total;
        const int nd = (h > 1 && s->h_drawn_) ? std::min(s->sampling_.n_drawn, h) : 0;
        for (int j = 0; j < h; ++j) {
            const int t = total + j;
            hb.row_seeds[t] = s->sampling_.seed;
            hb.row_counters[t] = s->sampling_.counter + (uint64_t) j;
            slot_of[t] = (uint8_t) i;
            local_row[t] = (uint8_t) j;
            if (j < nd) {
                hb.row_drafts[t] = s->h_drawn_->ids[j];
                std::memcpy(hb.row_q_ids + (size_t) t * kDsparkQMax, s->h_drawn_->q_ids + (size_t) j * kDsparkQMax,
                            (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(hb.row_q_p + (size_t) t * kDsparkQMax, s->h_drawn_->q_p + (size_t) j * kDsparkQMax,
                            (size_t) kDsparkQMax * sizeof(float));
                any_drawn = true;
            } else {
                hb.row_drafts[t] = -1;
            }
        }
        total += h;
    }
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const cudaStream_t st = v.stream;
    const size_t V = (size_t) g_.n_vocab;
    // Upload seeds, counters, and (if any slot has drawn drafts) drafts/proposals.
    if (cudaMemcpyAsync(db.row_seeds, hb.row_seeds, (size_t) total * sizeof(uint64_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(db.row_counters, hb.row_counters, (size_t) total * sizeof(uint64_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        err = "the batch draw seeds upload failed";
        return false;
    }
    kernels::SamplerParams shared = lead->sampling_;
    shared.row_seeds = db.row_seeds;
    shared.row_counters = db.row_counters;
    if (any_drawn) {
        if (cudaMemcpyAsync(db.row_drafts, hb.row_drafts, (size_t) total * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(db.row_q_ids, hb.row_q_ids, (size_t) total * kDsparkQMax * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(db.row_q_p, hb.row_q_p, (size_t) total * kDsparkQMax * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "the batch draw drafts upload failed";
            return false;
        }
        shared.drafts = db.row_drafts;
        shared.q_ids = db.row_q_ids;
        shared.q_p = db.row_q_p;
        shared.q_n = kDsparkQMax;
        shared.n_drawn = total;
    } else {
        shared.drafts = nullptr;
        shared.q_ids = nullptr;
        shared.q_p = nullptr;
        shared.q_n = 0;
        shared.n_drawn = 0;
    }
    const float* blogits = lead->blogits_ + (size_t) v.w.segs[0].row0 * V;
    if (!kernels::try_sample_wide_fast(blogits, total, g_.n_vocab, shared, db.picks, st)) {
        // Fallback to per-slot batch_draw when fast path declines.
        for (int i = 0; i < v.n; ++i) {
            if (v.head[i] > 0 && (picks[i] = static_cast<Session*>(v.ss[i])->batch_draw(v, i, err)) == nullptr)
                return false;
        }
        return true;
    }
    if (cudaMemcpyAsync(hb.picks, db.picks, (size_t) total * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        core::window_sync::host_sync(st) != cudaSuccess) {
        err = "the batch draw sync failed";
        return false;
    }
    bool any_fb = false;
    for (int t = 0; t < total; ++t) {
        if (hb.picks[t] >= 0) continue;
        const int si = slot_of[t];
        const int lr = local_row[t];
        Session* s = static_cast<Session*>(v.ss[si]);
        kernels::SamplerParams rp = s->sampling_;
        rp.counter = s->sampling_.counter + (uint64_t) lr;
        if (v.head[si] > 1 && lr < s->sampling_.n_drawn && s->h_drawn_ && s->d_drawn_) {
            if (cudaMemcpyAsync(s->d_drawn_, s->h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "the fallback drawn drafts upload failed";
                return false;
            }
            rp.n_drawn = 1;
            rp.drafts = s->d_drawn_->ids + lr;
            rp.q_ids = s->d_drawn_->q_ids + (size_t) lr * kDsparkQMax;
            rp.q_p = s->d_drawn_->q_p + (size_t) lr * kDsparkQMax;
        } else {
            rp.n_drawn = 0;
            rp.drafts = nullptr;
            rp.q_ids = nullptr;
            rp.q_p = nullptr;
            rp.q_n = 0;
        }
        kernels::sample_tokens(s->logits_ + (size_t) lr * V, 1, g_.n_vocab, nullptr, 0, rp, db.picks + t, st);
        if (cudaMemcpyAsync(hb.picks + t, db.picks + t, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            err = "the fallback pick copy failed";
            return false;
        }
        any_fb = true;
    }
    if (any_fb && core::window_sync::host_sync(st) != cudaSuccess) {
        err = "the fallback pick sync failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) picks[i] = hb.picks + off[i];
    return true;
}

// The batch leaves its leader on the head card, where its last layers ran: end every batch back on the first,
// where the engine is served.
bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced == cudaSuccess;
    if (ok)
        for (const auto& [session, end] : batch_cells_) session->kv_valid_ = end;
    batch_cells_.clear();
    set_card(0);
    return ok;
}

// A window's start before its layers, as step_impl's: the history, the positions staged, the rows' embeddings in the four
// streams (h_emb4_; row 0's may have been made while the drafter ran) and their Engram reads.
bool Session::batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only) {
    const size_t n = (size_t) g_.n_embd;
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    const int c_end = card0_only ? 1 : nc_;
    if (pos == 0) {
        whole_from_ = 0;
        for (int c = 0; c < c_end; ++c) op_[(size_t) c]->reset();
        if (drafter_) drafter_->reset(dwin_);
    }
    {
        // the driver waits for the batch stream only, the head card's: with a split the first card's staged rows
        // and the last window's queued compressions must be read on that card's stream here instead
        std::string se;
        for (int c = 0; c < c_end; ++c) {
            if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
            if (split_ && !card0_only && core::window_sync::host_sync(stream_on(c)) != cudaSuccess)
                return fail("the staged rows did not land");
        }
    }
    fused_ = true;
    staged_ = false;
    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    for (int t = from; t < T; ++t) {
        float* row = h_emb_ + (size_t) t * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
    }
    hist_.resize((size_t) pos);
    hist_.insert(hist_.end(), tokens, tokens + T);
    kv_valid_ = std::min(kv_valid_, pos);
    if (!m_.pack().engram.layers.empty() && from < T) {
        engram_issue(tokens + from, T - from, pos + from, from, 1, true);
        engram_issue(tokens + from, T - from, pos + from, from, 1, false);
    }
    return true;
}

// Runs layers [il_lo, il_hi) of a batch window on the card that owns them. When `allow_cross_stage` is true
// (serial batch_layers), handles the mid-cut hand-off and cross-card drafter staging inline; when false
// (2-stage split pipeline), stage 0 and stage 1 run on separate threads without touching the other card.
bool Session::batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    void* st = stream_;
    const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
    const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
    const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
    const EngramInfo& en = m_.pack().engram;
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
    std::string err;
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router on this card's stream
    const int32_t* wpos[2] = {nullptr, nullptr};

    // Dual-microbatch Ping-Pong ("NanoFlow"): split wide decode batches R >= R_thresh along a segment boundary into
    // two halves A [0..R_A) and B [R_A..R) using disjoint staging banks 0 and 1. While GPUs 1-6 + CPU pool run
    // routed MoE for one half, GPU 0 simultaneously executes Attention + Dense + Shared for the other half.
    const int pp_min_rows = []() {
        const char* ev = std::getenv("BASALT_PINGPONG_MIN_ROWS");
        if (ev && *ev) return std::atoi(ev);
        return 64;
    }();
    if (!split_ && !m_.adapters() && !lossy_ && il_lo == 0 && il_hi == g_.n_layers && v.n >= 4 &&
        pp_min_rows > 0 && R >= pp_min_rows && ops_->pingpong_capable()) {
        const int half_cap = m_.batch_rows() / 2;
        int split_seg = -1;
        int best_diff = R + 1;
        int cum = 0;
        for (int i = 0; i < v.n - 1; ++i) {
            cum += rows(i);
            const int rb = R - cum;
            if (cum > 0 && rb > 0 && cum <= half_cap && rb <= half_cap) {
                const int d = std::abs(cum - rb);
                if (d < best_diff) {
                    best_diff = d;
                    split_seg = i + 1;
                }
            }
        }
        if (split_seg > 0) {
            const int r_a = (int) row0(split_seg);
            const int r_b = R - r_a;
            const int seg_lo[2] = {0, split_seg};
            const int seg_hi[2] = {split_seg, v.n};
            const int row_off[2] = {0, r_a};
            const int row_cnt[2] = {r_a, r_b};
            {
                int32_t p[kMaxRows], ad[kMaxRows];
                for (int i = 0; i < v.n; ++i)
                    for (int t = 0; t < rows(i); ++t)
                        p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t), ad[row0(i) + (size_t) t] = seg(i)->adapter_;
                wpos[0] = op_[0]->window_positions(p, R, st);
                op_[0]->stage_adapters({ad, (size_t) R}, st);
            }
            const auto prep_half = [&](int il, int h) -> bool {
                const int s0 = seg_lo[h], s1 = seg_hi[h], nh = s1 - s0;
                const size_t ro = (size_t) row_off[h];
                const int Rh = row_cnt[h];
                float* xh = x_ + ro * kHcMult * n;
                float* x2h = x2_ + ro * kHcMult * n;
                float* curh = cur_ + ro * n;
                float* ffn_h = ffn_sum_ + ro * n;
                float* sh_h = sh_out_ + ro * n;
                int32_t* ids_h = ids_ + ro * (size_t) g_.n_used;
                float* rw_h = rw_ + ro * (size_t) g_.n_used;
                const float* pre_prev = il > 0 ? (coef_f_[(il - 1) & 1] + ro * kHcCoef) : nullptr;
                float* coef_f = coef_f_[il & 1] + ro * kHcCoef;
                if (il > 0) {
                    hc_post(ffn_h, x2h, pre_prev, kHcCoef, Rh, (int) n, xh, st);
                }
                for (size_t k = 0; k < en.layers.size(); ++k) {
                    if (en.layers[k] != il) continue;
                    const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                    if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                    EngramArgs ea;
                    ea.n_embd = (int) n;
                    const WindowRows& wr = *rows_[0];
                    if (nh > 1 && k < wr.batch_erow_h.size() && wr.batch_erow_h[k] && wr.batch_ekv) {
                        const size_t row_floats = (size_t) en.hash.n_cols() * 256;
                        for (int i = s0; i < s1; ++i) {
                            Session* s = seg(i);
                            if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                            std::memcpy(wr.batch_erow_h[k] + row0(i) * row_floats, s->erow_h_[k],
                                        (size_t) rows(i) * row_floats * sizeof(float));
                        }
                        const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                        if (!kvw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                        if (kvw->type == 46 && wr.q8_pack && Rh >= 6 && (row_floats % 128) == 0 && (5 * n) % 16 == 0) {
                            kernels::native_quantize_q8_1(wr.batch_erow_d[k] + ro * row_floats, q8_, (int) row_floats, Rh, st);
                            kernels::native_mxfp8_pack_act(q8_, wr.q8_pack, (int) row_floats, Rh, st);
                            kernels::native_mxfp8_mmvq_packed(kvw->ptr, wr.q8_pack, wr.batch_ekv, (int) row_floats,
                                                              (int) (5 * n), Rh, st);
                        } else {
                            dense_f32(*kvw, wr.batch_erow_d[k] + ro * row_floats, q8_, wr.batch_ekv, (int) row_floats,
                                      (int) (5 * n), Rh, st);
                        }
                        engram_apply(wr.batch_ekv, (const float*) gw->ptr, nullptr, Rh, ea, xh, st);
                    } else {
                        for (int i = s0; i < s1; ++i) {
                            Session* s = seg(i);
                            if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                            if (!s->engram_project_of(il, rows(i), st, s->erow_d_on(k, 0), s->eq8_on(k, 0), s->ekv_on(k, 0)))
                                return fail("layer " + std::to_string(il) + " has no Engram tensors");
                            engram_apply(s->ekv_on(k, 0), (const float*) gw->ptr, nullptr, rows(i), ea,
                                         x_ + row0(i) * kHcMult * n, st);
                        }
                    }
                }
                if (drafter_) {
                    if (il == feat_first_on_[0] && h == 0 && drafter_card_ == 0) drafter_->after_staging(stream_);
                    if (const int slot = drafter_->feature_slot(il); slot >= 0)
                        for (int i = s0; i < s1; ++i)
                            dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n,
                                           seg(i)->dfeat_on(0) + (size_t) slot * n, drafter_->feature_floats(), st);
                }
                DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
                if (pre_prev) {
                    hc_pre_rms_norm(xh, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), Rh, (int) n, g_.rms_eps,
                                    nullptr, normed_, st);
                } else {
                    if (engram_at(0))
                        for (int t = 0; t < Rh; ++t) copy_rows(xh + (size_t) t * kHcMult * n, curh + (size_t) t * n, (int) n, st);
                    rms_norm(curh, wf(il, "attn_norm.weight"), Rh, (int) n, g_.rms_eps, normed_, st);
                }
                DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
                if (!pre_prev && !need_x0()) broadcast_streams(curh, xh, Rh, (int) n, mix_st_);
                hc_mixes(xh, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"),
                         Rh, hca, hc_ws_, coef_a_, mix_st_);
                DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
                {
                    LayerOps* segs[kMaxRows];
                    int r0[kMaxRows], nr[kMaxRows];
                    for (int j = 0; j < nh; ++j) {
                        const int i = s0 + j;
                        segs[j] = seg(i)->op_[0].get();
                        r0[j] = (int) (row0(i) - ro);
                        nr[j] = rows(i);
                    }
                    if (!op_[0]->attention_rows(il, nh, segs, r0, nr, Rh, wpos[0] + ro, normed_, attn_out_, st, err_))
                        return false;
                }
                DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
                hc_post(attn_out_, xh, coef_a_, kHcCoef, Rh, (int) n, x2h, st);
                DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
                DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
                hc_mixes(x2h, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"),
                         Rh, hca, hc_ws_, coef_f, mix_st_);
                DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
                hc_pre_rms_norm(x2h, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), Rh, (int) n, g_.rms_eps,
                                nullptr, normed_, st);
                DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
                DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
                ops_->stage_rows_bank(Rh, normed_, h, row_st_);
                DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
                route_tokens(m_, il, normed_, wf(il, "exp_probs_b.bias"), Rh, ra, rlogits_, ids_h, rw_h, st);
                DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
                ops_->stage_ids_weights_bank(Rh, ids_h, rw_h, h, st);
                DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
                if (!ops_->shared_expert_window(il, Rh, normed_, sh_h, st, err_)) return false;
                if (drafter_ && il == feat_last_ && h == 1 && drafter_card_ == 0) {
                    Session* s = seg(v.n - 1);
                    ToCard dc(*this, drafter_card_);
                    std::string se;
                    DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
                    s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1),
                                                 s->dfeat_on(drafter_card_), s->feat_ev_on(drafter_card_), se);
                    if (!se.empty()) return fail(se);
                }
                (void) cudaStreamQuery(stream_);   // flush GPU 0 PREP(h) before host blocks completing the other half
                return true;
            };
            bool pending = false;
            int pending_bank = -1;
            int pending_il = -1;
            for (int il = il_lo; il < il_hi; ++il) {
                if (il == 0) ops_->begin_token(v.reqs[0].pos, R);
                for (int h = 0; h < 2; ++h) {
                    if (!prep_half(il, h)) {
                        if (pending) {
                            std::string ignored;
                            (void) ops_->routed_complete_bank(pending_bank, false, R, st, ignored);
                        }
                        return false;
                    }
                    if (pending) {
                        const bool allow_promote = (pending_il != il);
                        if (!ops_->routed_complete_bank(pending_bank, allow_promote, R, st, err_)) return false;
                        pending = false;
                    }
                    const size_t ro = (size_t) row_off[h];
                    const int Rh = row_cnt[h];
                    if (!ops_->routed_launch_bank(il, Rh, rw_ + ro * (size_t) g_.n_used,
                                                  ffn_sum_ + ro * n, sh_out_ + ro * n, h, st, err_))
                        return false;
                    pending = true;
                    pending_bank = h;
                    pending_il = il;
                }
            }
            if (pending) {
                if (!ops_->routed_complete_bank(pending_bank, /*allow_promote=*/true, R, st, err_)) return false;
            }
            return true;
        }
    }

    for (int il = il_lo; il < il_hi; ++il) {
        const bool expand = il > 0 && !(split_ && il == xcut_);   // the previous layer's expansion into x_, on its own card
        if (allow_cross_stage && split_ && il == xcut_) {   // card 0's part ends here: its last expansion lands on card 0, then the rows cross
            hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, st);
            ops_->adapt_window(xcut_ - 1, At::Stream, x_, x_, R, st);
            if (!hand_off_rows(R)) return false;
            if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));   // the last staging has read the head's rows
            set_card(head_);
            st = stream_;
            if (lossy_) lossy_->publish_held(stream_);
            if (drafter_ && drafter_card_ == head_)
                for (int i = 0; i < v.n; ++i)
                    if (!carry_feature_slots(*seg(i), rows(i), 0, head_)) return false;
        }
        const size_t card = m_.card_of(il);   // the follower sessions' rows on the card that runs this layer
        if (expand) {
            hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            ops_->adapt_window(il - 1, At::Stream, x_, x_, R, st);
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            EngramArgs ea;
            ea.n_embd = (int) n;
            const WindowRows& wr = *rows_[card];
            if (v.n > 1 && !m_.adapters() && k < wr.batch_erow_h.size() && wr.batch_erow_h[k] && wr.batch_ekv) {
                const size_t row_floats = (size_t) en.hash.n_cols() * 256;
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                    std::memcpy(wr.batch_erow_h[k] + row0(i) * row_floats, s->erow_h_[k],
                                (size_t) rows(i) * row_floats * sizeof(float));
                }
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                if (!kvw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                if (kvw->type == 46 && wr.q8_pack && R >= 6 && (row_floats % 128) == 0 && (5 * n) % 16 == 0) {
                    kernels::native_quantize_q8_1(wr.batch_erow_d[k], q8_, (int) row_floats, R, st);
                    kernels::native_mxfp8_pack_act(q8_, wr.q8_pack, (int) row_floats, R, st);
                    kernels::native_mxfp8_mmvq_packed(kvw->ptr, wr.q8_pack, wr.batch_ekv, (int) row_floats,
                                                      (int) (5 * n), R, st);
                } else {
                    dense_f32(*kvw, wr.batch_erow_d[k], q8_, wr.batch_ekv, (int) row_floats, (int) (5 * n), R, st);
                }
                engram_apply(wr.batch_ekv, (const float*) gw->ptr, nullptr, R, ea, x_, st);
            } else {
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                    if (!s->engram_project_of(il, rows(i), st, s->erow_d_on(k, (int) card), s->eq8_on(k, (int) card),
                                             s->ekv_on(k, (int) card)))
                        return fail("layer " + std::to_string(il) + " has no Engram tensors");
                    engram_apply(s->ekv_on(k, (int) card), (const float*) gw->ptr, nullptr, rows(i), ea, x_ + row0(i) * kHcMult * n, st);
                }
            }
        }
        if (drafter_ && !skip_draft_features_) {
            // the batch's first taps on this card's rows wait for the last staging to have read them, and for the
            // last window's taps to have crossed the cut
            if (il == feat_first_on_[(size_t) card]) {
                if (card == (size_t) drafter_card_) drafter_->after_staging(stream_);
                else if (split_ && allow_cross_stage) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
            }
            if (const int slot = drafter_->feature_slot(il); slot >= 0)
                for (int i = 0; i < v.n; ++i)
                    dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on((int) card) + (size_t) slot * n, drafter_->feature_floats(), st);
        }
        const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
        float* coef_f = coef_f_[il & 1];
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
        if (pre_prev) {
            hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps,
                            nullptr, normed_, st);
        } else {
            if (engram_at(0))
                for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
            rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
        }
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
        if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
        hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), R, hca, hc_ws_,
                 coef_a_, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
        if (!wpos[card]) {   // the rows' positions on this card, once a window
            int32_t p[kMaxRows], ad[kMaxRows];
            for (int i = 0; i < v.n; ++i)
                for (int t = 0; t < rows(i); ++t) p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t), ad[row0(i) + (size_t) t] = seg(i)->adapter_;
            wpos[card] = op_[card]->window_positions(p, R, st);
            op_[card]->stage_adapters({ad, (size_t) R}, st);
        }
        {
            LayerOps* segs[kMaxRows];
            int r0[kMaxRows], nr[kMaxRows];
            for (int i = 0; i < v.n; ++i) {
                segs[i] = seg(i)->op_[card].get();
                r0[i] = (int) row0(i);
                nr[i] = rows(i);
            }
            if (!op_[card]->attention_rows(il, v.n, segs, r0, nr, R, wpos[card], normed_, attn_out_, st, err_)) return false;
        }
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
        hc_post(attn_out_, x_, coef_a_, kHcCoef, R, (int) n, x2_, st);
        DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
        hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), R, hca, hc_ws_, coef_f,
                 mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
        hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps,
                            nullptr, normed_, st);
        DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
        DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
        ops_->stage_rows(R, normed_, row_st_);
        DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
        if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
            ra.held = lossy_->held_tabs(il - m_.tier_lo(card_));   // its tier knows its layers from 0
            ra.prior = lossy_->route_prior();
        }
        route_tokens(m_, il, normed_, wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
        if (lossy_ && lossy_->route_tail_skip() > 0)
            kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                     lossy_->route_counts(), st);
        DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
        ops_->stage_ids_weights(R, ids_, rw_, st);
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
        if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
        if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(v.reqs[0].pos, R);
        if (drafter_ && !skip_draft_features_ && il == feat_last_) {
            // every target row is in the sessions' feature rows: the drafter stages one session's beside the window (it
            // holds one staging); the others' go in when they next draft (inject), as a window that could not stage
            Session* s = seg(v.n - 1);
            // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the last
            // staging that still reads the drafter's rows. In split-pipeline mode card 1 never touches card 0's
            // drafter; flush_features() injects every session's taps cleanly on card 0 during draft_batch().
            const bool crossed = allow_cross_stage && split_ && drafter_card_ == 0 && card == 1;
            if (crossed) {
                drafter_->after_staging(stream_on(drafter_card_));
                if (!carry_feature_slots(*s, rows(v.n - 1), 1, 0)) return false;
            }
            if (card == (size_t) drafter_card_ || crossed) {
                ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                std::string se;
                DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
                s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1), s->dfeat_on(drafter_card_), s->feat_ev_on(drafter_card_), se);
                if (!se.empty()) return fail(se);
            }
        }
        if (!ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_)) return false;
    }
    return true;
}

bool Session::run_batch_head(const model::BatchView& v, int R, void* st) {
    bool any_head = false;
    for (int i = 0; i < v.n; ++i) {
        if (v.head[i] > 0) {
            any_head = true;
            break;
        }
    }
    if (!any_head) {
        batch_head_approx_ = false;
        return true;
    }
    const DevTensor* head = m_.tensor("output.weight");
    if (!head || !head->ptr) return fail("deepseek41: missing output.weight");
    const int n = (int) g_.n_embd;
    VheadBatchSlot slots[kMaxRows];
    const int ns = std::min(v.n, kMaxRows);
    for (int i = 0; i < ns; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        slots[i] = {v.head[i], v.head[i] > 0 && s->can_use_vhead(v.head[i], v.reqs[i].logits != nullptr)};
    }
    const int vchunk = std::min(R, kernels::kQ6kVheadMaxCols);
    const bool use_vhead =
        v.n <= kMaxRows &&
        vhead_batch_eligible(m_.vhead_proxy() != nullptr, m_.vhead_ws() != nullptr, q8_ != nullptr,
                             kernels::q6k_vhead_supported(n, g_.n_vocab, vchunk), slots, ns);
    if (use_vhead) {
        kernels::native_quantize_q8_1(normed_, q8_, n, R, st);
        const size_t qrow = kernels::native_q8_1_bytes(n, 1);
        for (int off = 0; off < R; off += kernels::kQ6kVheadMaxCols) {
            const int chunk = std::min(kernels::kQ6kVheadMaxCols, R - off);
            const void* q_c = static_cast<const uint8_t*>(q8_) + (size_t) off * qrow;
            float* log_c = blogits_ + (size_t) off * (size_t) g_.n_vocab;
            if (head->type == 30)
                kernels::bf16_vhead(m_.vhead_proxy(), head->ptr, q_c, log_c, n, g_.n_vocab, chunk, m_.vhead_ws(), st);
            else
                kernels::q6k_vhead(m_.vhead_proxy(), head->ptr, q_c, log_c, n, g_.n_vocab, chunk, m_.vhead_ws(), st);
        }
        batch_head_approx_ = true;
        return true;
    }
    // Wide non-vhead BF16 LM head (R >= 32): single BF16 Tensor-Core GEMM reads output.weight once instead of
    // CUDA-core MMVQ sweeps; both x_ and x2_ are dead after hc_post/hc_pre/rms_norm, so x2_ holds x_bf16 and x_
    // supplies the cuBLAS workspace with zero extra VRAM allocation.
    if (head->type == 30 && R >= 32 && x_ != nullptr && x2_ != nullptr && rows_[(size_t) head_]) {
        WindowRows& wr = *rows_[(size_t) head_];
        if (!wr.head_blas) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (96ull << 20)) {
                if (cublasCreate(&wr.head_blas) != CUBLAS_STATUS_SUCCESS) {
                    wr.head_blas = nullptr;
                    (void) cudaGetLastError();
                } else {
                    const size_t ws_bytes = 4ull * (size_t) n * (size_t) m_.batch_rows() * sizeof(float);
                    (void) cublasSetWorkspace(wr.head_blas, x_, ws_bytes);
                }
            }
        }
        if (wr.head_blas) {
            auto* x_bf16 = reinterpret_cast<uint16_t*>(x2_);
            kernels::f32_to_bf16_bulk(normed_, x_bf16, (int64_t) R * (int64_t) n, st);
            const float alpha = 1.0f, beta = 0.0f;
            if (cublasSetStream(wr.head_blas, (cudaStream_t) st) == CUBLAS_STATUS_SUCCESS &&
                cublasGemmEx(wr.head_blas, CUBLAS_OP_T, CUBLAS_OP_N, g_.n_vocab, R, n, &alpha, head->ptr,
                             CUDA_R_16BF, n, x_bf16, CUDA_R_16BF, n, &beta, blogits_, CUDA_R_32F, g_.n_vocab,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
                batch_head_approx_ = false;
                return true;
            }
            (void) cudaGetLastError();
        }
    }
    dense_f32(*head, normed_, q8_, blogits_, n, g_.n_vocab, R, st);
    batch_head_approx_ = false;
    return true;
}

// A batch window's layers and head on this session's scratch: every row through the mixes, norms, router, experts and
// head; each segment's attention through its own session's layer ops (its caches, ring and compressor state, the same
// calls as its solo window of that many rows), its Engram rows and drafter rows into its own buffers.
bool Session::batch_layers(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(0);
    if (!batch_layers_range(v, 0, g_.n_layers, /*allow_cross_stage=*/true)) return false;
    void* st = stream_;
    hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
    ops_->adapt_window(g_.n_layers - 1, At::Stream, x_, x_, R, st);
    hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
    rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
    if (!run_batch_head(v, R, st)) return false;
    for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
    return true;   // the leader stays on the head card, where its take and draw are served from
}

// Split-pipeline stage 0 (card 0 only): layers [0, xcut_), last expansion, hand-off out, and card 0 tier pump.
bool Session::batch_layers_stage0(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(0);
    if (!batch_layers_range(v, 0, xcut_, /*allow_cross_stage=*/false)) return false;
    hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, stream_);
    ops_->adapt_window(xcut_ - 1, At::Stream, x_, x_, R, stream_);
    if (!hand_off_out(R)) return false;
    op_[0]->end_window();
    return true;
}

// Split-pipeline stage 1 (card 1 only): hand-off in, layers [xcut_, L), head, and card 1 tier pump.
bool Session::batch_layers_stage1(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(head_);
    if (!hand_off_in(R)) return false;
    if (!batch_layers_range(v, xcut_, g_.n_layers, /*allow_cross_stage=*/false)) return false;
    void* st = stream_;
    hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
    ops_->adapt_window(g_.n_layers - 1, At::Stream, x_, x_, R, st);
    hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
    rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
    if (!run_batch_head(v, R, st)) return false;
    op_[(size_t) head_]->end_window();
    return true;   // the leader stays on the head card, where its take and draw are served from
}

}  // namespace basalt::models::deepseek41
