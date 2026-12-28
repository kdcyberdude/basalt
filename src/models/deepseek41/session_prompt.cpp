// src/models/deepseek41/session_prompt.cpp - Session prompt prefill: chunks, images, embeddings, the prompt path open and close, and the feature taps.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(r.pos);
    settle_tier();
    {
        std::string fe;
        if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
    }
    if (!in_prompt_ || r.pos == 0) {
        forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
    }
    in_prompt_ = r.more;
    if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
        std::string err;
        const int batched = r.n_tokens;
        // a read closed between chunks for the windows reopens for its remaining tokens, so a short
        // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
        const int prev_plan = reopen_plan_;
        // Cap planned workspace tokens to the maximum chunk size this session will actually execute (prefill_alone_rows
        // = kHomeChunk = 8192, or r.n_tokens if a caller sends larger) so multi-chunk prompts (e.g. 20K..512K) never
        // over-reserve a 16K workspace and double-lend/wipe out GPU 0's warm VRAM expert tier.
        const int chunk_cap = std::max(r.n_tokens, prefill_alone_rows());
        const int plan_tokens = std::min(prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more), chunk_cap);
        reopen_plan_ = 0;
        // a final short tail after a yield boundary runs decode windows on the whole tier
        // instead of reopening a prompt workspace just for a handful of tokens
        const int step_tail = m_.prompt_dims().stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
        if (!prefill_ && !r.more && r.n_tokens < step_tail && std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
            if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            return {};
        }
        {
            if (plan_tokens > prefillp::kShortChunk) release_short_prompt();
            const bool kept = open_prompt_path(plan_tokens);
            if (!prefill_ && !kept && plan_tokens > prefillp::kShortPrompt) {
                const uint64_t kv_need = m_.context() > 0
                    ? (m_.context_bytes() * (uint64_t) std::min<int64_t>(r.pos + r.n_tokens, m_.context())) /
                          (uint64_t) m_.context()
                    : 0;
                lend_tiers(prefill_lend_bytes(plan_tokens) + kv_need);
            }
            // the caches take their memory before the prompt workspaces do
            if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
            if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                // a long context's caches left no room: a short prompt/tail runs decode windows
                // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                if (r.n_tokens < step_tail) {
                    if (short_prompt_) {
                        short_prompt_ = false;
                        if (!r.more) in_prompt_ = false;
                    } else {
                        close_prompt_path(/*reset_prompt=*/!r.more);
                    }
                    if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                        in_prompt_ = false;
                        return {model::Status::Error, err};
                    }
                    return {};
                }
                err.clear();
                // For short incremental agentic turns (plan_tokens <= kShortChunk), keep short_prompt_=true and lend
                // only enough GPU 0 expert copies for the reusable 1024-token workspace ONCE across the whole burst
                // (reclaimed cleanly in round_begin() right before steady decode begins).
                if (short_prompt_ && plan_tokens <= prefillp::kShortChunk) {
                    const uint64_t short_need =
                        prefillp::workspace_bytes(m_.prompt_dims(), prefillp::kShortChunk) +
                        prefillp::kShortMargin + (384ull << 20);
                    lend_tiers(short_need, prefillp::kShortMargin);
                    if (make_prefill_fit(plan_tokens, err)) {
                        // Reusable shared_prefill is now live!
                    } else {
                        err.clear();
                        short_prompt_ = false;
                        lend_tiers(prefill_lend_bytes(plan_tokens));
                        if (!make_prefill_fit(plan_tokens, err)) {
                            err.clear();
                            lend_tiers();
                            if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                        }
                    }
                } else {
                    short_prompt_ = false;
                    lend_tiers(prefill_lend_bytes(plan_tokens));
                    if (!make_prefill_fit(plan_tokens, err)) {
                        err.clear();
                        lend_tiers();
                        if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                    }
                }
            }
            if (split_) prefill_->open_split_shares(plan_tokens, /*allow_skip=*/r.rows_after >= 0);
            tap_features();
            kv_valid_ = std::min(kv_valid_, r.pos);
            if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r, r.next_tokens, r.next_n))
                return prompt_failed(err);
            kv_valid_ = (int64_t) hist_.size();
            if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
            if (!r.more) {
                close_prompt_path();
            } else if (r.between) {   // the windows run on the whole tier between the chunks
                reopen_plan_ = plan_tokens;
                close_prompt_path(/*reset_prompt=*/false);
            }
        }
        return {};
    }
    // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
    if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
    {
        std::string err;
        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
            in_prompt_ = false;
            return {model::Status::Error, err};
        }
    }
    return {};
}

bool Session::supports_prefill_packed() const {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_PACK_PREFILL");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

int Session::prefill_packed_cap() const {
    static const int cap = [] {
        if (const char* v = std::getenv("BASALT_PACK_PREFILL_CAP")) {
            const int n = std::atoi(v);
            if (n >= prefillp::kMinChunk && n <= prefillp::kMaxChunk) return n;
        }
        return prefillp::kHomeChunk;
    }();
    return cap;
}

model::Result Session::prefill_packed(const model::PackedPrefillSeg* segs, int n_segs) {
    if (n_segs <= 0) return {};
    if (n_segs == 1) {
        model::PrefillRequest pr;
        pr.tokens = segs[0].tokens;
        pr.n_tokens = segs[0].n_tokens;
        pr.pos = segs[0].pos;
        pr.total_tokens = segs[0].n_tokens;
        return segs[0].session->prefill_chunk(pr);
    }
    std::vector<Session*> ss((size_t) n_segs, nullptr);
    int total_tokens = 0;
    std::string err;
    for (int i = 0; i < n_segs; ++i) {
        auto* s = static_cast<Session*>(segs[i].session);
        if (!s || !segs[i].tokens || segs[i].n_tokens < 1)
            return {model::Status::Error, "deepseek41: invalid packed prefill segment"};
        if (s->adapter_ != adapter::Bank::kBase) {
            // Fall back cleanly if any segment carries a LoRA adapter.
            return model::ModelSession::prefill_packed(segs, n_segs);
        }
        if (!prefillp::may_resume(segs[i].pos, (int64_t) s->hist_.size(), s->whole_from_))
            return {model::Status::Error, kSkippedRows};
        ss[(size_t) i] = s;
        total_tokens += segs[i].n_tokens;
    }
    for (int i = 0; i < n_segs; ++i) {
        Session* s = ss[(size_t) i];
        s->sync_rewind(segs[i].pos);
        s->settle_tier();
        if (!s->flush_features(segs[i].pos, err)) return {model::Status::Error, err};
        for (int c = 0; c < s->nc_; ++c) {
            core::OnDevice here(s->cs_[(size_t) c].dev);
            cudaStreamSynchronize(s->stream_on(c));
        }
        s->in_prompt_ = false;
        s->reopen_plan_ = 0;
    }
    forget_tier_use();

    static const bool pack_pipe_on = [] {
        const char* v = std::getenv("BASALT_PACK_PIPE");
        return !v || std::strcmp(v, "0") != 0;
    }();
    static const int pack_micro_cap_cfg = [] {
        if (const char* v = std::getenv("BASALT_PACK_MICRO_CAP")) {
            const int n = std::atoi(v);
            if (n >= prefillp::kMinChunk && n <= prefillp::kMaxChunk) return n;
        }
        return 4096;
    }();
    const bool use_pipeline = split_ && pack_pipe_on && n_segs >= 2 && total_tokens >= 1024;
    const int full_cap = prefill_packed_cap();
    int plan_tokens = std::min(total_tokens, full_cap);
    int micro_target = plan_tokens;
    int micro_hard_cap = full_cap;
    if (use_pipeline) {
        micro_hard_cap = std::min(pack_micro_cap_cfg, full_cap);
        // Closed-form optimal 2-stage pipeline micro-batch count balancing Stage 0/1 bubble against fixed per-pass sweep:
        // Measured t_stage(T_m) ~= 104ms + 0.145ms * T_m (C0/c1 ~= 717) -> M* = sqrt(T_tot / 600) at cap=4096.
        const int target_m = std::clamp((int) std::llround(std::sqrt((double) total_tokens / 600.0)), 2, n_segs);
        micro_target = std::min(micro_hard_cap, std::max(512, (total_tokens + target_m - 1) / target_m));
        // Estimate maximum micro-batch size keeping whole segments intact whenever <= micro_hard_cap.
        int est_max = 0, cur_sum = 0;
        for (int i = 0; i < n_segs; ++i) {
            const int nt = segs[i].n_tokens;
            if (nt >= micro_hard_cap) {
                if (cur_sum > 0) { est_max = std::max(est_max, cur_sum); cur_sum = 0; }
                est_max = micro_hard_cap;
                continue;
            }
            if (cur_sum > 0 && cur_sum + nt > micro_target && cur_sum + nt > micro_hard_cap) {
                est_max = std::max(est_max, cur_sum);
                cur_sum = nt;
            } else if (cur_sum > 0 && cur_sum >= micro_target) {
                est_max = std::max(est_max, cur_sum);
                cur_sum = nt;
            } else {
                cur_sum += nt;
            }
        }
        est_max = std::max(est_max, cur_sum);
        plan_tokens = std::min(std::max(est_max, prefillp::kMinChunk), micro_hard_cap);
    }
    if (plan_tokens > prefillp::kShortChunk) release_short_prompt();
    const bool kept = open_prompt_path(plan_tokens);
    // In prefill_packed, all sessions' KV caches are backed before make_prefill_fit, so kShortMargin (256 MiB)
    // is sufficient headroom (leaving ~1.1 GiB / ~100 more hot experts resident in GPU 0/1 VRAM across micro-batches).
    const bool packed_tight = use_pipeline && !short_prompt_;
    if (!prefill_ && !kept && plan_tokens > prefillp::kShortPrompt) {
        lend_tiers(prefill_lend_bytes(plan_tokens, packed_tight),
                   packed_tight ? prefillp::kShortMargin : prefillp::kMargin);
    }
    for (int i = 0; i < n_segs; ++i) {
        if (!ss[(size_t) i]->ensure_positions(segs[i].pos + segs[i].n_tokens, err))
            return positions_failed(err);
    }
    if (!prefill_ && !make_prefill_fit(plan_tokens, err, packed_tight)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(plan_tokens, false), prefillp::kMargin);
        if (!make_prefill_fit(plan_tokens, err, false)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(plan_tokens, err, false)) return prompt_no_room(err);
        }
    }
    if (split_) prefill_->open_split_shares(plan_tokens, /*allow_skip=*/false);

    const int cap = prefill_->capacity();
    for (int i = 0; i < n_segs; ++i)
        ss[(size_t) i]->kv_valid_ = std::min(ss[(size_t) i]->kv_valid_, segs[i].pos);

    auto make_packed_seg = [&](int i, int off, int take, bool first_in_batch) {
        Session* s = ss[(size_t) i];
        Prefill::PackedSeg ps;
        ps.ops[0] = s->op_[0].get();
        ps.ops[1] = s->nc_ > 1 ? s->op_[1].get() : nullptr;
        ps.tokens = segs[i].tokens + off;
        ps.n_tokens = take;
        ps.pos0 = segs[i].pos + off;
        ps.hist = &s->hist_;
        if (s->drafter_) {
            ps.layer_tap = [s, first_in_batch](int il, const float* x_seg, int T_seg, void* st) {
                const int card = s->m_.card_of(il);
                if (first_in_batch && il == s->feat_first_on_[(size_t) card] && card == s->drafter_card_)
                    s->drafter_->after_staging(st);
                const int slot = s->drafter_->feature_slot(il);
                if (slot < 0) return;
                s->tap_rows_ = std::min(T_seg, kDsparkWindow);
                const size_t n = (size_t) s->g_.n_embd;
                dspark_hc_mean(x_seg + (size_t) (T_seg - s->tap_rows_) * kHcMult * n, s->tap_rows_, (int) n,
                               s->dfeat_on(card) + (size_t) slot * n, s->drafter_->feature_floats(), st);
            };
            ps.seg_done = [s](int T_seg, int64_t pos0, std::string& ferr) {
                s->staged_ = false;
                s->feat_pos0_ = pos0 + T_seg - s->tap_rows_;
                s->feat_n_ = s->tap_rows_;
                s->tap_rows_ = 0;
                return s->flush_features(pos0 + T_seg, ferr);
            };
        }
        return ps;
    };

    if (use_pipeline) {
        const int eff_hard = std::min(cap, micro_hard_cap);
        const int eff_target = std::min(eff_hard, micro_target);
        std::vector<Prefill::PackedMicroBatch> batches;
        std::vector<int> cur_off((size_t) n_segs, 0);
        for (;;) {
            Prefill::PackedMicroBatch mb;
            int mb_tok = 0;
            for (int i = 0; i < n_segs; ++i) {
                const int rem = segs[i].n_tokens - cur_off[(size_t) i];
                if (rem <= 0) continue;
                // Keep whole segments intact when they fit in eff_hard so adjacent micro-batches are 100% session-disjoint.
                if (mb_tok > 0 && rem <= eff_hard && (mb_tok + rem > eff_hard || mb_tok >= eff_target)) break;
                const int take = std::min(rem, eff_hard - mb_tok);
                if (take <= 0) break;
                mb.segs.push_back(make_packed_seg(i, cur_off[(size_t) i], take, mb.segs.empty()));
                cur_off[(size_t) i] += take;
                mb_tok += take;
                if (mb_tok >= eff_hard) break;
            }
            if (mb.segs.empty()) break;
            batches.push_back(std::move(mb));
        }
        if (batches.size() >= 2) {
            if (!prefill_->run_packed_pipeline(batches, err)) return prompt_failed(err);
        } else if (batches.size() == 1) {
            if (!prefill_->run_packed(batches[0].segs.data(), (int) batches[0].segs.size(), err))
                return prompt_failed(err);
        }
        for (Session* s : ss) {
            s->kv_valid_ = (int64_t) s->hist_.size();
            if (s->drafter_) {
                core::OnDevice here(s->cs_[0].dev);
                cudaStreamSynchronize(s->stream_on(0));
            }
        }
    } else {
        std::vector<int> cur_off((size_t) n_segs, 0);
        for (;;) {
            std::vector<Prefill::PackedSeg> batch;
            std::vector<Session*> batch_ss;
            int batch_tok = 0;
            for (int i = 0; i < n_segs && batch_tok < cap; ++i) {
                const int rem = segs[i].n_tokens - cur_off[(size_t) i];
                if (rem <= 0) continue;
                const int take = std::min(rem, cap - batch_tok);
                batch.push_back(make_packed_seg(i, cur_off[(size_t) i], take, batch.empty()));
                batch_ss.push_back(ss[(size_t) i]);
                cur_off[(size_t) i] += take;
                batch_tok += take;
            }
            if (batch.empty()) break;
            if (!prefill_->run_packed(batch.data(), (int) batch.size(), err)) return prompt_failed(err);
            for (Session* s : batch_ss) {
                s->kv_valid_ = (int64_t) s->hist_.size();
                if (s->drafter_) {
                    core::OnDevice here(s->cs_[0].dev);
                    cudaStreamSynchronize(s->stream_on(0));
                }
            }
        }
    }
    // Always reclaim lent expert slots cleanly before steady decode resumes.
    short_prompt_ = false;
    close_prompt_path(/*reset_prompt=*/true);
    return {};
}

model::Result Session::prepare() {
    std::string e;
    // Allocate small pinned staging (CardScratch, h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->ensure_staging(e)) return {model::Status::Error, e};
    if (nc_ > 1) {
        std::vector<int> open_cards;
        std::vector<std::shared_ptr<core::ExpertTier>> built;
        std::vector<core::ExpertTier::SplitStage> stages;
        for (int c = 0; c < nc_; ++c) {
            if (!op_[(size_t) c] || m_.shared_tier(c).tier) continue;
            open_cards.push_back(c);
            built.push_back(std::make_shared<core::ExpertTier>(m_.tier_spec(c)));
            stages.push_back({built.back().get(), m_.tier_reserve(c), m_.shared_tier(c).h_rows, m_.card_device(c)});
        }
        if (!stages.empty()) {
            core::LoadPlan* reads = m_.planning();
            if (reads == nullptr)
                return {model::Status::Error, "deepseek41: the expert tier opens only while the model starts"};
            core::PeerExperts::set_capacity((int64_t) m_.batch_rows() * g_.n_used);
            if (!core::ExpertTier::open_split(stages, *reads, e)) return {model::Status::Error, e};
            for (size_t i = 0; i < open_cards.size(); ++i) m_.shared_tier(open_cards[i]).tier = std::move(built[i]);
        }
    }
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
    return {};
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
    return n;
}

void Session::end_prompt() {
    in_prompt_ = false;
    reopen_plan_ = 0;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (prefill_) {
        prefill_->cancel_ahead();
        close_prompt_path();
    }
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (bias == nullptr) {   // no bias to upload, so no card to reach
        draws_.set_bias(nullptr, nullptr, e);
        return {};
    }
    ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, e};
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    std::string err;
    core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
    core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
    if (!image_) {   // this slot's image buffers, filled per request
        image_ = t0 ? m_.prompt_host().take_image() : nullptr;
        if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
    }
    vision::Image& img = image_->picture;
    if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
    // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
    // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
    const auto above_floor = [&] {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return !t0 || free_b >= t0->free_floor();
    };
    const auto lend = [&] {
        if (!t0) return false;
        cudaStreamSynchronize(stream_on(0));
        t0->lend_all();
        return true;
    };
    if (!vis_) {
        release_short_prompt();
        cudaStreamSynchronize(stream_on(0));
        vis_borrowed_ = true;
        if (t0) t0->shrink();
        vision::Mmproj mp;
        if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
        vis_ = std::make_unique<VisionEncoder>();
        bool loaded = vis_->init(mp, m_.vision_blas(), err);
        if (!loaded && lend()) {
            vis_ = std::make_unique<VisionEncoder>();
            err.clear();
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded) { images_done(); return {model::Status::Error, err}; }
        vis_merge_ = mp.hp().merge;
        vis_min_pixels_ = mp.hp().min_pixels;
    }
    const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
    bool room = vis_->reserve(pl, err) && above_floor();
    if (!room && lend()) {
        err.clear();
        room = vis_->reserve(pl, err) && above_floor();
    }
    if (!room) {
        if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
        images_done();
        return {model::Status::Error, err};
    }
    std::vector<float>& patches = image_->patches;
    image_patches(img, pl, patches);
    if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
    n_rows = pl.n_tokens();
    grid = {};                                  // rows stand as a sequence; the canvas still tells what was kept
    grid.w = pl.width;
    grid.h = pl.height;
    return {};
}

void Session::images_done() {
    if (image_) {   // the picture's decode and patch rows leave with the request
        std::vector<uint8_t>().swap(image_->picture.rgb);
        std::vector<float>().swap(image_->patches);
    }
    if (!vis_borrowed_) return;
    vis_borrowed_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    vis_.reset();
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow_start();
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->grow_finish();
    }
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks& callbacks) {
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(pos);
    settle_tier();
    std::string err;
    if (n_rows > prefillp::kShortPrompt) release_short_prompt();
    if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
    reopen_plan_ = 0;
    in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
    open_prompt_path(n_rows);
    if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(n_rows, err)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(n_rows));
        if (!make_prefill_fit(n_rows, err)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(n_rows, err)) return prompt_no_room(err);
        }
    }
    if (split_) prefill_->open_split_shares(n_rows, /*allow_skip=*/false);
    tap_features();
    kv_valid_ = std::min(kv_valid_, pos);
    if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err, callbacks)) return prompt_failed(err);
    kv_valid_ = (int64_t) hist_.size();
    close_prompt_path(/*reset_prompt=*/false);
    return {};
}

// ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
    std::string e;
    if (ensure_positions(positions, e)) return {};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
    return {model::Status::Error, e};
}

// The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
// the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
// which it gives back before the next prompt allocates them again.
// The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
// the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
namespace {
// All-STQ PrefillFfnImpl caps max_rows_ to 2048 instead of stage_rows() (16384), saving ~370 MiB of actual VRAM.
uint64_t all_stq_ffn_savings(const prefillp::Dims& d, int chunk) {
    if (d.stq_dq_bytes == 0 || d.native_experts) return 0;
    const uint64_t r_plan = (uint64_t) prefillp::stage_rows(d.n_used, chunk, d.n_expert);
    constexpr uint64_t r_stq = 2048ull;
    if (r_plan <= r_stq) return 0;
    const uint64_t diff = r_plan - r_stq;
    return diff * ((uint64_t) d.n_embd * 36 / 32 + (uint64_t) d.n_ff_exp * 36 / 32 + (uint64_t) d.n_ff_exp * 8);
}
}  // namespace

bool Session::make_prefill_fit(int tokens, std::string& err, bool tight_margin) {
    // One session at a time holds the short-prompt workspace bound to its ops/streams. Rebind the shared
    // Prefill + AttnBatch directly when switching slots so short prompts avoid cudaFree/cudaMalloc churn.
    void*& holder = m_.short_prompt_holder();
    if (holder && holder != this) static_cast<Session*>(holder)->detach_short_prompt();
    if (m_.shared_prefill() && prefillp::short_prefill_reusable(short_prompt_, m_.shared_prefill()->capacity(), tokens)) {
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        if (m_.shared_prefill()->rebind(ops_a, sts, err)) {
            prefill_ = m_.shared_prefill();
            holder = this;
            return true;
        }
        err.clear();
        m_.clear_shared_prefill();
    } else if (m_.shared_prefill()) {
        // Long prompt or cached short workspace too small for `tokens`: release VRAM before planning.
        if (holder == this) holder = nullptr;
        m_.clear_shared_prefill();
    }
    const prefillp::Dims d = m_.prompt_dims();
    // what every card holds is what the chunk gets: a split sizes to the tighter card
    uint64_t free_b = ~0ull, total_b = 0;
    std::string why;
    for (int c = 0; c < nc_; ++c) {
        uint64_t f = 0;
        if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
            err = "deepseek41: cannot read the free device memory: " + why;
            return false;
        }
        free_b = std::min(free_b, f);
    }
    // the reserve stays free through the read: the chunk halves to fit above it
    std::string te;
    uint64_t floor_b = 0;
    for (int c = 0; c < nc_; ++c)
        if (const core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) floor_b = std::max(floor_b, tier->free_floor());
    const bool beside = short_prompt_;
    const uint64_t margin = std::max((beside || tight_margin) ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
    // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
    // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
    // reads it without lending the VRAM expert tier
    int plan_t = beside ? prefillp::kShortChunk : tokens;   // the token count the standing plan was made for
    int target_c = prefillp::kMaxChunk;
    while (target_c / 2 >= plan_t && target_c / 2 >= prefillp::kMinChunk) target_c /= 2;
    const uint64_t stq_saved = all_stq_ffn_savings(d, target_c);
    prefillp::Fit fit = prefillp::plan_chunk(d, free_b + stq_saved, margin, plan_t);
    // If the budget changed, let the caller retry without the retained slots before narrowing a chunk.
    const auto* direct = !beside && !split_ ? ops_->expert_tier(te) : nullptr;
    const bool retained = direct && direct->keeping_for_prompt();
    if (retained && fit.chunk < prefillp::plan_chunk(d, UINT64_MAX, 0, plan_t).chunk) return false;
    if (beside && !fit.chunk && tokens < plan_t) {
        plan_t = tokens;
        fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
    }
    if (!fit.chunk) {
        err = "deepseek41: " + fit.error;
        return false;
    }
    // Never accept an undersized short-prompt chunk (e.g. cap=256 for a 550-tok turn) when lending a few copy
    // slots lets the reusable kShortChunk (1024) workspace handle the entire turn in one pass without tail cliffs.
    if (beside && fit.chunk < std::min(tokens, prefillp::kShortChunk)) {
        err = "deepseek41: short prompt chunk would split without lending";
        return false;
    }
    for (int cap = fit.chunk; cap >= prefillp::kMinChunk; cap /= 2) {
        std::string e;
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, e) : make_prefill(m_, *op_[0], stream_on(0), cap, e);
        const uint64_t after = prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap) + margin;
        bool fits = prefill_ != nullptr;
        for (int c = 0; fits && c < nc_; ++c) {
            uint64_t f = 0;
            std::string w;
            fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
        }
        if (fits) {
            cudaGetLastError();   // a larger size that did not fit left its error behind
            if (short_prompt_) {
                m_.shared_prefill() = prefill_;
                holder = this;
            }
            return true;
        }
        prefill_.reset();
        cudaGetLastError();   // nor is its error the next size's: the first kernel launched there would end the engine with it
        if (!e.empty()) err = e;
        if (retained) return false;
    }
    if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
    return false;
}

uint64_t Session::prefill_lend_bytes(int tokens, bool tight_margin) const {
    const prefillp::Dims d = m_.prompt_dims();
    int c = prefillp::kMaxChunk;
    while (c / 2 >= tokens && c / 2 >= prefillp::kMinChunk) c /= 2;
    uint64_t need = prefillp::chunk_bytes(d, c, tokens);
    const uint64_t saved = all_stq_ffn_savings(d, c);
    need = need > saved ? (need - saved) : 0;
    // Medium chunks past kShortPrompt (2K..8K) also use routed_ahead() when peers exist (wants_ahead): lend
    // ahead_bytes() upfront so they get cross-layer pre-staging + P2P ring-reduce instead of serial routed().
    if (tokens > prefillp::kShortPrompt && (int64_t) std::min(c, tokens) * d.n_used < prefillp::kAheadPairs)
        need += prefillp::ahead_bytes(d);
    const uint64_t base_margin = tight_margin ? prefillp::kShortMargin : prefillp::kMargin;
    const uint64_t pad = tight_margin ? (128ull << 20) : (256ull << 20);
    return need + base_margin + pad;
}

// Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
// When need_bytes > 0 and segmented VMM lending is active, unmap only enough tail segments for the prompt
// workspaces so the remaining hottest experts stay resident in VRAM; fall back to lend_all() otherwise.
void Session::lend_tiers(uint64_t need_bytes, uint64_t margin_included) {
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) {
            if (need_bytes > 0 && t->partial_lend()) {
                // ExpertTier::lend(target) guarantees free_b >= target + free_floor_. Since `need_bytes` already
                // includes `margin_included` (kMargin or kShortMargin) and make_prefill_fit checks max(margin, floor),
                // subtract min(free_floor_, margin_included) so the margin is not double-counted against resident slots.
                const uint64_t ded = std::min(t->free_floor(), margin_included);
                const uint64_t target = need_bytes > ded ? (need_bytes - ded) : 1ull;
                if (t->lend(target)) continue;
            }
            t->lend_all();
        }
    }
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    // Release the idle cached short-prompt workspace (~1 GiB) before growing KV caches when free VRAM drops below
    // kShortMargin, preventing multi-slot KV growth from thrashing the VRAM expert tier or starving decode/sampler.
    if (m_.shared_prefill()) {
        uint64_t need_all = 0;
        for (int c = 0; c < nc_; ++c) need_all += op_[(size_t) c]->kv_growth(positions);
        if (need_all > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (core::device_memory(m_.card_device(0), free_b, total_b, why) &&
                free_b < need_all + prefillp::kShortMargin) {
                release_short_prompt();
            }
        }
    }
    for (int c = 0; c < nc_; ++c)
        if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
    return true;
}

// A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
// nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
// for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
model::Result Session::prompt_failed(const std::string& err, model::Status status) {
    in_prompt_ = false;
    reopen_plan_ = 0;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    const bool owns_shared = m_.short_prompt_holder() == this || (prefill_ && prefill_ == m_.shared_prefill());
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    short_prompt_ = false;
    if (owns_shared) {
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        m_.clear_shared_prefill();
    }
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t) continue;
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->grow_finish();
    }
    return {status, err};
}

model::Result Session::positions_failed(const std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
    return prompt_failed(err);
}

bool Session::open_prompt_path(int n_tokens) {
    std::string e;
    // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t || prefill_) return t && t->keeping_for_prompt();
    short_prompt_ = n_tokens <= prefillp::kShortChunk;   // 1025..2048-token prompts run in one 2048-token chunk instead of two DDR5 sweeps
    if (short_prompt_) return false;
    // Leave room for the original chunk size and KV growth. A failed fit can still release the whole extension.
    if (!split_ && t->can_keep_for_prompt()) {
        uint64_t free_b = 0, total = 0;
        if (core::device_memory(m_.card_device(0), free_b, total, e) &&
            t->keep_for_prompt(prefill_lend_bytes(n_tokens) + m_.context_bytes(), free_b)) return true;
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->shrink();
    }
    return false;
}

void Session::settle_tier() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
    }
}

// A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
// again (core::ExpertTier::forget_use; the slots keep their experts).
void Session::forget_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
    }
}

void Session::detach_short_prompt() {
    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
    if (!short_prompt_ && (!prefill_ || prefill_ != m_.shared_prefill())) return;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    if (prefill_) prefill_->detach();
    prefill_.reset();
    short_prompt_ = false;
}

void Session::release_short_prompt() {
    if (void* holder = m_.short_prompt_holder(); holder && holder != this)
        static_cast<Session*>(holder)->detach_short_prompt();
    detach_short_prompt();
    m_.clear_shared_prefill();
}

model::Result Session::round_begin(int) {
    // Reclaim any GPU 0 expert tier slots borrowed to hold the reusable short-prompt workspace across a burst of
    // incremental turns, once the burst ends and steady decode begins.
    if (!m_.shared_prefill()) return {};
    std::string e;
    bool any_closed = false;
    for (int c = 0; c < nc_; ++c) {
        if (core::ExpertTier* tc = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr)
            any_closed = any_closed || tc->closed_wanted(0) > 0;
    }
    if (!any_closed) return {};
    release_short_prompt();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        if (!tc->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->grow_finish();
    }
    return {};
}

// A short read's workspaces stay for the next one: the tier planned for them.
void Session::close_prompt_path(bool reset_prompt) {
    if (reset_prompt) in_prompt_ = false;
    std::string e;
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t) return;
    if (short_prompt_) {
        bool keep_short = true;
        for (int c = 0; c < nc_; ++c) {
            core::ExpertTier* tc = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (tc && core::device_memory(m_.card_device(c), free_b, total_b, why) &&
                free_b < tc->free_floor()) {
                keep_short = false;
                break;
            }
        }
        if (keep_short) {
            if (prefill_) prefill_->close_split_shares();
            for (int c = 0; c < nc_; ++c) {
                if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->release_peer_reduce();
            }
            return;
        }
        short_prompt_ = false;
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        cudaStreamSynchronize(stream_on(c));
    }
    const bool owns_shared = m_.short_prompt_holder() == this || (prefill_ && prefill_ == m_.shared_prefill());
    if (prefill_) {
        prefill_->detach();
        prefill_.reset();
    }
    if (owns_shared) {
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        m_.clear_shared_prefill();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->release_peer_reduce();
        if (!tc->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->grow_finish();
    }
}

// A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
// taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
// the card whose layer tapped, where the resolver stands for that card's rows).
void Session::tap_features() {
    if (!drafter_) return;
    prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
        const int card = m_.card_of(il);
        if (il == feat_first_on_[(size_t) card] && card == drafter_card_) drafter_->after_staging(st);
        const int slot = drafter_->feature_slot(il);
        if (slot < 0) return;
        tap_rows_ = std::min(T, kDsparkWindow);
        const size_t n = (size_t) g_.n_embd;
        dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                       dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
    };
    prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
        staged_ = false;
        feat_pos0_ = pos0 + T - tap_rows_;
        feat_n_ = tap_rows_;
        tap_rows_ = 0;
        return flush_features(pos0 + T, err);
    };
}

// The features of the last rows before `upto` (the accepted ones) go to the drafter: on a single card holding the
// drafter, project directly from device memory without a host roundtrip; otherwise read each card's slots to host.
bool Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0;
    if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
        staged_ = false;
        if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
        if (!err.empty()) return false;
    }
    if (!q) return true;
    if (!split_ && drafter_->device() == cs_[0].dev) {
        return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_, stream_, err);
    }
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    if (!split_) {
        if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }
    if (split_ && peer_ && drafter_->device() == cs_[0].dev) {
        const int dst_dev = cs_[0].dev, src_dev = cs_[1].dev;
        const cudaStream_t dst_st = stream_on(0);
        if (!split_pipe_overlap_) {
            core::OnDevice on1(src_dev);
            if (cudaEventRecord(feat_xfer_ev_on(1), stream_on(1)) != cudaSuccess) {
                err = "deepseek41: cannot record stage-1 feature event";
                return false;
            }
            core::OnDevice on0(dst_dev);
            if (cudaStreamWaitEvent(dst_st, feat_xfer_ev_on(1), 0) != cudaSuccess) {
                err = "deepseek41: cannot wait on stage-1 feature event";
                return false;
            }
        }
        core::OnDevice on0(dst_dev);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != 1) continue;
            for (int r = 0; r < q; ++r) {
                const float* src = dfeat_on(1) + (size_t) r * ff + sl * n;
                float* dst = dfeat_on(0) + (size_t) r * ff + sl * n;
                if (cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), dst_st) != cudaSuccess) {
                    err = "deepseek41: cannot copy stage-1 drafter features over P2P";
                    return false;
                }
            }
        }
        return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_on(0), dst_st, err);
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        const float* src = dfeat_on(c);
        const cudaStream_t st = stream_on(c);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
            for (int r = 0; r < q; ++r)
                if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    err = "deepseek41: cannot read the drafter's features";
                    return false;
                }
        }
        if (core::window_sync::host_sync(st) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
    }
    return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
}

}  // namespace basalt::models::deepseek41
