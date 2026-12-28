// src/models/deepseek41/ops_kernels_attn.cpp - KernelOps attention: compressor arguments, attention rows and the tier check.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::models::deepseek41 {

CompressArgs KernelOps::compress_args(int il) {
    const int ratio = g_.compress_ratio[(size_t) il];
    auto T = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wc = T("attn_compressor_kv.weight"), *cn = T("attn_compressor_norm.weight");
    const DevTensor *wg = ratio == 2 ? T("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = T("indexer.attn_k.weight"), *ikn = T("indexer.k_norm.weight");
    CompressArgs ca;
    ca.ratio = ratio;
    ca.format = fmt_;
    ca.rms_eps = g_.rms_eps;
    ca.n_embd = kAttnEmbd;
    ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
    ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
    ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
    ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
    ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
    ca.rope_freq = freq_[1];
    ca.state_kv = st_kv_[il];
    ca.state_score = st_sc_[il];
    ca.comp_kv = comp_kv_[il];
    ca.comp_ik = comp_ik_[il];
    return ca;
}

// Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass): one segment.
bool KernelOps::attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    KernelOps* self = this;
    const int row0 = 0;
    return attn_rows(il, 1, &self, &row0, &T, T, dpos_ + il * kPosStride, x, out, stream, err);
}

bool KernelOps::attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                    const float* x, float* out, void* stream, std::string& err) {
    KernelOps* ops[kMaxRows];
    if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows()) {
        err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
        return false;
    }
    int covered = 0;
    for (int i = 0; i < n_segs; ++i) {
        ops[i] = static_cast<KernelOps*>(segs[i]);
        if (n[i] < 1 || row0[i] != covered || covered + n[i] > rows) {
            err = "deepseek41: window attention segment row range out of bounds";
            return false;
        }
        if (n[i] > ops[i]->staged_T_ || n[i] > kMaxT) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        covered += n[i];
    }
    if (covered != rows) {
        err = "deepseek41: window attention segments do not cover every row";
        return false;
    }
    return attn_rows(il, n_segs, ops, row0, n, rows, pos, x, out, stream, err);
}

const int32_t* KernelOps::window_positions(const int32_t* pos, int rows, void* stream) {
    put_words(pos, sc_->wpos, rows, stream);
    return sc_->wpos;
}

// Attention of a window's rows on the card's scratch: the projections over every row (each row's bits its own:
// native_mmvq's columns), each segment's ring, compressor, indexer and sparse attention through its session's
// state, as its own window of that many rows. `qpos`: the rows' positions on the device.
bool KernelOps::attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
               const float* x, float* out, void* stream, std::string& err) {
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                    *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto dpos = [&](int i) { return seg[i]->dpos_ + il * kPosStride; };   // pos, window start, rows, visible rows

    // window latents, beside the query path: one product over every row, each segment's rows into its ring
    kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    // Reuse unused CardScratch::attn (R_max * 128 KiB) for bitwise-exact packed MXFP8 activations at R >= 6:
    // pk_x holds packed xq_ (shared read-only by br_[0] wkv and ms wq_a); pk_q sits disjointly after it for wq_b.
    void* const pk_x = (R >= 6 && attn_) ? static_cast<void*>(attn_) : nullptr;
    const size_t pk_q_off = pk_x ? ((kernels::native_mxfp8_packed_bytes(kAttnEmbd, R) + 255) & ~(size_t) 255) : 0;
    void* const pk_q = pk_x ? static_cast<void*>(reinterpret_cast<uint8_t*>(attn_) + pk_q_off) : nullptr;
    const bool pack_x = pk_x && (wkv->type == 46 || qa->type == 46);
    if (pack_x) kernels::native_mxfp8_pack_act(xq_, pk_x, kAttnEmbd, R, stream);
    if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
    const int ks = ratio ? kv_source(il) : -1;
    const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
    // When running eagerly (non-captured batch/decode), bound indexer capacity to each segment's actual visible
    // compressed rows and skip scoring/selection altogether whenever every visible row fits inside kTopK.
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool eager = (cudaStreamIsCapturing(ms, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
    const int full_comp = ratio ? (ctx_ / ratio + 1) : 0;
    int seg_vis[kMaxRows];
    bool all_idx_short = indexing && eager;
    if (indexing) {
        for (int i = 0; i < n_segs; ++i) {
            if (eager && seg[i]->staged_pos_ >= 0) {
                const int64_t max_pos = seg[i]->staged_pos_ + nr[i] - 1;
                seg_vis[i] = (int) std::min<int64_t>(full_comp, std::max<int64_t>(0, (max_pos + 1) / ratio));
                if (seg_vis[i] > kTopK) all_idx_short = false;
            } else {
                seg_vis[i] = full_comp;
                all_idx_short = false;
            }
        }
    }
    const bool batch_index = indexing && !all_idx_short && n_segs > 1 && R <= kMaxRows && iws_bytes_ > 0;
    int max_vis_batch = 1;
    if (batch_index) {
        for (int i = 0; i < n_segs; ++i) max_vis_batch = std::max(max_vis_batch, seg_vis[i]);
    }
    IndexerArgs ia;
    const auto index_seg = [&](int i) {   // the indexer's head weights then its selection share one workspace
        ia.n_comp = std::max(1, seg_vis[i]);
        ia.comp_ik = seg[i]->comp_ik_[ks];
        ia.cand_ids = cand_ + (size_t) row0[i] * kMaxCandBlocks;
        ia.cand_n = cand_n_ + row0[i];
        ia.out_ids = ids_ + (size_t) row0[i] * kTopK;
        ia.out_n = idn_ + row0[i];
        indexer_weights(ia, x + (size_t) row0[i] * kAttnEmbd, nr[i], iws_, br_[1]);
    };
    {
        const kernels::PdlScope pdl_off(false);
        if (pack_x && wkv->type == 46)
            kernels::native_mxfp8_mmvq_packed(wkv->ptr, pk_x, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        else
            kernels::native_mmvq(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        adapt(il, {{At::Kv, kvraw_}}, x, R, 1, br_[0]);
        if (n_segs == 1) {
            kv_window(kvraw_, (const float*) kvn->ptr, dpos(0), nr[0], g_.rms_eps, freq_[kind], nullptr,
                      seg[0]->ring_[il], fmt_, br_[0]);
        } else {
            KvWindowBatch kb;
            for (int i = 0; i < n_segs; ++i) {
                kb.ring[i] = seg[i]->ring_[il];
                for (int t = 0; t < nr[i]; ++t) kb.row_seg[row0[i] + t] = (uint8_t) i;
            }
            kv_window_batch(kvraw_, (const float*) kvn->ptr, qpos, R, g_.rms_eps, freq_[kind], kb, fmt_, br_[0]);
        }

        // the compressor and the indexer's head weights read only x: beside the query path as well
        if (compressing || indexing) {
            if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        }
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            bool all_single = (n_segs > 1 && n_segs <= kMaxSegs && R == n_segs);
            for (int i = 0; i < n_segs && all_single; ++i)
                if (nr[i] != 1) all_single = false;
            if (all_single) {
                CompressBatchSegs cbs;
                for (int i = 0; i < n_segs; ++i) {
                    cbs.state_kv[i] = seg[i]->st_kv_[il];
                    cbs.state_score[i] = seg[i]->st_sc_[il];
                    cbs.comp_kv[i] = seg[i]->comp_kv_[il];
                    cbs.comp_ik[i] = seg[i]->comp_ik_[il];
                }
                const CompressArgs ca = seg[0]->compress_args(il);
                compress_segs_batch(ca, cbs, x, qpos, n_segs, cws_, br_[1]);
            } else {
                for (int i = 0; i < n_segs; ++i) {
                    const CompressArgs ca = seg[i]->compress_args(il);
                    const float* xs = x + (size_t) row0[i] * kAttnEmbd;
                    if (nr[i] > 1) compress_window(ca, xs, dpos(i), nr[i], seg[i]->cws_l_[il], br_[1]);
                    else compress(ca, xs, dpos(i), 1, cws_, br_[1]);
                }
            }
        }
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                return false;
            }
            ia.mode = index_mode(il);
            ia.ratio = ratio;
            ia.format = fmt_;
            ia.n_embd = kAttnEmbd;
            ia.n_comp = full_comp;   // bounded per segment when eager
            ia.w_q = (const uint16_t*) iqb->ptr;
            ia.w_proj = (const uint16_t*) ipj->ptr;
            ia.rope_freq = freq_[1];
            if (all_idx_short) {
                const bool l1 = ia.mode == IndexMode::Level1;
                indexer_fill_all(qpos, R, ratio, full_comp, l1 ? ia.block_size : 0, ids_, idn_,
                                 l1 ? cand_ : nullptr, l1 ? cand_n_ : nullptr, br_[1]);
            } else if (batch_index) {
                ia.n_comp = max_vis_batch;
                indexer_batch_weights(ia, x, R, iws_, br_[1]);
            } else if (!eager || seg_vis[0] > kTopK) {
                index_seg(0);
            }
        }
    }

    // query path; its latent is also the indexer's input
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (touched(il, At::Qa)) {   // the step comes before the latent's norm
        if (pack_x && qa->type == 46)
            kernels::native_mxfp8_mmvq_packed(qa->ptr, pk_x, qr_, kAttnEmbd, kAttnQRank, R, stream);
        else
            kernels::native_mmvq(qa->type, qa->ptr, xq_, qr_, kAttnEmbd, kAttnQRank, R, stream);
        adapt(il, {{At::Qa, qr_}}, x, R, 0, stream);
        q_latent_norm(qw, R, qr_, xq2_, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream, pack_x ? pk_x : nullptr);
    }
    if (indexing && !all_idx_short) {
        const kernels::PdlScope pdl_off(false);
        // the selection waits for the latent, the head weights and the layer's index keys; each later segment's
        // head weights follow the last selection on the same branch (one workspace)
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        if (batch_index) {
            IdxBatchSegs ibs;
            for (int i = 0; i < n_segs; ++i) {
                ibs.comp_ik[i] = seg[i]->comp_ik_[ks];
                for (int t = 0; t < nr[i]; ++t) ibs.row_seg[row0[i] + t] = (uint8_t) i;
            }
            ia.n_comp = max_vis_batch;
            ia.cand_ids = cand_;
            ia.cand_n = cand_n_;
            ia.out_ids = ids_;
            ia.out_n = idn_;
            indexer_batch_rank(ia, ibs, qr_, qpos, R, iws_bytes_, iws_, br_[1]);
        } else {
            const bool l1 = ia.mode == IndexMode::Level1;
            for (int i = 0; i < n_segs; ++i) {
                if (eager && seg_vis[i] <= kTopK) {
                    indexer_fill_all(dpos(i), nr[i], ratio, full_comp, l1 ? ia.block_size : 0,
                                     ids_ + (size_t) row0[i] * kTopK, idn_ + row0[i],
                                     l1 ? cand_ + (size_t) row0[i] * kMaxCandBlocks : nullptr,
                                     l1 ? cand_n_ + row0[i] : nullptr, br_[1]);
                    continue;
                }
                if (i > 0) index_seg(i);
                indexer_rank(ia, qr_ + (size_t) row0[i] * kAttnQRank, dpos(i), nr[i], iws_, br_[1]);
            }
        }
    }
    if (touched(il, At::Qb)) {   // and before the heads' rotation
        if (pk_q && qb->type == 46) {
            kernels::native_mxfp8_pack_act(xq2_, pk_q, kAttnQRank, R, stream);
            kernels::native_mxfp8_mmvq_packed(qb->ptr, pk_q, q_, kAttnQRank, kAttnHeads * kAttnHeadDim, R, stream);
        } else {
            kernels::native_mmvq(qb->type, qb->ptr, xq2_, q_, kAttnQRank, kAttnHeads * kAttnHeadDim, R, stream);
        }
        adapt(il, {{At::Qb, q_}}, qr_, R, 0, stream);
        rope_rows(q_, R * kAttnHeads, kAttnHeadDim, kAttnHeads, qpos, rope_[kind], false, stream);
    } else {
        q_heads(qw, R, qpos, rope_[kind], xq2_, q_, stream, pk_q);
    }
    if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    const int sel = ratio ? kTopK : 0;
    if (n_segs == 1) {
        const int32_t* dp = dpos(0);
        MqaArgs a;
        a.n_tokens = nr[0];
        a.q = q_;
        a.win = seg[0]->ring_[il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dp + kMaxT;
        a.win_n = dp + 2 * kMaxT;
        if (ratio) {
            a.comp = seg[0]->comp_kv_[kv_source(il)];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids_;
            a.n_sel = sel;
            a.comp_limit = dp + 3 * kMaxT;
        }
        a.sinks = (const float*) sk->ptr;
        a.pos = dp;
        a.rope = rope_[kind];
        a.xq_out = xq_;
        sparse_mqa(a, mws_, stream);
    } else {
        MqaBatchArgs ba;
        ba.n_rows = R;
        ba.n_segs = n_segs;
        ba.pos_stride = kMaxT;
        ba.win_cap = kWindowSlots;
        ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
        ba.n_sel = sel;
        ba.q = q_;
        ba.sel = ratio ? ids_ : nullptr;
        ba.sinks = (const float*) sk->ptr;
        ba.qpos = qpos;
        ba.rope = rope_[kind];
        ba.xq_out = xq_;
        const int kv_src = ratio ? kv_source(il) : -1;
        for (int i = 0; i < n_segs; ++i) {
            ba.seg[i].win = seg[i]->ring_[il];
            ba.seg[i].comp = ratio ? seg[i]->comp_kv_[kv_src] : nullptr;
            ba.seg[i].dpos = dpos(i);
            for (int t = 0; t < nr[i]; ++t) {
                ba.row_seg[row0[i] + t] = (uint8_t) i;
                ba.row_local[row0[i] + t] = (uint8_t) t;
            }
        }
        sparse_mqa_batch(ba, std::min(m_.batch_rows(), 64), mws_, stream);
    }

    AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
    attn_out_q8(xq_, ow, R, xq_, oa_, out, stream, pk_x);
    adapt(il, {{At::Out, out}}, oa_, R, 0, stream);
    adapt(il, {{At::OutAfter, out}}, out, R, 0, stream);
    return true;
}

/// Small pinned expert staging buffers for this card, separated so split loads can allocate every card's staging
/// before any card's ExpertTier pins host RAM.
bool KernelOps::ensure_staging(std::string& err) {
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    if (!sc_->experts) {   // the card's expert staging, once for every session
        CardScratch& c = *sc_;
        const Staging st = staging();
        c.has_exl3 = st.exl3;
        c.has_gguf = st.gguf;
        c.has_v8 = st.v8;
        c.share_g.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
        if ((c.has_gguf && !c.alloc(&c.ex_xq, st.xq)) || (c.has_exl3 && !c.alloc(&c.ex_xf32, st.xf32)) || !c.alloc(&c.ex_scr, st.scr) ||
            !c.alloc((void**) &c.ex_rows, st.rows) || !c.alloc(&c.ex_plan, st.plan) || !c.alloc(&c.ex_plan2, st.plan))
            return oom(err);
        if (c.has_exl3 && c.has_v8 && g_.n_layers > 0 && g_.n_expert > 0) {
            bool all_pair1 = true;
            for (int il = 0; il < g_.n_layers && all_pair1; ++il) {
                const ExpertLayer& el = m_.pack().experts[(size_t) il];
                if (!layer_is_exl3(el) || !el.has_per_expert()) { all_pair1 = false; break; }
                for (int e = 0; e < g_.n_expert; ++e) {
                    const int gt = el.gu_type_of(e), dt = el.d_type_of(e);
                    if (!kernels::cpu::stq_pair_supported(gt) || !kernels::cpu::stq_pair_supported(dt) ||
                        !kernels::exl3_expert_supported(gt, dt, g_.n_embd, g_.n_ff_exp)) {
                        all_pair1 = false;
                        break;
                    }
                }
            }
            if (all_pair1) {
                std::vector<kernels::Exl3ExpertDesc> descs((size_t) g_.n_layers * (size_t) g_.n_expert);
                for (int il = 0; il < g_.n_layers; ++il) {
                    const ExpertLayer& el = m_.pack().experts[(size_t) il];
                    for (int e = 0; e < g_.n_expert; ++e) {
                        descs[(size_t) il * (size_t) g_.n_expert + (size_t) e] =
                            kernels::exl3_expert_desc_pair1(el.gu_type_of(e), el.d_type_of(e), g_.n_embd, g_.n_ff_exp);
                    }
                }
                const size_t dbytes = descs.size() * sizeof(kernels::Exl3ExpertDesc);
                if (c.alloc((void**) &c.d_v8_descs, dbytes) &&
                    cudaMemcpy(c.d_v8_descs, descs.data(), dbytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    c.has_v8_dev = true;
                    // Preload v8_dev cubins (both rows and band_pair grids) before any CUDA graph capture on this device.
                    ExpertPlan* dp = (ExpertPlan*) c.ex_plan;
                    kernels::PdlScope pdl(true);
                    kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, c.d_v8_descs, dp->eid, dp->ptr, dp->start,
                                                        dp->ng, dp->dst, dp->tok, 1, 1, (const float*) c.ex_xf32,
                                                        c.ex_scr, c.ex_rows, nullptr, 1, 0.f);
                    kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, c.d_v8_descs, dp->eid, dp->ptr, dp->start,
                                                        dp->ng, dp->dst, dp->tok, 4, 4, (const float*) c.ex_xf32,
                                                        c.ex_scr, c.ex_rows, nullptr, 4, 0.f);
                    (void) cudaStreamSynchronize(nullptr);
                }
            }
        }
        // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
        // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
        // each layer orders their reuse; the other plans travel in a kernel's parameters
        if (!c.host((void**) &c.h_plan, sizeof(ExpertPlan), kMapped) || !c.host((void**) &c.h_ids, 2 * kLookupK * 4, kMapped) ||
            !c.host((void**) &c.h_join, 64, kMapped) || cudaHostGetDevicePointer((void**) &c.d_join, c.h_join, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&c.d_plan_host, c.h_plan, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &c.d_ids_host, c.h_ids, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        c.h_w = reinterpret_cast<float*>(c.h_ids + kLookupK);
        c.d_w_host = reinterpret_cast<float*>(c.d_ids_host + kLookupK);
        for (int k = 0; k < kLookupK; ++k) c.h_ids[k] = kIdPending;
        *c.h_join = 0;
        const size_t join_off = ((size_t) routed * g_.n_embd * 4 + 255) & ~(size_t) 255;
        c.d_peer_join = (uint32_t*) ((uint8_t*) c.ex_rows + join_off);
        if (cudaMemset(c.d_peer_join, 0, 64) != cudaSuccess) {
            err = "deepseek41: cannot zero peer join word";
            return false;
        }
        c.experts = true;
    }
    ex_xq_ = sc_->ex_xq;
    ex_xf32_ = sc_->ex_xf32;
    ex_scr_ = sc_->ex_scr;
    ex_rows_ = sc_->ex_rows;
    ex_plan_ = sc_->ex_plan;
    ex_plan2_ = sc_->ex_plan2;
    d_v8_descs_ = sc_->d_v8_descs;
    has_v8_dev_ = sc_->has_v8_dev;
    h_plan_ = sc_->h_plan;
    d_plan_host_ = sc_->d_plan_host;
    h_ids_ = sc_->h_ids;
    d_ids_host_ = sc_->d_ids_host;
    h_w_ = sc_->h_w;
    d_w_host_ = sc_->d_w_host;
    h_join_ = sc_->h_join;
    d_join_ = sc_->d_join;
    d_peer_join_ = sc_->d_peer_join;
    ex_peer_acc_ = sc_->ex_peer_acc;
    ex_peer_acc_rows_ = sc_->ex_peer_acc_rows;
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if ((!shared.h_x && cudaHostAlloc((void**) &shared.h_x, (size_t) rows * g_.n_embd * 4, kMapped) != cudaSuccess) ||
        (!shared.h_rows && cudaHostAlloc((void**) &shared.h_rows, (size_t) routed * g_.n_embd * 4, kMapped) != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot allocate the pinned expert staging";
        return false;
    }
    h_x_ = shared.h_x;
    h_rows_ = shared.h_rows;
    if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot map the expert rows";
        return false;
    }
    return true;
}

/// The expert staging and the card's tier, built on first use.
bool KernelOps::ensure_tier(std::string& err) {
    if (tier_) return true;
    if (!ensure_staging(err)) return false;
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    auto init_peer_p2p = [&](core::ExpertTier& t) {
        if (sc_->peers_p2p_init) {
            ex_peer_acc_ = sc_->ex_peer_acc;
            ex_peer_acc_rows_ = sc_->ex_peer_acc_rows;
            return;
        }
        sc_->peers_p2p_init = true;
        const size_t n_peers = t.peers().size();
        if (!sc_->ex_peer_acc && n_peers > 0 && n_peers <= 8 && rows > 0 && rows <= 320 && sc_->has_exl3) {
            const size_t acc_bytes = n_peers * (size_t) rows * (size_t) g_.n_embd * sizeof(float);
            if (sc_->alloc((void**) &sc_->ex_peer_acc, acc_bytes)) {
                sc_->ex_peer_acc_rows = rows;
            } else {
                (void) cudaGetLastError();
            }
        }
        ex_peer_acc_ = sc_->ex_peer_acc;
        ex_peer_acc_rows_ = sc_->ex_peer_acc_rows;
        for (size_t c = 0; c < n_peers; ++c) {
            const auto& peer = t.peers()[c];
            float* peer_acc = (ex_peer_acc_ != nullptr && ex_peer_acc_rows_ > 0)
                ? ex_peer_acc_ + c * (size_t) ex_peer_acc_rows_ * (size_t) g_.n_embd
                : nullptr;
            if (peer && peer->enable_p2p_output(dev_, ex_rows_, d_peer_join_ + c, peer_acc, ex_peer_acc_rows_)) {
                basalt::log::info("basalt deepseek41", "peer GPU %d -> GPU %d: direct P2P expert output scatter%s enabled",
                                  peer->device(), dev_, peer_acc ? " + weighted partial reduction" : "");
            }
        }
    };
    if (shared.tier) {   // another session (or open_split) opened this card's tier: ensure P2P output scatter is armed once
        tier_ = shared.tier;
        init_peer_p2p(*tier_);
        return true;
    }
    core::PeerExperts::set_capacity((int64_t) routed);   // a batch window's entries on a second card
    auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
    const core::ExpertTier::Reserve r = tier_reserve();
    // the tier is opened once, in the start's plan, which reads its experts in the start's pass
    core::LoadPlan* reads = m_.planning();
    if (reads == nullptr) {
        err = "deepseek41: the expert tier opens only while the model starts";
        return false;
    }
    if (!t->open(r, h_rows_, *reads, err)) return false;
    init_peer_p2p(*t);
    tier_ = t;
    shared.tier = std::move(t);
    return true;
}

// Kernels write the mapped activation and ids: no copy-engine job queues behind the copies of experts.
void KernelOps::stage_rows(int T, const float* x, void* stream) {
    stage_rows_bank(T, x, 0, stream);
}

void KernelOps::stage_rows_bank(int T, const float* x, int bank, void* stream) {
    const int half = m_.batch_rows() / 2;
    const size_t tok_off = bank == 0 ? 0u : (size_t) half;
    float* dst_h = d_x_host_ + tok_off * (size_t) g_.n_embd;
    void* dst_xq = ex_xq_ ? (void*) ((uint8_t*) ex_xq_ + (bank == 0 ? 0u : kernels::native_q8_1_bytes(g_.n_embd, half))) : nullptr;
    float* dst_xf32 = ex_xf32_ ? ((float*) ex_xf32_ + tok_off * (size_t) g_.n_embd) : nullptr;
    if (dst_xq && !dst_xf32) {
        stage_rows_q8_1(x, dst_h, dst_xq, T, g_.n_embd, stream);
        return;
    }
    copy_rows(x, dst_h, T * g_.n_embd, stream);
    if (dst_xq) kernels::quantize_q8_1_rows(x, T, g_.n_embd, dst_xq, stream);
    if (dst_xf32) kernels::exl3_copy_rows(x, dst_xf32, (int64_t) T * g_.n_embd, stream);
}

bool KernelOps::routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                    std::string& err) {
    if (!ensure_tier(err)) return false;
    stage_rows(1, x, stream);
    stage_ids_weights(1, ids, w, stream);
    return routed_experts_staged(il, x, ids, w, out, stream, err);
}

bool KernelOps::routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                           std::string& err) {
    return routed_run(il, w, out, nullptr, stream, err);
}

bool KernelOps::routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                              void* stream, std::string& err) {
    return routed_run(il, w, out, shared_out, stream, err);
}

}  // namespace basalt::models::deepseek41
