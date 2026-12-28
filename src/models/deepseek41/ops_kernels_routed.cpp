// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"

namespace basalt::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    const bool split_peers = tier_->peer_split().on() && tier_->peers().size() > 1;
    const int n_peers = split_peers ? (int) tier_->peers().size() : (tier_->peer_for(tl) ? 1 : 0);
    core::PeerExperts* single_peer = (!split_peers && n_peers == 1) ? tier_->peer_for(tl) : nullptr;
    PeerArmAll armed;
    if (n_peers > 0) {
        (void) cudaStreamQuery(st);
        if (tier_->has_peer_moves()) {
            if (split_peers) {
                for (int c = 0; c < n_peers; ++c) {
                    if (!tier_->has_peer_move_on(c, tl)) continue;
                    core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                    if (p && !p->prepare_for_copy_pump(err)) return false;
                }
            } else if (tier_->has_peer_move_on(tier_->peer_card_index(tl), tl) &&
                       !single_peer->prepare_for_copy_pump(err)) {
                return false;
            }
        }
    }
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    bool peer_reduce[PeerArmAll::kMax] = {};
    if (n_peers > 0) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        const int64_t pgroups = split_peers
            ? -std::clamp<int64_t>((int64_t) ((T * K + n_peers - 1) / n_peers) + 2, 3, 128)
            : core::policy::peer_groups(T);
        if (split_peers) {
            for (int c = 0; c < n_peers; ++c) {
                core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                if (!p->arm(limited, h_x_, T, K, pgroups, err)) return false;
                armed.add(p);
                peer_reduce[c] = p->armed_p2p_reduce();
            }
        } else {
            if (!single_peer->arm(limited, h_x_, T, K, pgroups, err)) return false;
            armed.add(single_peer);
            peer_reduce[0] = single_peer->armed_p2p_reduce();
        }
    }
    await_ids(st, T * K);
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    bool cpu = false, reading = false, on_peer = false;
    int8_t u_pcard[core::ExpertTier::kMaxK];
    bool peer_has_work[PeerArmAll::kMax] = {};
    bool peer_has_fetched[PeerArmAll::kMax] = {};
    const int fetch_card = tier_->peer_card_index(tl);
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
        if (lk.peer[i]) {
            on_peer = true;
            if (split_peers) {
                const int pc = lk.fetched[i] ? (lk.fetch_card[i] >= 0 ? (int) lk.fetch_card[i] : fetch_card)
                                             : tier_->home_card(tl, uniq[i]);
                u_pcard[i] = (int8_t) pc;
                if (pc >= 0 && pc < n_peers) {
                    peer_has_work[pc] = true;
                    if (lk.fetched[i]) peer_has_fetched[pc] = true;
                }
            } else {
                u_pcard[i] = 0;
                peer_has_work[0] = true;
                if (lk.fetched[i]) peer_has_fetched[0] = true;
            }
        } else {
            u_pcard[i] = -1;
        }
    }
    bool all_p2p_direct = n_peers > 0;
    bool all_p2p_signal = n_peers > 0;
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            if (!peer_has_work[c]) continue;
            const core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            all_p2p_direct = all_p2p_direct && p->p2p_output();
            all_p2p_signal = all_p2p_signal && p->p2p_signal();
        }
    } else if (single_peer) {
        all_p2p_direct = single_peer->p2p_output();
        all_p2p_signal = single_peer->p2p_signal();
    }
    const bool p2p_direct = all_p2p_direct;
    const bool p2p_join = p2p_direct && all_p2p_signal && on_peer && !cpu && !reading;
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // the second cards' plans first: their shares wait for them, and their rows run concurrently with main + CPU
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            armed.disarm(c);
            if (!peer_has_work[c]) {
                if (!p->raise(tl, nullptr, nullptr, err, 0, nullptr)) return false;
                continue;
            }
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < T * K; ++r) {
                const int u = uidx[r];
                kind[r] = (lk.peer[u] && u_pcard[u] == c) ? (lk.fetched[u] ? 3 : 2) : 0;
            }
            if (!p->raise(tl, h_ids_, kind, err, p2p_join ? peer_seq : 0, h_w_)) return false;
        }
    } else if (single_peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        armed.disarm(0);
        if (!single_peer->raise(tl, h_ids_, kind, err, p2p_join ? peer_seq : 0, h_w_)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed.
    // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne)]. ptr starts at offset 0 (8-byte
    // aligned by dev_plan's 256-byte alignment).
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        constexpr size_t kMaxCompactWords = 3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxCompactWords * 4 <= kPlanSlotBytes, "packed window plan fits plan slot");
        uint32_t words[kMaxCompactWords];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int total_words = off_tok + ne;
        std::memcpy(words, pl.ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, pl.start, (size_t) (ng + 1) * sizeof(int32_t));
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, pl.dst, (size_t) ne * sizeof(int32_t));
        std::memcpy(words + off_tok, pl.tok, (size_t) ne * sizeof(int32_t));
        put_words(words, dev_plan, total_words, stream);
        auto* dp = static_cast<uint32_t*>(dev_plan);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il],
                                               reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + off_start),
                                               reinterpret_cast<const int32_t*>(dp + off_ng),
                                               reinterpret_cast<const int32_t*>(dp + off_dst),
                                               reinterpret_cast<const int32_t*>(dp + off_tok), ng, ne, act_buf, ex_scr_,
                                               ex_rows_, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: device-descriptor v8_dev (1 launch/stage, 0 host rate-bucketing) when all
    // experts are PAIR1, falling back to host-bucketed v8 for mixed/non-PAIR1 EXL3 packs.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (has_v8_dev_ && d_v8_descs_ != nullptr) {
            unsigned long long ptr[core::ExpertTier::kMaxK];
            int32_t gstart[core::ExpertTier::kMaxK + 1];
            int32_t dst[kLookupK], tok_i[kLookupK];
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                ptr[ng] = (unsigned long long) lk.dev[i];
                gstart[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    dst[ne] = row[j];
                    tok_i[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            if (ng == 0) return true;
            gstart[ng] = ne;
            const int n_ids = T * K;
            // Pack [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | eid(T*K)].
            constexpr size_t kMaxV8DevWords = 3 * core::ExpertTier::kMaxK + 3 * kLookupK + 4;
            static_assert(kMaxV8DevWords * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8_dev plan fits ex_plan");
            uint32_t words[kMaxV8DevWords];
            const int off_start = 2 * ng;
            const int off_ng = off_start + ng + 1;
            const int off_dst = off_ng + 1;
            const int off_tok = off_dst + ne;
            const int off_eid = off_tok + ne;
            const int total_words = off_eid + n_ids;
            std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            std::memcpy(words + off_dst, dst, (size_t) ne * 4);
            std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
            std::memcpy(words + off_eid, h_ids_, (size_t) n_ids * 4);
            put_words(words, dev_plan_base, total_words, stream);
            auto* dp = (uint32_t*) dev_plan_base;
            // On Blackwell (sm_120), PDL early-launch at wide ng > 6 floods all 170 SMs with spinning
            // exl3_mid_v8_dev_kernel pdl_wait() blocks (~90-105us vs 8.9us plain on identical 5090s) and starves
            // the trailing waves of exl3_pair_bands_v8_dev_kernel. Keep PDL only for small solo grids (ng <= 6).
            kernels::PdlScope pdl(ng <= 6);
            kernels::exl3_expert_grouped_v8_dev(n, g_.n_ff_exp, d_v8_descs_ + (size_t) il * (size_t) g_.n_expert,
                                                (const int32_t*) (dp + off_eid), (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                ng, ne, (const float*) act_buf, ex_scr_, ex_rows_, stream, ng,
                                                g_.clamp_exp[(size_t) il]);
            return true;
        }
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            if (!tier_->await_fetch(st, err)) return false;
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    // the second cards' fetched experts run once their copies land, long after these launches
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c)
            if (peer_has_fetched[c] && !tier_->peers()[(size_t) c]->run_fetched(err)) return false;
    } else if (single_peer && !single_peer->run_fetched(err)) {
        return false;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second cards' rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    WindowRowPtrs rp{};
    rp.dev_rows = ex_rows_;
    rp.host_rows = d_rows_;
    rp.zero_row = tier_->zero_row();
    const int single_pc = (!split_peers && single_peer) ? tier_->peer_card_index(tl) : -1;
    bool any_peer_reduced = false;
    for (int r = 0; r < T * K; ++r) {
        const int u = uidx[r];
        const bool peer_res_red = lk.peer[u] && !lk.fetched[u] &&
            (split_peers ? (u_pcard[u] >= 0 && peer_reduce[u_pcard[u]]) : (single_pc >= 0 && peer_reduce[0]));
        if (peer_res_red) {
            const int pc = split_peers ? (int) u_pcard[u] : single_pc;
            rp.peer_mask[r / K] |= (uint8_t) (1u << pc);
            any_peer_reduced = true;
            rp.set(r, 2u);
            continue;
        }
        const bool peer_p2p = lk.peer[u] && (split_peers ? (u_pcard[u] >= 0 && tier_->peers()[(size_t) u_pcard[u]]->p2p_output())
                                                         : p2p_direct);
        const uint8_t kind = (lk.dev[u] || peer_p2p) ? 0u : (lk.dropped[u] ? 2u : 1u);
        rp.set(r, kind);
    }
    if (any_peer_reduced) {
        rp.peer_acc = ex_peer_acc_;
        rp.peer_stride = ex_peer_acc_rows_;
    }
    if (p2p_join) {
        if (split_peers) {
            uint32_t mask = 0u;
            for (int c = 0; c < n_peers; ++c)
                if (peer_has_work[c]) mask |= (1u << c);
            kernels::wait_words_mask(d_peer_join_, mask, peer_seq, stream);
        } else {
            kernels::wait_word(d_peer_join_ + tier_->peer_card_index(tl), peer_seq, stream);
        }
    } else if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
    // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    // the CPU's share ran while the GPU works; its rows land in their rows
    if (cpu) join.now();
    if (reading) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;
    }
    if (cpu || reading) tier_->promote(tl, lk);
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while all cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer streams before reusing staging or slots.
    const bool defer_peer_finish =
        p2p_join && shared_out != nullptr && tl + 1 < m_.tier_layers(card_) &&
        (split_peers || tier_->peer_for(tl + 1) == single_peer);
    if (!defer_peer_finish) {
        if (split_peers) {
            for (int c = 0; c < n_peers; ++c)
                if (!tier_->peers()[(size_t) c]->finish(nullptr, err)) return false;
        } else if (single_peer && !single_peer->finish(nullptr, err)) {
            return false;
        }
    }
    jw.raise();
    tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    tier_->pump(-1, 2 + T);
    for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
    sc_->ids_read[0] = false;
    return overlap_ok;
}

bool KernelOps::routed_launch_bank(int il, int T, const float* w, float* out, float* shared_out, int bank, void* stream,
                                   std::string& err) {
    const int half = m_.batch_rows() / 2;
    const int K = g_.n_used;
    if (bank < 0 || bank > 1 || T <= 0 || T > half || T * K > kLookupK) {
        err = "deepseek41: invalid ping-pong bank geometry";
        return false;
    }
    if ((pending_routed_[0] && pending_routed_[0]->active) || (pending_routed_[1] && pending_routed_[1]->active)) {
        err = "deepseek41: ping-pong routed launch while another bank is still active";
        return false;
    }
    if (!pending_routed_[bank]) pending_routed_[bank] = std::make_unique<PendingRouted>();
    PendingRouted& pr = *pending_routed_[bank];
    pr.active = false;

    const int tl = il - tier_lo_;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int n = g_.n_embd;
    const int tok_off = bank == 0 ? 0 : half;
    const int ent_off = tok_off * K;
    float* hx = h_x_ + (size_t) tok_off * (size_t) n;
    int32_t* hids = h_ids_ + ent_off;
    float* hw = h_w_ ? (h_w_ + ent_off) : nullptr;
    float* hrows = h_rows_ + (size_t) ent_off * (size_t) n;
    float* drows = d_rows_ + (size_t) ent_off * (size_t) n;
    float* exrows = ex_rows_ + (size_t) ent_off * (size_t) n;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el)
        ? (const void*) ((const float*) ex_xf32_ + (size_t) tok_off * (size_t) n)
        : (const void*) ((const uint8_t*) ex_xq_ + (bank == 0 ? 0u : kernels::native_q8_1_bytes(n, half)));
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const bool split_peers = tier_->peer_split().on() && tier_->peers().size() > 1;
    const int n_peers = split_peers ? (int) tier_->peers().size() : (tier_->peer_for(tl) ? 1 : 0);
    core::PeerExperts* single_peer = (!split_peers && n_peers == 1) ? tier_->peer_for(tl) : nullptr;
    PeerArmAll armed;
    if (n_peers > 0) {
        (void) cudaStreamQuery(st);
        if (tier_->has_peer_moves()) {
            if (split_peers) {
                for (int c = 0; c < n_peers; ++c) {
                    if (!tier_->has_peer_move_on(c, tl)) continue;
                    core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                    if (p && !p->prepare_for_copy_pump(err)) return false;
                }
            } else if (tier_->has_peer_move_on(tier_->peer_card_index(tl), tl) &&
                       !single_peer->prepare_for_copy_pump(err)) {
                return false;
            }
        }
    }
    tier_->pump(tl, 0);
    bool peer_reduce[PeerArmAll::kMax] = {};
    if (n_peers > 0) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        const int64_t pgroups = split_peers
            ? -std::clamp<int64_t>((int64_t) ((T * K + n_peers - 1) / n_peers) + 2, 3, 128)
            : core::policy::peer_groups(T);
        if (split_peers) {
            for (int c = 0; c < n_peers; ++c) {
                core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                if (!p->arm(limited, hx, T, K, pgroups, err)) return false;
                armed.add(p);
                peer_reduce[c] = p->armed_p2p_reduce();
            }
        } else {
            if (!single_peer->arm(limited, hx, T, K, pgroups, err)) return false;
            armed.add(single_peer);
            peer_reduce[0] = single_peer->armed_p2p_reduce();
        }
    }
    await_ids(st, T * K, bank);
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];
    std::memset(pr.start, 0, sizeof(pr.start));
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = hids[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++pr.start[u + 1];
        }
    for (int u = 0; u < nu; ++u) pr.start[u + 1] += pr.start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(pr.start, pr.start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (hids[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            pr.tok[j] = r / K;
            pr.row[j] = r;
        }
    }
    if (!tier_->lookup(tl, uniq, nu, pr.lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, pr.lk, pr.start);
    bool cpu = false, reading = false, on_peer = false;
    int8_t u_pcard[core::ExpertTier::kMaxK];
    bool peer_has_work[PeerArmAll::kMax] = {};
    bool peer_has_fetched[PeerArmAll::kMax] = {};
    const int fetch_card = tier_->peer_card_index(tl);
    for (int i = 0; i < nu; ++i) {
        cpu = cpu || (!pr.lk.dev[i] && !pr.lk.peer[i] && !pr.lk.reading[i] && !pr.lk.dropped[i]);
        reading = reading || pr.lk.reading[i];
        if (pr.lk.peer[i]) {
            on_peer = true;
            if (split_peers) {
                const int pc = pr.lk.fetched[i] ? (pr.lk.fetch_card[i] >= 0 ? (int) pr.lk.fetch_card[i] : fetch_card)
                                                : tier_->home_card(tl, uniq[i]);
                u_pcard[i] = (int8_t) pc;
                if (pc >= 0 && pc < n_peers) {
                    peer_has_work[pc] = true;
                    if (pr.lk.fetched[i]) peer_has_fetched[pc] = true;
                }
            } else {
                u_pcard[i] = 0;
                peer_has_work[0] = true;
                if (pr.lk.fetched[i]) peer_has_fetched[0] = true;
            }
        } else {
            u_pcard[i] = -1;
        }
    }
    bool all_p2p_direct = n_peers > 0;
    bool all_p2p_signal = n_peers > 0;
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            if (!peer_has_work[c]) continue;
            const core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            all_p2p_direct = all_p2p_direct && p->p2p_output();
            all_p2p_signal = all_p2p_signal && p->p2p_signal();
        }
    } else if (single_peer) {
        all_p2p_direct = single_peer->p2p_output();
        all_p2p_signal = single_peer->p2p_signal();
    }
    const bool p2p_direct = all_p2p_direct;
    const bool p2p_sig_active = p2p_direct && all_p2p_signal && on_peer;
    uint32_t peer_seq = 0;
    if (p2p_sig_active) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            armed.disarm(c);
            if (!peer_has_work[c]) {
                if (!p->raise(tl, nullptr, nullptr, err, 0, nullptr, 0)) return false;
                continue;
            }
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < T * K; ++r) {
                const int u = uidx[r];
                kind[r] = (pr.lk.peer[u] && u_pcard[u] == c) ? (pr.lk.fetched[u] ? 3 : 2) : 0;
            }
            if (!p->raise(tl, hids, kind, err, p2p_sig_active ? peer_seq : 0, hw, tok_off)) return false;
        }
    } else if (single_peer) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !pr.lk.peer[uidx[r]] ? 0 : pr.lk.fetched[uidx[r]] ? 3 : 2;
        armed.disarm(0);
        if (!single_peer->raise(tl, hids, kind, err, p2p_sig_active ? peer_seq : 0, hw, tok_off)) return false;
    }
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, hx, pr.lk, pr.start, pr.tok, pr.row, hrows);
        join.tier = tier_.get();
    }
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        constexpr size_t kMaxCompactWords = 3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        uint32_t words[kMaxCompactWords];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int total_words = off_tok + ne;
        std::memcpy(words, pl.ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, pl.start, (size_t) (ng + 1) * sizeof(int32_t));
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, pl.dst, (size_t) ne * sizeof(int32_t));
        std::memcpy(words + off_tok, pl.tok, (size_t) ne * sizeof(int32_t));
        put_words(words, dev_plan, total_words, stream);
        auto* dp = static_cast<uint32_t*>(dev_plan);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il],
                                               reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + off_start),
                                               reinterpret_cast<const int32_t*>(dp + off_ng),
                                               reinterpret_cast<const int32_t*>(dp + off_dst),
                                               reinterpret_cast<const int32_t*>(dp + off_tok), ng, ne, act_buf, ex_scr_,
                                               exrows, stream);
    };
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (has_v8_dev_ && d_v8_descs_ != nullptr) {
            unsigned long long ptr[core::ExpertTier::kMaxK];
            int32_t gstart[core::ExpertTier::kMaxK + 1];
            int32_t dst[kLookupK], tok_i[kLookupK];
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!pr.lk.dev[i] || pr.lk.fetched[i] != fetched) continue;
                ptr[ng] = (unsigned long long) pr.lk.dev[i];
                gstart[ng] = ne;
                for (int j = pr.start[i]; j < pr.start[i + 1]; ++j) {
                    dst[ne] = pr.row[j];
                    tok_i[ne] = pr.tok[j];
                    ++ne;
                }
                ++ng;
            }
            if (ng == 0) return true;
            gstart[ng] = ne;
            const int n_ids = T * K;
            constexpr size_t kMaxV8DevWords = 3 * core::ExpertTier::kMaxK + 3 * kLookupK + 4;
            uint32_t words[kMaxV8DevWords];
            const int off_start = 2 * ng;
            const int off_ng = off_start + ng + 1;
            const int off_dst = off_ng + 1;
            const int off_tok = off_dst + ne;
            const int off_eid = off_tok + ne;
            const int total_words = off_eid + n_ids;
            std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            std::memcpy(words + off_dst, dst, (size_t) ne * 4);
            std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
            std::memcpy(words + off_eid, hids, (size_t) n_ids * 4);
            put_words(words, dev_plan_base, total_words, stream);
            auto* dp = (uint32_t*) dev_plan_base;
            // On Blackwell (sm_120), PDL early-launch at wide ng > 6 floods all 170 SMs with spinning
            // exl3_mid_v8_dev_kernel pdl_wait() blocks (~90-105us vs 8.9us plain on identical 5090s) and starves
            // the trailing waves of exl3_pair_bands_v8_dev_kernel. Keep PDL only for small solo grids (ng <= 6).
            kernels::PdlScope pdl(ng <= 6);
            kernels::exl3_expert_grouped_v8_dev(n, g_.n_ff_exp, d_v8_descs_ + (size_t) il * (size_t) g_.n_expert,
                                                (const int32_t*) (dp + off_eid), (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                ng, ne, (const float*) act_buf, ex_scr_, exrows, stream, ng,
                                                g_.clamp_exp[(size_t) il]);
            return true;
        }
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!pr.lk.dev[i] || pr.lk.fetched[i] != fetched) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) pr.lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = pr.start[i]; j < pr.start[i + 1]; ++j) {
                dst[ne] = pr.row[j];
                tok_i[ne] = pr.tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0], off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0], off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1, off_tok = off_dst + ne;
        const int off_vec = off_tok + ne, off_dn = off_vec + ng, off_gui = off_dn + ng, off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, exrows, stream, g_.clamp_exp[(size_t) il]);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !pr.lk.dev[i0] || pr.lk.fetched[i0] != fetched) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !pr.lk.dev[i] || pr.lk.fetched[i] != fetched) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) pr.lk.dev[i];
                pl.start[ng] = ne;
                for (int j = pr.start[i]; j < pr.start[i + 1]; ++j) {
                    pl.dst[ne] = pr.row[j];
                    pl.tok[ne] = pr.tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!pr.lk.dev[i] || pr.lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) pr.lk.dev[i];
                pl.start[ng] = ne;
                for (int j = pr.start[i]; j < pr.start[i + 1]; ++j) {
                    pl.dst[ne] = pr.row[j];
                    pl.tok[ne] = pr.tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            if (!tier_->await_fetch(st, err)) return false;
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c)
            if (peer_has_fetched[c] && !tier_->peers()[(size_t) c]->run_fetched(err)) return false;
    } else if (single_peer && !single_peer->run_fetched(err)) {
        return false;
    }
    // hids is no longer read after peer raise and GPU plan pack; reset it immediately for this bank.
    for (int r = 0; r < T * K; ++r) hids[r] = kIdPending;
    sc_->ids_read[bank] = false;

    WindowRowPtrs rp{};
    rp.dev_rows = exrows;
    rp.host_rows = drows;
    rp.zero_row = tier_->zero_row();
    const int single_pc = (!split_peers && single_peer) ? tier_->peer_card_index(tl) : -1;
    bool any_peer_reduced = false;
    for (int r = 0; r < T * K; ++r) {
        const int u = uidx[r];
        const bool peer_res_red = pr.lk.peer[u] && !pr.lk.fetched[u] &&
            (split_peers ? (u_pcard[u] >= 0 && peer_reduce[u_pcard[u]]) : (single_pc >= 0 && peer_reduce[0]));
        if (peer_res_red) {
            const int pc = split_peers ? (int) u_pcard[u] : single_pc;
            rp.peer_mask[r / K] |= (uint8_t) (1u << pc);
            any_peer_reduced = true;
            rp.set(r, 2u);
            continue;
        }
        const bool peer_p2p = pr.lk.peer[u] && (split_peers ? (u_pcard[u] >= 0 && tier_->peers()[(size_t) u_pcard[u]]->p2p_output())
                                                            : p2p_direct);
        const uint8_t kind = (pr.lk.dev[u] || peer_p2p) ? 0u : (pr.lk.dropped[u] ? 2u : 1u);
        rp.set(r, kind);
    }
    if (any_peer_reduced) {
        rp.peer_acc = ex_peer_acc_ + (size_t) tok_off * (size_t) n;
        rp.peer_stride = ex_peer_acc_rows_;
    }
    uint32_t pmask = 0u;
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c)
            if (peer_has_work[c]) pmask |= (1u << c);
    }
    pr.il = il;
    pr.tl = tl;
    pr.T = T;
    pr.bank = bank;
    pr.tok_off = tok_off;
    pr.ent_off = ent_off;
    pr.w = w;
    pr.out = out;
    pr.shared_out = shared_out;
    pr.cpu = cpu;
    pr.reading = reading;
    pr.on_peer = on_peer;
    pr.p2p_sig_active = p2p_sig_active;
    pr.split_peers = split_peers;
    pr.n_peers = n_peers;
    pr.single_peer = single_peer;
    pr.peer_seq = peer_seq;
    pr.peer_mask = pmask;
    pr.rp = rp;
    pr.active = true;
    join.tier = nullptr;   // transfer CPU join ownership to routed_complete_bank
    (void) cudaStreamQuery(st);
    return true;
}

bool KernelOps::routed_complete_bank(int bank, bool allow_promote, int total_rows, void* stream, std::string& err) {
    if (bank < 0 || bank > 1 || !pending_routed_[bank] || !pending_routed_[bank]->active) return true;
    PendingRouted& pr = *pending_routed_[bank];
    pr.active = false;
    const int n = g_.n_embd;
    float* hx = h_x_ + (size_t) pr.tok_off * (size_t) n;
    float* hrows = h_rows_ + (size_t) pr.ent_off * (size_t) n;
    if (pr.cpu) tier_->finish_cpu();
    if (pr.reading) {
        if (!tier_->run_reading_cpu(pr.tl, hx, pr.lk, pr.start, pr.tok, pr.row, hrows, err)) return false;
    }
    if (pr.split_peers) {
        for (int c = 0; c < pr.n_peers; ++c)
            if (!tier_->peers()[(size_t) c]->finish(nullptr, err)) return false;
    } else if (pr.single_peer && !pr.single_peer->finish(nullptr, err)) {
        return false;
    }
    if (allow_promote && (pr.cpu || pr.reading)) tier_->promote(pr.tl, pr.lk);
    std::atomic_thread_fence(std::memory_order_release);
    if (pr.p2p_sig_active) {
        if (pr.split_peers) {
            kernels::wait_words_mask(d_peer_join_, pr.peer_mask, pr.peer_seq, stream);
        } else {
            kernels::wait_word(d_peer_join_ + tier_->peer_card_index(pr.tl), pr.peer_seq, stream);
        }
    } else if (pr.cpu || pr.reading || pr.on_peer) {
        const uint32_t jv = ++sc_->join_seq;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) h_join_ = jv;
        kernels::wait_word(d_join_, jv, stream);
    }
    weighted_sum_window(pr.rp, pr.w, pr.T, g_.n_used, n, pr.out, stream, pr.shared_out);
    if (allow_promote) {
        tier_->mark_gap((cudaStream_t) stream);
        tier_->pump(-1, 2 + total_rows);
    }
    return true;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
void KernelOps::await_ids(cudaStream_t st, int n_ids, int bank) {
    if (sc_->ids_read[bank]) {   // a layer that failed left its ids behind
        core::window_sync::host_sync(st);
        return;
    }
    sc_->ids_read[bank] = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    const int ent_off = bank == 0 ? 0 : (m_.batch_rows() / 2) * g_.n_used;
    const volatile int32_t* ids = h_ids_ + ent_off;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return;
            }
            platform::cpu_relax();
        }
    }
    core::window_sync::host_sync(st);
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err) {
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    const bool split_peers = tier_->peer_split().on() && tier_->peers().size() > 1;
    const int n_peers = split_peers ? (int) tier_->peers().size() : (tier_->peer_for(tl) ? 1 : 0);
    core::PeerExperts* single_peer = (!split_peers && n_peers == 1) ? tier_->peer_for(tl) : nullptr;
    PeerArmAll armed;
    if (n_peers > 0) {
        (void) cudaStreamQuery(st);
        if (tier_->has_peer_moves()) {
            if (split_peers) {
                for (int c = 0; c < n_peers; ++c) {
                    if (!tier_->has_peer_move_on(c, tl)) continue;
                    core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                    if (p && !p->prepare_for_copy_pump(err)) return false;
                }
            } else if (tier_->has_peer_move_on(tier_->peer_card_index(tl), tl) &&
                       !single_peer->prepare_for_copy_pump(err)) {
                return false;
            }
        }
    }
    tier_->pump(tl, 0);
    bool peer_reduce[PeerArmAll::kMax] = {};
    if (n_peers > 0) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        const int64_t pgroups = core::policy::peer_groups(1);
        if (split_peers) {
            for (int c = 0; c < n_peers; ++c) {
                core::PeerExperts* p = tier_->peers()[(size_t) c].get();
                if (!p->arm(limited, h_x_, 1, K, pgroups, err)) return false;
                armed.add(p);
                peer_reduce[c] = p->armed_p2p_reduce();
            }
        } else {
            if (!single_peer->arm(limited, h_x_, 1, K, pgroups, err)) return false;
            armed.add(single_peer);
            peer_reduce[0] = single_peer->armed_p2p_reduce();
        }
    }
    if (shared_out) await_ids(st, K);
    else core::window_sync::host_sync(st);
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    const int n_fetched = tier_->fetch(tl, lk);
    bool cpu = false, reading = false, on_peer = false;
    int8_t k_pcard[kMaxK];
    bool peer_has_work[PeerArmAll::kMax] = {};
    bool peer_has_fetched[PeerArmAll::kMax] = {};
    const int fetch_card = tier_->peer_card_index(tl);
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        if (lk.peer[k]) {
            on_peer = true;
            if (split_peers) {
                const int pc = lk.fetched[k] ? (lk.fetch_card[k] >= 0 ? (int) lk.fetch_card[k] : fetch_card)
                                             : tier_->home_card(tl, lk.experts[k]);
                k_pcard[k] = (int8_t) pc;
                if (pc >= 0 && pc < n_peers) {
                    peer_has_work[pc] = true;
                    if (lk.fetched[k]) peer_has_fetched[pc] = true;
                }
            } else {
                k_pcard[k] = 0;
                peer_has_work[0] = true;
                if (lk.fetched[k]) peer_has_fetched[0] = true;
            }
        } else {
            k_pcard[k] = -1;
        }
    }
    bool all_p2p_direct = n_peers > 0;
    bool all_p2p_signal = n_peers > 0;
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            if (!peer_has_work[c]) continue;
            const core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            all_p2p_direct = all_p2p_direct && p->p2p_output();
            all_p2p_signal = all_p2p_signal && p->p2p_signal();
        }
    } else if (single_peer) {
        all_p2p_direct = single_peer->p2p_output();
        all_p2p_signal = single_peer->p2p_signal();
    }
    const bool p2p_direct = all_p2p_direct;
    const bool p2p_join = p2p_direct && all_p2p_signal && on_peer && !cpu && !reading;
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c) {
            core::PeerExperts* p = tier_->peers()[(size_t) c].get();
            armed.disarm(c);
            if (!peer_has_work[c]) {
                if (!p->raise(tl, nullptr, nullptr, err, 0, nullptr)) return false;
                continue;
            }
            int32_t kind[kLookupK] = {};
            for (int k = 0; k < K; ++k) kind[k] = (lk.peer[k] && k_pcard[k] == c) ? (lk.fetched[k] ? 3 : 2) : 0;
            if (!p->raise(tl, lk.experts, kind, err, p2p_join ? peer_seq : 0, h_w_)) return false;
        }
    } else if (single_peer) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        armed.disarm(0);
        if (!single_peer->raise(tl, lk.experts, kind, err, p2p_join ? peer_seq : 0, h_w_)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    if (per_expert && layer_is_exl3(el) && has_v8_dev_ && d_v8_descs_ != nullptr) {
        const auto make_plan_v8 = [&](ExpertPlan& pl, bool fetched) {
            for (int k = 0; k < K; ++k) pl.eid[k] = lk.experts[k];
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const kernels::Exl3ExpertDesc* layer_descs = d_v8_descs_ + (size_t) il * (size_t) g_.n_expert;
        const int nhits = make_plan_v8(*h_plan_, false);
        const auto gpu_share_v8 = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::PdlScope pdl(true);
            kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, layer_descs, dp->eid, dp->ptr, dp->start, dp->ng,
                                                dp->dst, dp->tok, nhits, nhits, (const float*) act_buf, ex_scr_, ex_rows_,
                                                stream, nhits, g_.clamp_exp[(size_t) il]);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's STQ experts";
                    return false;
                }
                gpu_share_v8();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ce == cudaSuccess && ci == cudaErrorMemoryAllocation) {
                    (void) cudaGetLastError();
                    exec = nullptr;
                    gpu_share_v8();
                } else if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's STQ experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            if (exec && core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's STQ experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            std::atomic_thread_fence(std::memory_order_release);
            gpu_share_v8();
        }
        if (n_fetched) {
            ExpertPlan plan2{};
            make_plan_v8(plan2, true);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::PdlScope pdl(true);
            kernels::exl3_expert_grouped_v8_dev(g_.n_embd, g_.n_ff_exp, layer_descs, dp->eid, dp->ptr, dp->start, dp->ng,
                                                dp->dst, dp->tok, n_fetched, n_fetched, (const float*) act_buf, ex_scr_,
                                                ex_rows_, stream, n_fetched, g_.clamp_exp[(size_t) il]);
            tier_->release_fetch(st);
        }
    } else if (per_expert) {
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
            if (layer_is_exl3(el)) {
                unsigned long long ptr[kMaxK];
                int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                uint32_t vec_off[kMaxK], dn_off[kMaxK];
                int gu_t_of[kMaxK], d_t_of[kMaxK];
                size_t up_off_of[kMaxK];
                const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                int ng = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                    const kernels::NativeExpertLayout lb =
                        kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                    ptr[ng] = (unsigned long long) lk.dev[k];
                    gstart[ng] = ng;
                    dst[ng] = k;
                    tok_i[ng] = 0;
                    vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                    dn_off[ng] = (uint32_t) lb.down_off;
                    gu_t_of[ng] = gt;
                    d_t_of[ng] = dt;
                    up_off_of[ng] = lb.up_off;
                    ++ng;
                }
                if (ng == 0) return;
                gstart[ng] = ng;
                int32_t gu_idx[kMaxK], d_idx[kMaxK];
                kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[g0]) {
                        const int t = gu_t_of[g0], off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                        gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                    }
                    if (!ddone[g0]) {
                        const int t = d_t_of[g0], off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                uint32_t words[9 * kMaxK + 4];
                const int off_start = 2 * ng;
                const int off_ng = off_start + ng + 1;
                const int off_dst = off_ng + 1;
                const int off_tok = off_dst + ng;
                const int off_vec = off_tok + ng;
                const int off_dn = off_vec + ng;
                const int off_gui = off_dn + ng;
                const int off_di = off_gui + ng;
                const int total_words = off_di + ng;
                std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                words[off_ng] = (uint32_t) ng;
                std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                put_words(words, dev_plan_base, total_words, stream);
                auto* dp = (uint32_t*) dev_plan_base;
                kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                g_.clamp_exp[(size_t) il]);
                return;
            }
            bool done[kMaxK] = {};
            int bucket = 0;
            for (int k0 = 0; k0 < K; ++k0) {
                if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                ExpertPlan pl{};
                int m = 0;
                for (int k = k0; k < K; ++k) {
                    if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                    if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                    done[k] = true;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) slot_dev;
                const kernels::NativeExpertLayout lb =
                    kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                       dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                ++bucket;
            }
        };
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        const int nhits = make_plan(*h_plan_, false);
        const auto gpu_share = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    err = "deepseek41: cannot capture a layer's experts";
                    return false;
                }
                gpu_share();
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                if (g) cudaGraphDestroy(g);
                if (ce == cudaSuccess && ci == cudaErrorMemoryAllocation) {   // only retry a successfully captured body
                    (void) cudaGetLastError();
                    exec = nullptr;
                    gpu_share();
                } else if (ci != cudaSuccess) {
                    err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                    return false;
                }
            }
            if (exec && core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                err = "deepseek41: launching a layer's experts failed";
                return false;
            }
        } else if (!shared_out && nhits) {
            gpu_share();
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            tier_->release_fetch(st);
        }
    }
    // the second cards' fetched experts run once their copies land, long after these launches
    if (split_peers) {
        for (int c = 0; c < n_peers; ++c)
            if (peer_has_fetched[c] && !tier_->peers()[(size_t) c]->run_fetched(err)) return false;
    } else if (single_peer && !single_peer->run_fetched(err)) {
        return false;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second cards' rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    RowPtrs rp{};
    const int single_pc = (!split_peers && single_peer) ? tier_->peer_card_index(tl) : -1;
    uint32_t peer_mask = 0u;
    for (int k = 0; k < K; ++k) {
        const bool peer_res_red = lk.peer[k] && !lk.fetched[k] &&
            (split_peers ? (k_pcard[k] >= 0 && peer_reduce[k_pcard[k]]) : (single_pc >= 0 && peer_reduce[0]));
        if (peer_res_red) {
            const int pc = split_peers ? (int) k_pcard[k] : single_pc;
            peer_mask |= (1u << pc);
            rp.p[k] = nullptr;
            continue;
        }
        const bool peer_p2p = lk.peer[k] && (split_peers ? (k_pcard[k] >= 0 && tier_->peers()[(size_t) k_pcard[k]]->p2p_output())
                                                         : p2p_direct);
        rp.p[k] = (lk.dev[k] || peer_p2p) ? ex_rows_ + (size_t) k * g_.n_embd
                                          : lk.dropped[k] ? nullptr : d_rows_ + (size_t) k * g_.n_embd;
    }
    if (p2p_join) {
        if (split_peers) {
            uint32_t mask = 0u;
            for (int c = 0; c < n_peers; ++c)
                if (peer_has_work[c]) mask |= (1u << c);
            kernels::wait_words_mask(d_peer_join_, mask, peer_seq, stream);
        } else {
            kernels::wait_word(d_peer_join_ + tier_->peer_card_index(tl), peer_seq, stream);
        }
    } else if (cpu || reading || on_peer) {
        jw.word = h_join_;
        jw.value = ++sc_->join_seq;
        jw.armed = true;
        kernels::wait_word(d_join_, jw.value, stream);
    }
    weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out, peer_mask ? ex_peer_acc_ : nullptr,
                          ex_peer_acc_rows_, peer_mask);
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    // the CPU's share ran while the GPU works; its rows land in the router index's row
    if (cpu) join.now();
    if (reading) {
        if (!tier_->run_reading_cpu(tl, h_x_, lk, nullptr, nullptr, nullptr, h_rows_, err)) return false;
    }
    if (cpu || reading) tier_->promote(tl, lk);
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while all cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer streams before reusing staging or slots.
    const bool defer_peer_finish =
        p2p_join && shared_out != nullptr && tl + 1 < m_.tier_layers(card_) &&
        (split_peers || tier_->peer_for(tl + 1) == single_peer);
    if (!defer_peer_finish) {
        if (split_peers) {
            for (int c = 0; c < n_peers; ++c)
                if (!tier_->peers()[(size_t) c]->finish(nullptr, err)) return false;
        } else if (single_peer && !single_peer->finish(nullptr, err)) {
            return false;
        }
    }
    jw.raise();
    tier_->mark_gap(st);
    tier_->pump(-1, 3);
    for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read[0] = false;
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    const size_t pk_cap = attn_ ? (size_t) m_.batch_rows() * kAttnHeads * kAttnHeadDim * sizeof(float) : 0;
    const bool pk_gu = T >= 6 && attn_ && gt->type == 46 && up->type == 46 &&
                       kernels::native_mxfp8_packed_bytes(kAttnEmbd, T) <= pk_cap;
    const bool pk_dn = T >= 6 && attn_ && dn->type == 46 && (nf % 128) == 0 &&
                       kernels::native_mxfp8_packed_bytes(nf, T) <= pk_cap;
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    if (pk_gu) {
        kernels::native_mxfp8_pack_act(sh_q1_, attn_, kAttnEmbd, T, stream);
        kernels::native_mxfp8_mmvq_pair_packed(gt->ptr, up->ptr, attn_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else if (gt->type == 46 && up->type == 46) {
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    }
    adapt(il, {{At::Gate, sh_g_}, {At::Up, sh_u_}}, x, T, 0, stream);
    kernels::swiglu_clamped_q8_1(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_q2_, (int64_t) nf * T, stream);
    if (pk_dn) {
        kernels::native_mxfp8_pack_act(sh_q2_, attn_, nf, T, stream);
        kernels::native_mxfp8_mmvq_packed(dn->ptr, attn_, out, nf, kAttnEmbd, T, stream);
    } else {
        kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    }
    if (touched(il, At::Down)) {
        kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, T, nf, nf, stream);
        adapt(il, {{At::Down, out}}, sh_h_, T, 0, stream);
    }
    adapt(il, {{At::DownAfter, out}}, out, T, 0, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
