// src/models/deepseek41/prefill_ffn_ahead.cpp - PrefillFfnImpl peer share, expert read-ahead and the prefetch loop.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/ggml/ggml.h"

namespace basalt::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer or --gpu-mode split, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (!stq_peers_.empty() && tier_) {
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx >= 0 && (size_t) idx < stq_peers_.size() && stq_peers_[(size_t) idx])
            return stq_peers_[(size_t) idx].get();
    }
    return split_stq_;
}

const prefill::ShareRates* PrefillFfnImpl::stq_share_rates_for(int tl) const {
    if (tier_)
        if (const prefill::ShareRates* r = tier_->share_rates_for(tl)) return r;
    return split_stq_ ? &split_stq_rates_ : nullptr;
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

int PrefillFfnImpl::share_count() const {
    if (tier_ && !tier_->shares().empty()) return (int) tier_->shares().size();
    return split_share_ ? 1 : 0;
}

prefill::PeerShare* PrefillFfnImpl::share_at(int card) const {
    if (tier_ && !tier_->shares().empty()) {
        if (card >= 0 && (size_t) card < tier_->shares().size()) return tier_->shares()[(size_t) card].get();
        return nullptr;
    }
    return card == 0 ? split_share_ : nullptr;
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 && direct_weights(el, g_);
    const int n_ff = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) il];
    if ((n_ff % 4) == 0) {
        sl.act_quant = [n_ff, limit, el](const float* gu, void* hq, const prefill::PeerShare::Launch& l, void* stream) {
            const prefill::mmq::ClampedTails tails =
                clamped_tails_of(el, nullptr, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            prefill::mmq::swiglu_clamped_quantize(gu, nullptr, hq, el.d_type, l.rows, n_ff, limit, stream, &tails);
        };
    } else {
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
    }
    return sl;
}

// Starts peer card `card` on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
// fill the layer's rows from `at` on (or reduce into `rows_ + at * n_embd`, setting `peer_acc`). Returns end in `end`.
bool PrefillFfnImpl::start_peer(int il, int card, int T, const float* x, const float* w,
                                const std::vector<std::vector<int32_t>>& by, const std::vector<int>& peer, int64_t at,
                                int64_t& end, int32_t* map_h, const float*& peer_acc, void* stream, std::string& err,
                                void* input_ready_event, bool allow_reduce, const void* xq_main, bool keep_on_peer,
                                prefill::PeerShare* xq_src_peer) {
    peer_acc = nullptr;
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    prefill::PeerShare* sh = share_at(card);
    if (!sh) {
        err = "deepseek41: missing peer share";
        return false;
    }
    std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
    std::vector<prefill::PeerShare::Expert> ex;
    end = at;
    for (size_t i = 0; i < peer.size(); ++i) {
        const int e = peer[i];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        const bool is_on_this_peer = src.peer != nullptr && tier_->home_card(tl, e) == card;
        for (int32_t p : by[(size_t) e]) {
            tok[i].push_back(p / K);
            pair_idx[i].push_back(p);
            map_h[(size_t) p] = (int32_t) end++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = is_on_this_peer ? src.peer : src.pinned;
        x1.on_peer = is_on_this_peer;
        x1.tok = tok[i].data();
        x1.pair = pair_idx[i].data();
        x1.n = (int) tok[i].size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = keep_on_peer ? nullptr : dst;
    red.keep_on_peer = keep_on_peer;
    if (!sh->run(share_layer(il), x, T, ex, dst, stream, err, (allow_reduce && w) ? &red : nullptr, input_ready_event,
                 xq_main, xq_src_peer))
        return false;
    if (red.active) {
        peer_acc = keep_on_peer ? sh->peer_acc_ptr() : dst;
        end = keep_on_peer ? at : (at + (int64_t) T);
        for (size_t i = 0; i < peer.size(); ++i)
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
    }
    return true;
}

bool PrefillFfnImpl::wants_ahead(int T) const {
    if ((int64_t) T * (int64_t) g_.n_used >= prefillp::kAheadPairs) return true;
    // Medium chunks beyond kShortPrompt (e.g. 2K..6K tokens where the Prefill workspace is temporary and GPU 0
    // already lent its cache slots) benefit strongly from routed_ahead's cross-layer pre-staging and P2P ring-reduce
    // when free VRAM comfortably holds ahead_pool_.
    if (T > prefillp::kShortPrompt && has_share()) {
        if (ahead_ready_) return true;
        size_t free_b = 0, total_b = 0;
        const size_t need = slot_ * kAheadBlobs + (size_t) cap_ * (size_t) g_.n_used * 4 + (1ull << 30);
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need) return true;
    }
    return false;
}

bool PrefillFfnImpl::can_tree_reduce(const std::vector<int>& peers, int T) const {
    if (peers.size() < 2 || T < 1024) return false;
    for (int c : peers) {
        const prefill::PeerShare* sh = share_at(c);
        if (!sh || !sh->p2p_active() || !sh->can_reduce(T)) return false;
    }
    const prefill::PeerShare* root = share_at(peers[0]);
    if (!core::can_access_peer(root->peer_device(), device_)) return false;
    for (size_t i = 0; i < peers.size(); ++i) {
        const int di = share_at(peers[i])->peer_device();
        if (!core::can_access_peer(di, device_)) return false;
        for (size_t j = i + 1; j < peers.size(); ++j) {
            const int dj = share_at(peers[j])->peer_device();
            if (!core::can_access_peer(di, dj) || !core::can_access_peer(dj, di)) return false;
        }
    }
    return true;
}

bool PrefillFfnImpl::ensure_tree_events(int card, std::string& err) {
    const prefill::PeerShare* sh = share_at(card);
    if (!sh || sh->peer_device() < 0) {
        err = "deepseek41: invalid peer card for P2P tree reduce";
        return false;
    }
    const size_t idx = (size_t) card;
    if (tree_ev_.size() <= idx) {
        tree_ev_.resize(idx + 1);
        tree_ev_dev_.resize(idx + 1, -1);
    }
    const size_t need = (size_t) (kTreeRing * kTreeBanksPerCard * kTreeMaxSlices);
    if (tree_ev_[idx].size() == need) return true;
    const int dev = sh->peer_device();
    tree_ev_dev_[idx] = dev;
    tree_ev_[idx].assign(need, nullptr);
    core::OnDevice od(dev);
    for (size_t i = 0; i < need; ++i) {
        const cudaError_t e = cudaEventCreateWithFlags(&tree_ev_[idx][i], cudaEventDisableTiming);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: cannot create P2P tree event: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool PrefillFfnImpl::launch_peer_reduce_tree(int buf, const std::vector<int>& tree_peers, int T, float* acc_dst,
                                             std::vector<void*>& done_evs, std::string& err,
                                             std::vector<void*>* rx_done_evs) {
    done_evs.clear();
    if (rx_done_evs) rx_done_evs->clear();
    const int M = (int) tree_peers.size();
    if (M < 2) return true;
    std::vector<prefill::PeerShare*> sh((size_t) M);
    std::vector<int> dev((size_t) M);
    std::vector<float*> acc((size_t) M);
    std::vector<cudaStream_t> sout((size_t) M);
    std::vector<cudaStream_t> sret((size_t) M);
    std::vector<cudaEvent_t> ready_ev((size_t) M);
    std::vector<cudaEvent_t> consumed_ev((size_t) M);
    for (int p = 0; p < M; ++p) {
        sh[(size_t) p] = share_at(tree_peers[(size_t) p]);
        if (!sh[(size_t) p]->drain_submit(err)) return false;
        if (!ensure_tree_events(tree_peers[(size_t) p], err)) return false;
        dev[(size_t) p] = sh[(size_t) p]->peer_device();
        acc[(size_t) p] = sh[(size_t) p]->peer_acc_ptr();
        sout[(size_t) p] = (cudaStream_t) sh[(size_t) p]->peer_out_stream();
        sret[(size_t) p] = (cudaStream_t) sh[(size_t) p]->peer_act_stream();
        ready_ev[(size_t) p] = (cudaEvent_t) sh[(size_t) p]->peer_acc_ready_event();
        consumed_ev[(size_t) p] = (cudaEvent_t) sh[(size_t) p]->peer_acc_consumed_event();
        if (!acc[(size_t) p] || !sout[(size_t) p] || !ready_ev[(size_t) p] || !consumed_ev[(size_t) p]) {
            err = "deepseek41: missing peer reduction state for P2P tree reduce";
            return false;
        }
    }

    const int64_t n_embd = g_.n_embd;
    const int buf_off = (buf & (kTreeRing - 1)) * kTreeBanksPerCard * kTreeMaxSlices;

    // Order each peer's return stream behind its own compute stream.
    for (int p = 0; p < M; ++p) {
        core::OnDevice od(dev[(size_t) p]);
        const cudaError_t e = cudaStreamWaitEvent(sout[(size_t) p], ready_ev[(size_t) p], 0);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: P2P reduce wait ready: ") + cudaGetErrorString(e);
            return false;
        }
    }

    // For M >= 3 peers, run a pipelined S-super-slice Ring Reduce-Scatter across all M peers simultaneously
    // (zero 2-to-1 fan-in; each peer reads only (M-1)/M of the buffer) overlapped with direct Gather-to-G0 on sret.
    if (M >= 3 && M - 1 <= kTreeBanksPerCard) {
        const int S = (T >= 4096) ? 4 : (T >= 1024 ? 2 : 1);
        const int steps = M - 1;
        auto seg_bounds = [&](int s, int c, int64_t& off, int64_t& len) {
            const int st0 = (int) (((int64_t) T * s) / S);
            const int st1 = (int) (((int64_t) T * (s + 1)) / S);
            const int span = st1 - st0;
            const int t0 = st0 + (int) (((int64_t) span * c) / M);
            const int t1 = st0 + (int) (((int64_t) span * (c + 1)) / M);
            off = (int64_t) t0 * n_embd;
            len = (int64_t) (t1 - t0) * n_embd;
        };
        auto ev_at = [&](int peer_idx, int step, int s) -> cudaEvent_t {
            const int card = tree_peers[(size_t) peer_idx];
            return tree_ev_[(size_t) card][(size_t) (buf_off + step * kTreeMaxSlices + s)];
        };

        for (int s = 0; s < S; ++s) {
            for (int step = 0; step < steps; ++step) {
                for (int v = 0; v < M; ++v) {
                    const int u = (v + M - 1) % M;
                    const int c = (v + M - 1 - step) % M;
                    int64_t off = 0, len = 0;
                    seg_bounds(s, c, off, len);
                    cudaEvent_t wait_ev = (step == 0) ? ready_ev[(size_t) u] : ev_at(u, step - 1, s);
                    cudaEvent_t rec_ev = ev_at(v, step, s);
                    core::OnDevice od(dev[(size_t) v]);
                    cudaError_t e = cudaStreamWaitEvent(sout[(size_t) v], wait_ev, 0);
                    if (e != cudaSuccess) {
                        err = std::string("deepseek41: P2P ring wait: ") + cudaGetErrorString(e);
                        return false;
                    }
                    if (len > 0) kernels::add_inplace_vec4(acc[(size_t) v] + off, acc[(size_t) u] + off, len, sout[(size_t) v]);
                    e = cudaEventRecord(rec_ev, sout[(size_t) v]);
                    if (e != cudaSuccess) {
                        err = std::string("deepseek41: P2P ring record: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
            }
            // Super-slice s is fully reduced: peer v owns chunk (v + 1) % M. Stream to GPU 0 on sret[v] in parallel
            // while sout runs super-slice s + 1.
            for (int v = 0; v < M; ++v) {
                const int c_fin = (v + 1) % M;
                int64_t off = 0, len = 0;
                seg_bounds(s, c_fin, off, len);
                cudaStream_t gs = sret[(size_t) v] ? sret[(size_t) v] : sout[(size_t) v];
                core::OnDevice od(dev[(size_t) v]);
                cudaError_t e = cudaStreamWaitEvent(gs, ev_at(v, steps - 1, s), 0);
                if (e == cudaSuccess && len > 0) {
                    e = cudaMemcpyPeerAsync(acc_dst + off, device_, acc[(size_t) v] + off, dev[(size_t) v],
                                            (size_t) len * sizeof(float), gs);
                }
                if (e != cudaSuccess) {
                    err = std::string("deepseek41: P2P ring gather: ") + cudaGetErrorString(e);
                    return false;
                }
            }
        }
        done_evs.reserve((size_t) M);
        if (rx_done_evs) rx_done_evs->reserve((size_t) M);
        for (int v = 0; v < M; ++v) {
            const int succ = (v + 1) % M;
            cudaStream_t gs = sret[(size_t) v] ? sret[(size_t) v] : sout[(size_t) v];
            core::OnDevice od(dev[(size_t) v]);
            // Ensure both our own gather copies AND our ring successor's final read of acc[v] have completed
            // before signaling consumed_ev[v] (which releases d_acc for next layer's memset and unblocks G0 wsum).
            cudaError_t e = cudaStreamWaitEvent(gs, ev_at(succ, steps - 1, S - 1), 0);
            if (e == cudaSuccess) e = cudaEventRecord(consumed_ev[(size_t) v], gs);
            if (e != cudaSuccess) {
                err = std::string("deepseek41: P2P ring release: ") + cudaGetErrorString(e);
                return false;
            }
            (void) cudaStreamQuery(sout[(size_t) v]);
            if (gs != sout[(size_t) v]) (void) cudaStreamQuery(gs);
            done_evs.push_back((void*) consumed_ev[(size_t) v]);
            if (rx_done_evs) rx_done_evs->push_back((void*) ev_at(v, steps - 1, S - 1));
        }
        return true;
    }

    // M == 2 (or fallback): pipelined binary tree G1 <- G2 -> G0.
    const int n_slices = (T >= 4096) ? kTreeMaxSlices : (T >= 1024 ? 4 : 1);
    for (int s = 0; s < n_slices; ++s) {
        const int t0 = (int) (((int64_t) T * s) / n_slices);
        const int t1 = (int) (((int64_t) T * (s + 1)) / n_slices);
        if (t1 <= t0) continue;
        const int64_t off = (int64_t) t0 * n_embd;
        const int64_t len = (int64_t) (t1 - t0) * n_embd;
        cudaEvent_t ev = tree_ev_[(size_t) tree_peers[0]][(size_t) (buf_off + s)];
        {
            core::OnDevice od(dev[0]);
            cudaError_t e = (s == 0) ? cudaStreamWaitEvent(sout[0], ready_ev[1], 0) : cudaSuccess;
            if (e != cudaSuccess) {
                err = std::string("deepseek41: P2P tree edge wait: ") + cudaGetErrorString(e);
                return false;
            }
            kernels::add_inplace_vec4(acc[0] + off, acc[1] + off, len, sout[0]);
            e = cudaEventRecord(ev, sout[0]);
            if (e == cudaSuccess)
                e = cudaMemcpyPeerAsync(acc_dst + off, device_, acc[0] + off, dev[0], (size_t) len * sizeof(float), sout[0]);
            if (e != cudaSuccess) {
                err = std::string("deepseek41: P2P tree copy: ") + cudaGetErrorString(e);
                return false;
            }
        }
        if (s == n_slices - 1) {
            core::OnDevice ou(dev[1]);
            cudaError_t e = cudaStreamWaitEvent(sout[1], ev, 0);
            if (e == cudaSuccess) e = cudaEventRecord(consumed_ev[1], sout[1]);
            if (e != cudaSuccess) {
                err = std::string("deepseek41: P2P tree release src: ") + cudaGetErrorString(e);
                return false;
            }
        }
    }
    {
        core::OnDevice od(dev[0]);
        const cudaError_t e = cudaEventRecord(consumed_ev[0], sout[0]);
        if (e != cudaSuccess) {
            err = std::string("deepseek41: P2P tree root record: ") + cudaGetErrorString(e);
            return false;
        }
        (void) cudaStreamQuery(sout[0]);
    }
    {
        core::OnDevice ou(dev[1]);
        (void) cudaStreamQuery(sout[1]);
    }
    done_evs.push_back((void*) consumed_ev[0]);
    return true;
}

// Orders layer `tl`'s peer experts for card `card` identically for `prepare_peer` and `routed_ahead`: up to
// `stage_capacity()` RAM experts lead so `prepare_peer` hides their host-to-device transfer during pre-route attention,
// and the remaining RAM experts interleave evenly among zero-copy peer-resident experts so staging overlaps compute.
std::vector<int> PrefillFfnImpl::peer_order(int tl, int card) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if (on_peer_[(size_t) tl][(size_t) e] != (int8_t) card) continue;
        if (tier_->locate(tl, e).peer && tier_->home_card(tl, e) == card) home.push_back(e);
        else ram.push_back(e);
    }
    const prefill::PeerShare* sh = share_at(card);
    const size_t pre_stage = sh && sh->stage_capacity() > 0 ? (size_t) sh->stage_capacity() : 12u;
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), pre_stage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// Every active peer card's experts of layer `il` in a long chunk start their staging before its routing.
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;   // the tier's and this card's own layer index
    const int nc = share_count();
    if (nc <= 0) return;
    const prefill::PeerShare::Layer sl = share_layer(il);
    for (int c = 0; c < nc; ++c) {
        prefill::PeerShare* sh = share_at(c);
        if (!sh) continue;
        const std::vector<int> order = peer_order(tl, c);
        if (order.empty()) continue;
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(order.size());
        for (int e : order) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const bool is_on_this_peer = src.peer != nullptr && tier_->home_card(tl, e) == c;
            prefill::PeerShare::Expert x1;
            x1.blob = is_on_this_peer ? src.peer : src.pinned;
            x1.on_peer = is_on_this_peer;
            ex.push_back(x1);
        }
        sh->prepare(sl, ex);
    }
}

// Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
// long chunk (`use_lead` true) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
               int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer))
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles);
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) el.blob_bytes;
    const double cap_s =
        split_rates_.link1 > 0 ? (double) split_share_->stage_capacity() * blob / split_rates_.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead,
                              -1.0, act_bytes, out_cap, peer_lead);
}

void prefill_ffn_detail::CpuRows::add(const Geometry& g, const PromptHost& host, const uint8_t* blob,
                                     const std::vector<int32_t>& pairs, std::vector<int32_t>& tok_row) {
    int left = 0;
    for (int32_t p : pairs) {
        if (left == 0) {
            jobs.emplace_back().blob = blob;
            left = kernels::cpu::MAXT;
        }
        --left;
        auto& j = jobs.back();
        const int32_t token = p / g.n_used;
        int32_t& row = tok_row[(size_t) token];
        if (row < 0) {
            row = (int32_t) act_tokens.size();
            act_tokens.push_back(token);
        }
        j.nact[j.nt] = host.act + (size_t) row * kernels::cpu::kNativeActBytes;
        j.out[j.nt] = host.hrows + pair.size() * (size_t) g.n_embd;
        ++j.nt;
        pair.push_back(p);
    }
}

// Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
bool PrefillFfnImpl::plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err, void* input_ready_event,
                const void* xq_main) {
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
    int pinned = 0;
    for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
    if (pinned == 0 && !tier_->peer()) return true;
    const PromptHost& host = m_.prompt_host();
    const size_t n = (size_t) g_.n_embd;
    std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
    CpuRows& cpu = s.cpu;
    std::vector<int32_t> tok_row((size_t) T, -1);
    // Calibration and the next batch both write the rows used by the previous H2D copy.
    if (!wait_cpu_rows(err)) return false;
    prefillp::CpuPrefillRates rates;
    const bool adaptive = T >= 128 && pinned > 0 && host.share_rows == prefillp::kCpuShareRows &&
                          prefillp::adaptive_cpu_allowed(m_.cards(), tier_->peer() != nullptr, has_stq_,
                                                        m_.tiers().reproducible, m_.tiers().pool_workers) &&
                          !active_share(tl) && ensure_cpu_rates(il, rates);
    if (adaptive) {
        int first_nb = 0;
        int64_t first_rows = 0;
        while ((size_t) first_nb < used.size() && first_nb < kStageExperts) {
            const int64_t c = (int64_t) by[(size_t) used[(size_t) first_nb]].size();
            if (first_nb > 0 && first_rows + c > max_rows_) break;
            first_rows += c;
            ++first_nb;
        }
        const size_t early_win = prefillp::EarlyExperts::window(used.size(), first_nb);
        std::vector<int> ram;
        int64_t main_rows = 0;
        double main_bytes = 0;
        const double blob = (double) m_.pack().experts[(size_t) il].blob_bytes;
        const bool has_early = il == early_layer_;
        for (size_t idx = 0; idx < used.size(); ++idx) {
            const int e = used[idx];
            const auto src = tier_->locate(tl, e);
            // early_.match() only keeps slots whose expert falls in the first two launch groups.
            const bool is_early = has_early && idx < early_win && early_.staged(e, src.pinned);
            if (src.pinned && !is_early) ram.push_back(e);
            else {
                main_rows += (int64_t) by[(size_t) e].size();
                if (!src.dev && !src.pinned) main_bytes += blob;
            }
        }
        std::sort(ram.begin(), ram.end(), [&](int a, int b) {
            const size_t na = by[(size_t) a].size(), nb = by[(size_t) b].size();
            return na != nb ? na < nb : a < b;
        });
        std::vector<prefillp::CpuExpertRows> work;
        work.reserve(ram.size());
        std::vector<uint8_t> seen((size_t) T);
        for (int e : ram) {
            const auto& pairs = by[(size_t) e];
            int inputs = 0;
            for (int32_t p : pairs) {
                auto& hit = seen[(size_t) (p / K)];
                if (!hit) ++inputs;
                hit = 1;
            }
            work.push_back({(int64_t) pairs.size(), inputs});
        }
        const double row_bytes = (double) n * sizeof(float);
        const int take = prefillp::cpu_prefill_take(rates, work, main_rows, main_bytes, blob, row_bytes, row_bytes,
                                                    host.share_rows, ram.size() == used.size(), kCpuRows);
        for (int i = 0; i < take; ++i) {
            const int e = ram[(size_t) i];
            cpu.add(g_, host, tier_->locate(tl, e).pinned, by[(size_t) e], tok_row);
            stays[(size_t) e] = 1;
        }
    } else if (tier_->pool()) {
        // Take the smallest jobs first, keeping at least as many pinned experts on the bus as the CPU has rows.
        // When parallel peer GPUs are running on their own PCIe links, skip the slower CPU fallback once T >= 256
        // (or T >= 512 for single split partner) so GPUs never stall waiting on cpu_thread.join().
        const bool skip_cpu = (split_share_ != nullptr && T >= 512) || (share_count() >= 2 && T >= 256);
        for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
                const int rows = (int) cpu.pair.size();
                if (rows + c > pinned - (int) cpu.jobs.size() - 1 || rows + c > host.share_rows) break;
                cpu.add(g_, host, src.pinned, by[(size_t) e], tok_row);
                stays[(size_t) e] = 1;
            }
        }
    }
    // the second cards': each peer takes its own resident experts, plus RAM experts where that prices lower
    const int nc = share_count();
    std::vector<std::vector<int>> peers_by_card((size_t) std::max(nc, 1));
    bool any_peer = false;
    if (tier_ && tier_->peer_split().on() && nc > 1) {
        std::vector<int> ram;
        std::vector<int64_t> p_rows((size_t) nc, 0);
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (src.peer) {
                const int hc = tier_->home_card(tl, e);
                if (hc >= 0 && hc < nc && share_at(hc)) {
                    peers_by_card[(size_t) hc].push_back(e);
                    p_rows[(size_t) hc] += (int64_t) by[(size_t) e].size();
                    stays[(size_t) e] = 1;
                    any_peer = true;
                }
            } else if (src.pinned) {
                ram.push_back(e);
            }
        }
        // Distribute RAM experts weighted by each card's measured PCIe link speed so slow x8 peers (e.g. G6)
        // never bottleneck x16 peers or GPU 0 on medium short prompts (T >= 128).
        if (T >= 128 && !ram.empty()) {
            std::reverse(ram.begin(), ram.end());
            const bool have_cr = tier_->card_share_rates().size() >= (size_t) nc;
            const double link0 = have_cr ? std::max(tier_->card_share_rates()[0].link0, 1e9) : 1.0;
            std::vector<double> w_card((size_t) nc + 1, 0.0);
            w_card[0] = link0;   // main card
            double w_sum = link0;
            for (int c = 0; c < nc; ++c) {
                if (!share_at(c)) continue;
                const double lc = have_cr ? std::max(tier_->card_share_rates()[(size_t) c].link1, 1e9) : 1.0;
                w_card[(size_t) c + 1] = lc;
                w_sum += lc;
            }
            std::vector<int> load((size_t) nc + 1, 0);
            for (int e : ram) {
                int best = 0;
                double best_t = (double) (load[0] + 1) / w_card[0];
                for (int c = 0; c < nc; ++c) {
                    if (w_card[(size_t) c + 1] <= 0.0) continue;
                    const double t = (double) (load[(size_t) c + 1] + 1) / w_card[(size_t) c + 1];
                    if (t < best_t) {
                        best_t = t;
                        best = c + 1;
                    }
                }
                ++load[(size_t) best];
                if (best > 0) {
                    const int c = best - 1;
                    peers_by_card[(size_t) c].push_back(e);
                    p_rows[(size_t) c] += (int64_t) by[(size_t) e].size();
                    stays[(size_t) e] = 1;
                    any_peer = true;
                }
            }
        }
    } else if (active_share(tl)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int card = (tier_ && !tier_->shares().empty()) ? tier_->peer_card_index(tl) : 0;
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer) {
                peers_by_card[(size_t) card].push_back(e);
                peer_rows += c;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the second card takes from the top
        std::vector<int64_t> ram_rows;
        for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
        const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows, T, /*use_lead=*/false);
        peers_by_card[(size_t) card].insert(peers_by_card[(size_t) card].end(), ram.begin(), ram.begin() + take);
        for (int e : peers_by_card[(size_t) card]) stays[(size_t) e] = 1;
        any_peer = !peers_by_card[(size_t) card].empty();
    }
    if (cpu.pair.empty() && !any_peer) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();
    if (any_peer) {
        std::vector<int> active_cards, fast_active;
        const bool have_cr = tier_ && tier_->card_share_rates().size() >= (size_t) nc && nc > 0;
        const double link0_rt = have_cr ? std::max(tier_->card_share_rates()[0].link0, 1e9) : 0.0;
        int owner_c = -1;
        int64_t owner_rows = -1;
        for (int c = 0; c < nc; ++c) {
            if (peers_by_card[(size_t) c].empty()) continue;
            active_cards.push_back(c);
            int64_t rsum = 0;
            for (int e : peers_by_card[(size_t) c]) rsum += (int64_t) by[(size_t) e].size();
            if (rsum > owner_rows) {
                owner_rows = rsum;
                owner_c = c;
            }
            const prefill::PeerShare* sh = share_at(c);
            if (sh && sh->can_reduce(T) && (!have_cr || tier_->card_share_rates()[(size_t) c].link1 >= 0.70 * link0_rt))
                fast_active.push_back(c);
        }
        const bool use_tree = w != nullptr && can_tree_reduce(fast_active, T);
        std::vector<uint8_t> is_tree((size_t) nc, 0);
        if (use_tree)
            for (int c : fast_active) is_tree[(size_t) c] = 1;

        // Topological 2-hop broadcast order: roots (0, 2) pull directly from G0; children (1<-0, 3<-2, 4<-0, 5<-1)
        // relay in parallel so G0 TX drops from 6x to 2x.
        std::vector<std::pair<int, int>> launch_plan;   // (card, relay_card or -1)
        const size_t na = active_cards.size();
        auto add_node = [&](size_t idx, int relay_idx) {
            if (idx >= na) return;
            const int c = active_cards[idx];
            int rc = -1;
            if (xq_main != nullptr && relay_idx >= 0 && (size_t) relay_idx < na) {
                const int cand = active_cards[(size_t) relay_idx];
                if (share_at(cand) && share_at(cand)->p2p_active() &&
                    core::can_access_peer(share_at(c)->peer_device(), share_at(cand)->peer_device()))
                    rc = cand;
            }
            launch_plan.emplace_back(c, rc);
        };
        if (na > 0) add_node(0, -1);
        if (na > 2) add_node(2, -1);
        if (na > 1) add_node(1, 0);
        if (na > 3) add_node(3, 2);
        if (na > 4) add_node(4, 1);
        if (na > 5) add_node(5, 3);
        for (size_t i = 6; i < na; ++i) add_node(i, (int) ((i - 1) / 2));

        std::vector<int> tree_peers;
        for (const auto& [c, rc] : launch_plan) {
            const bool keep = use_tree && is_tree[(size_t) c];
            const bool allow_red = keep || (!use_tree && c == owner_c);
            const float* acc = nullptr;
            prefill::PeerShare* relay = rc >= 0 ? share_at(rc) : nullptr;
            if (!start_peer(il, c, T, x, w, by, peers_by_card[(size_t) c], at, at, map_h, acc, stream, err,
                            input_ready_event, allow_red, xq_main, keep, relay))
                return false;
            if (keep && acc) {
                tree_peers.push_back(c);
            } else {
                if (acc) s.peer_acc = acc;
                s.peer = true;
                s.layer = tl;
                s.peer_shares.push_back(share_at(c));
                s.peer_stream = stream;
            }
        }
        if (tree_peers.size() >= 2) {
            float* tree_acc_dst = rows_ + (size_t) at * (size_t) g_.n_embd;
            s.peer_acc = tree_acc_dst;
            at += (int64_t) T;
            if (!launch_peer_reduce_tree(il, tree_peers, T, tree_acc_dst, s.tree_done_evs, err)) return false;
        } else if (tree_peers.size() == 1) {
            const int c = tree_peers[0];
            prefill::PeerShare* sh = share_at(c);
            if (!sh->drain_submit(err)) return false;
            float* tree_acc_dst = rows_ + (size_t) at * (size_t) g_.n_embd;
            s.peer_acc = tree_acc_dst;
            at += (int64_t) T;
            const int dev = sh->peer_device();
            cudaStream_t sout = (cudaStream_t) sh->peer_out_stream();
            cudaEvent_t ready = (cudaEvent_t) sh->peer_acc_ready_event();
            cudaEvent_t consumed = (cudaEvent_t) sh->peer_acc_consumed_event();
            core::OnDevice od(dev);
            cudaStreamWaitEvent(sout, ready, 0);
            cudaMemcpyPeerAsync(tree_acc_dst, device_, sh->peer_acc_ptr(), dev, (size_t) T * (size_t) g_.n_embd * 4, sout);
            cudaEventRecord(consumed, sout);
            (void) cudaStreamQuery(sout);
            s.tree_done_evs.push_back((void*) consumed);
        }
    }
    s.cpu_at = at;
    for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
    if (cpu.pair.empty()) return true;
    if (adaptive) {
        s.cpu_thread = std::thread([this, tl, x, n, &s, &host] {
            core::OnDevice here(device_);
            s.cpu_err = !host.read_cpu_inputs(x, n, s.cpu.act_tokens, ids_st_);
            if (!s.cpu_err) s.cpu.run(host, tier_->fmt(tl), *tier_->pool(), /*parallel_quant=*/true);
        });
        return true;
    }
    if (!host.read_cpu_inputs(x, n, cpu.act_tokens, ids_st_)) {
        err = "deepseek41: reading a short read's activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s, &host] {
        s.cpu.run(host, tier_->fmt(tl), *tier_->pool());
    });
    return true;
}

// The rows of the CPU and the second card join the others'.
bool PrefillFfnImpl::finish_share(Share& s, void* stream, std::string& err) {
    s.join();
    if (s.cpu_err) {
        err = "deepseek41: reading CPU expert inputs failed";
        return false;
    }
    if (s.peer) {
        s.peer = false;
        auto shares = std::move(s.peer_shares);
        s.peer_shares.clear();
        for (prefill::PeerShare* sh : shares)
            if (sh && !sh->join(stream, err)) return false;
    }
    for (void* ev : s.tree_done_evs) {
        if (!ev) continue;
        const cudaError_t we = cudaStreamWaitEvent((cudaStream_t) stream, (cudaEvent_t) ev, 0);
        if (we != cudaSuccess) {
            err = std::string("deepseek41: P2P ring join: ") + cudaGetErrorString(we);
            return false;
        }
    }
    s.tree_done_evs.clear();
    if (s.cpu.pair.empty()) return true;
    const size_t rows = s.cpu.pair.size(), n = (size_t) g_.n_embd;
    if (cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, m_.prompt_host().hrows, rows * n * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "deepseek41: copying CPU expert outputs to the GPU failed";
        return false;
    }
    if (cudaEventRecord(cpu_hrows_done_ev_, (cudaStream_t) stream) != cudaSuccess) {
        cudaStreamSynchronize((cudaStream_t) stream);
        err = "deepseek41: recording CPU expert output completion failed";
        return false;
    }
    cpu_hrows_pending_ = true;
    return true;
}

// Which experts of each layer each peer card computes in a long chunk: peer-resident experts stay on their home card
// (zero PCIe copy), and pinned RAM experts are distributed across main GPU + all available peer GPUs to minimize layer
// makespan across PCIe H2D, P2P return, and MMQ compute.
void PrefillFfnImpl::plan_peer() {
    const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
    on_peer_.assign((size_t) nl, std::vector<int8_t>((size_t) NE, -1));
    if (!has_share()) return;
    const int nc = share_count();
    const bool multi = tier_ && (int) tier_->shares().size() > 1 && tier_->card_share_rates().size() == tier_->shares().size();
    for (int l = 0; l < run_layers_; ++l) {
        const int T = layer_tokens_[(size_t) l];
        const int64_t each = std::max<int64_t>(1, (int64_t) T * K / NE);
        const double blob = (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
        if (!multi) {
            const int card = (tier_ && !tier_->shares().empty()) ? tier_->peer_card_index(l) : 0;
            std::vector<int> ram;
            int64_t main_rows = 0, peer_rows = 0;
            double main_bytes = 0;
            for (int e = NE - 1; e >= 0; --e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.peer) {
                    on_peer_[(size_t) l][(size_t) e] = (int8_t) card;
                    peer_rows += each;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += each;
                    if (!src.dev) main_bytes += blob;
                }
            }
            const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                        T, /*use_lead=*/true);
            for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = (int8_t) card;
            continue;
        }
        // Multi-peer makespan allocation across main GPU (-1) and all peer GPUs (0..nc-1).
        const auto& cr = tier_->card_share_rates();
        const double link0 = std::max(cr[0].link0, 1e9);
        const double rows0 = std::max(cr[0].rows0, 1.0);
        const DevTensor* qb = m_.tensor(tier_lo_ + l, "attn_q_b.weight");
        const double pre_cyc = (qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                   : prefillp::kPreRouteCycles;
        const double lead_s = cr[0].sm_hz0 > 0 ? (double) T * pre_cyc / cr[0].sm_hz0 : 0.0;
        const double act_bytes = (double) basalt::prefill::mmq::q8_bytes(T, g_.n_embd);
        const double out_row = 4.0 * (double) g_.n_embd;
        const double red_bytes = (double) T * out_row;

        std::vector<int64_t> p_rows((size_t) nc, 0);
        std::vector<int> p_exp((size_t) nc, 0);
        std::vector<double> p_ram_bytes((size_t) nc, 0.0);
        std::vector<double> p_lead_s((size_t) nc, 0.0);
        for (int c = 0; c < nc; ++c) {
            const prefill::PeerShare* sh = share_at(c);
            const double lk = std::max(cr[(size_t) c].link1, 1e9);
            const double cap_s = sh ? (double) sh->stage_capacity(T) * blob / lk : 0.0;
            p_lead_s[(size_t) c] = (lead_s > 0.0 && cap_s > 0.0) ? std::min(lead_s, cap_s) : 0.0;
        }
        std::vector<int> ram;
        int64_t main_rows = 0;
        double main_bytes = 0.0;
        for (int e = NE - 1; e >= 0; --e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.peer) {
                const int hc = tier_->home_card(l, e);
                if (hc >= 0 && hc < nc && share_at(hc)) {
                    on_peer_[(size_t) l][(size_t) e] = (int8_t) hc;
                    p_rows[(size_t) hc] += each;
                    ++p_exp[(size_t) hc];
                    continue;
                }
            }
            if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += each;
                if (!src.dev) main_bytes += blob;
            }
        }
        // Partition peers into fast-link peers that can reduce into d_acc without shrinking launch_rows (e.g. the 32 GB
        // RTX 5090 peers G1 & G2 on T=16K, or all x16 peers on smaller T) vs raw-streaming peers (which keep full
        // 4096 launch rows and overlap raw row return with compute).
        std::vector<int> fast_cards;
        std::vector<uint8_t> in_tree((size_t) nc, 0);
        for (int c = 0; c < nc; ++c) {
            const prefill::PeerShare* sh = share_at(c);
            if (!sh) continue;
            if (cr[(size_t) c].link1 >= 0.70 * link0 && sh->can_reduce(T)) fast_cards.push_back(c);
        }
        const bool use_tree = can_tree_reduce(fast_cards, T);
        if (use_tree)
            for (int c : fast_cards) in_tree[(size_t) c] = 1;

        // Choose the single peer card that uses Reduce when tree-reduce is unavailable.
        int owner_c = -1;
        for (int c = 0; c < nc; ++c)
            if (share_at(c) && (owner_c < 0 || p_rows[(size_t) c] > p_rows[(size_t) owner_c])) owner_c = c;
        const bool owner_can_red = owner_c >= 0 && share_at(owner_c)->can_reduce(T);

        // Per-peer P2P ring reduce-scatter + gather tail time (pipelined across S super-slices).
        std::vector<double> tree_tail((size_t) nc, 0.0);
        if (use_tree) {
            const size_t nf = fast_cards.size();
            if (nf >= 3) {
                const int S = (T >= 4096) ? 4 : (T >= 1024 ? 2 : 1);
                const double ring_frac = (double) (nf - 1) / (double) nf;
                for (int c : fast_cards) {
                    const double lk = std::max(cr[(size_t) c].link1, 1e9);
                    tree_tail[(size_t) c] = std::max(red_bytes * ring_frac / lk, red_bytes / link0) +
                                            (red_bytes / (double) S) / link0;
                }
            } else if (nf == 2) {
                const int n_slices = (T >= 4096) ? kTreeMaxSlices : (T >= 1024 ? 4 : 1);
                const double slice_t = (red_bytes / (double) n_slices) / link0;
                const double lk12 = std::max(std::min(cr[(size_t) fast_cards[0]].link1, cr[(size_t) fast_cards[1]].link1), 1e9);
                tree_tail[(size_t) fast_cards[1]] = red_bytes / lk12 + 1.0 * slice_t;
                tree_tail[(size_t) fast_cards[0]] = red_bytes / lk12 + 1.0 * slice_t;
            }
        }

        // Compute (global makespan, candidate card's own finish time) for assigning one RAM expert to `cand`.
        // Model G0's effective pre-route lead conservatively (defer_next holds next-layer H2D behind d_acc return)
        // and price slow non-tree peers (e.g. x8 G6) honestly against fast x16 ring peers so neither G0 nor G6 hoards
        // excessive RAM experts.
        const double g0_eff_lead = use_tree ? 0.50 * lead_s : lead_s;
        auto eval_cand = [&](int cand) -> std::pair<double, double> {
            const int64_t mr = main_rows + (cand == -1 ? each : 0);
            const double mb = main_bytes + (cand == -1 ? blob : 0.0);
            double gpu0_rx = std::max(0.0, mb - g0_eff_lead * link0) + (use_tree ? red_bytes : 0.0);
            double gpu0_tx = 0.0;
            const double t_main_comp = (double) mr / rows0;
            double worst = t_main_comp;
            double t_self = 0.0;
            const int bcast_direct = use_tree ? std::min<int>(nc, 2) : nc;
            gpu0_tx = (double) bcast_direct * act_bytes;
            for (int c = 0; c < nc; ++c) {
                const int pe = p_exp[(size_t) c] + (cand == c ? 1 : 0);
                if (pe == 0) continue;
                const int64_t pr = p_rows[(size_t) c] + (cand == c ? each : 0);
                const double pb = p_ram_bytes[(size_t) c] + (cand == c ? blob : 0.0);
                const double lk = std::max(cr[(size_t) c].link1, 1e9);
                const double r1 = std::max(cr[(size_t) c].rows1, 1.0);
                const double t_stage = std::max(0.0, pb / lk - p_lead_s[(size_t) c]);
                const double t_comp = (double) pr / r1;
                const double t_act = act_bytes / lk;
                double t_p = 0.0;
                if (use_tree && in_tree[(size_t) c]) {
                    t_p = t_act + std::max(t_stage, t_comp) + tree_tail[(size_t) c];
                } else {
                    const bool use_red = (!use_tree && c == owner_c && owner_can_red && pr > T);
                    const double ret_b = use_red ? red_bytes : (double) pr * out_row;
                    gpu0_rx += ret_b;
                    const double t_ret = ret_b / lk;
                    // On x8 peers (link < 0.7*link0), H2D and P2P return contend on the half-width link and must finish
                    // well before the x16 ring completes.
                    t_p = use_red ? (t_act + std::max(t_stage, t_comp) + t_ret)
                                  : (t_act + std::max(t_stage + t_ret, t_comp));
                }
                if (cand == c) t_self = t_p;
                if (t_p > worst) worst = t_p;
            }
            const double t_rx = gpu0_rx / link0;
            const double t_tx = gpu0_tx / link0;
            const double t_main = std::max(t_rx, t_main_comp);
            if (cand == -1) t_self = t_main;
            if (t_rx > worst) worst = t_rx;
            if (t_tx > worst) worst = t_tx;
            return {worst, t_self};
        };

        for (int e : ram) {
            int best = -1;
            auto best_score = eval_cand(-1);
            for (int c = 0; c < nc; ++c) {
                if (!share_at(c)) continue;
                // When fast x16 peers are running Ring Reduce-Scatter, keep slow half-width x8 peers (e.g. G6)
                // focused strictly on their resident home experts so x8 H2D + raw P2P return never stall the layer.
                if (use_tree && !in_tree[(size_t) c] && cr[(size_t) c].link1 < 0.70 * link0) continue;
                const auto sc = eval_cand(c);
                const bool better = (sc.first + 1e-9 < best_score.first) ||
                                    (std::abs(sc.first - best_score.first) <= 1e-9 && sc.second + 1e-9 < best_score.second);
                if (better) {
                    best_score = sc;
                    best = c;
                }
            }
            on_peer_[(size_t) l][(size_t) e] = (int8_t) best;
            if (best == -1) {
                main_rows += each;
                main_bytes += blob;
            } else {
                p_rows[(size_t) best] += each;
                ++p_exp[(size_t) best];
                p_ram_bytes[(size_t) best] += blob;
            }
        }
    }
}

// Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
// the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
// out of it is done. The card's layers, in its order: l is the tier's index too.
bool PrefillFfnImpl::start_ahead() {
    const int nl = run_layers_;
    plan_peer();
    pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
    pf_list_.assign((size_t) nl, {});
    pf_base_.assign((size_t) nl + 1, 0);
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev || src.pinned || src.peer) continue;
            pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
            pf_list_[(size_t) l].push_back(e);
        }
        pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
    }
    pf_on_ = false;
    const PromptHost& host = m_.prompt_host();
    ring_ = host.ring;
    ring_pieces_ = host.ring_pieces;
    if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
    if (!ahead_buffers()) return false;
    cudaStreamSynchronize(copy_);
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = consumed_ = 0;
    ahead_blob_issued_ = 0;
    std::fill(std::begin(ahead_slot_owner_), std::end(ahead_slot_owner_), -1);
    if (pf_base_.back() > 0) {
        pf_on_ = true;
        pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
    }
    prepare_peer(tier_lo_);
    return true;
}

// Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
void PrefillFfnImpl::release_done(bool wait_oldest) {
    int64_t upto = -1;
    while (!pf_out_.empty()) {
        const auto [ev, end] = pf_out_.front();
        if (wait_oldest) {
            cudaEventSynchronize(ev);
            wait_oldest = false;
        } else if (cudaEventQuery(ev) != cudaSuccess) {
            break;
        }
        upto = end;
        pf_events_.push_back(ev);
        pf_out_.pop_front();
    }
    if (upto < 0) return;
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_released_ = upto;
    pf_cv_.notify_all();
}

// Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
// be waiting for one.
bool PrefillFfnImpl::wait_ready(int64_t seq, std::string& err) {
    for (;;) {
        release_done(false);
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
            if (pf_failed_) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            if (pf_ready_ > seq) return true;
        }
        release_done(true);
    }
}

bool PrefillFfnImpl::ahead_buffers() {
    if (ahead_ready_) return true;
    const size_t E = (size_t) cap_ * g_.n_used;
    if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
    if (!ahead_pool_ && !dev(ahead_pool_, slot_ * kAheadBlobs)) return false;
    for (Stage& b : dstage_) {
        if ((!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
            (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
            (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
            (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
            (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
            (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
            return false;
    }
    ahead_ready_ = true;
    return true;
}

int PrefillFfnImpl::group_copy_blobs(int64_t seq) const {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int l = (int) (seq / G), g = (int) (seq % G);
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    if (!direct_weights(el, g_)) {
        const int off = (int) (ahead_blob_issued_ % kAheadBlobs);
        const int pad = (off + kStageExperts > kAheadBlobs) ? (kAheadBlobs - off) : 0;
        return pad + kStageExperts;
    }
    int need = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        if (on_peer_[(size_t) l][(size_t) e] >= 0) continue;
        if (tier_->locate(l, e).dev) continue;
        ++need;
    }
    return need;
}

bool PrefillFfnImpl::can_issue_next(int max_layer) const {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    if (issued_ >= (int64_t) run_layers_ * G) return false;
    if (max_layer >= 0 && (int) (issued_ / G) > max_layer) return false;
    if (issued_ - consumed_ >= kAheadDesc) return false;
    const int need = group_copy_blobs(issued_);
    const int64_t in_use = issued_ > consumed_ ? (ahead_blob_issued_ - dstage_[consumed_ % kAheadDesc].blob_lo) : 0;
    return in_use + need <= kAheadBlobs;
}

// Starts the copies of the next group of experts (in layer order) into the shared ahead pool; VRAM and peer experts
// consume zero pool slots in zero-copy mode so the copy stream stays busy across attention without extra VRAM.
bool PrefillFfnImpl::issue_next(std::string& err) {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int64_t seq = issued_;
    const int l = (int) (seq / G), g = (int) (seq % G);   // the card's layer, in its order
    Stage& D = dstage_[seq % kAheadDesc];
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool zero_copy = direct_weights(el, g_);
    int64_t last = -1;   // the group's last ring piece
    if (pf_on_)
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
    if (last >= 0 && !wait_ready(last, err)) return false;
    const int need = group_copy_blobs(seq);
    if (seq >= kAheadDesc) {
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
    }
    int64_t wait_seq = -1;
    for (int k = 0; k < need; ++k) {
        const int64_t owner = ahead_slot_owner_[(ahead_blob_issued_ + k) % kAheadBlobs];
        if (owner > wait_seq) wait_seq = owner;
    }
    if (wait_seq >= 0 && seq - wait_seq < kAheadDesc)
        cudaStreamWaitEvent(copy_, dstage_[wait_seq % kAheadDesc].done, 0);
    D.blob_lo = ahead_blob_issued_;
    D.blob_hi = ahead_blob_issued_ + need;
    int64_t cursor = D.blob_lo;
    if (!zero_copy) {
        const int off = (int) (D.blob_lo % kAheadBlobs);
        const int base = (off + kStageExperts > kAheadBlobs) ? 0 : off;
        D.blobs = ahead_pool_ + (size_t) base * slot_;
        for (int k = 0; k < kStageExperts; ++k) ahead_slot_owner_[base + k] = seq;
    } else {
        D.blobs = nullptr;
    }
    int nq = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        nq = q + 1;
        if (on_peer_[(size_t) l][(size_t) e] >= 0) {
            D.h_w_gu[q] = nullptr;
            D.h_w_dn[q] = nullptr;
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(l, e);
        if (src.dev && zero_copy) {
            D.h_w_gu[q] = src.dev;
            D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            continue;
        }
        uint8_t* dst = nullptr;
        if (zero_copy) {
            const int s_idx = (int) (cursor++ % kAheadBlobs);
            dst = ahead_pool_ + (size_t) s_idx * slot_;
            ahead_slot_owner_[s_idx] = seq;
        } else {
            dst = D.blobs + staged_stride(el) * (size_t) q;
        }
        if (src.dev) {
            cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        } else if (src.pinned) {
            cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        } else {
            const int64_t pf_seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
            cudaMemcpyAsync(dst, ring_ + (size_t) (pf_seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        }
        D.h_w_gu[q] = dst;
        D.h_w_dn[q] = dst + L.down_off;
    }
    ahead_blob_issued_ = D.blob_hi;
    if (zero_copy && nq > 0) {
        cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(D.copied, copy_);
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_events_.empty()) {
            ev = pf_events_.back();
            pf_events_.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_out_.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

// The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
// layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
// computes its share beside them.
bool PrefillFfnImpl::routed_ahead(int il, int T, const float* x, const float* w, float* out, cudaStream_t st,
                                  std::string& err, cudaEvent_t input_ready, float* shared_out) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const int buf = il & 1;
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    // the main card's rows first, expert by expert (peer cards' experts take none here); each peer card's block after them
    const int tl_cur = il - tier_lo_;
    const std::vector<int8_t>& away = on_peer_[(size_t) tl_cur];
    auto here = [&](int e) { return away[(size_t) e] >= 0 ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
    int32_t tok_n = 0;
    std::vector<int64_t> start((size_t) NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        if (away[(size_t) e] < 0) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
        start[(size_t) e + 1] = (int64_t) tok_n;
    }
    const int nc = share_count();
    std::vector<std::vector<int>> peer_lists((size_t) nc);
    int owner_c = -1;
    int64_t owner_rows = -1;
    int active_peers = 0;
    for (int c = 0; c < nc; ++c) {
        peer_lists[(size_t) c] = peer_order(tl_cur, c);
        if (peer_lists[(size_t) c].empty()) continue;
        ++active_peers;
        int64_t rsum = 0;
        for (int e : peer_lists[(size_t) c]) rsum += (int64_t) by[(size_t) e].size();
        if (rsum > owner_rows) {
            owner_rows = rsum;
            owner_c = c;
        }
    }
    // Quantize activations once on the main card when needed (either main runs experts or P2P peers reuse xq_tok_).
    const bool use_shared_xq = xq_tok_ != nullptr && active_peers > 0;
    if (tok_n > 0 || use_shared_xq) {
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);
        if (use_shared_xq) cudaEventRecord(xq_ev_, st);
    }
    const void* const peer_xq = use_shared_xq ? xq_tok_ : nullptr;
    void* const peer_ev = use_shared_xq ? (void*) xq_ev_ : (void*) input_ready;

    int64_t at = (int64_t) tok_n;
    const float* peer_acc = nullptr;
    std::vector<void*> tree_done_evs;
    std::vector<int> launched_peers;
    std::vector<int> tree_peers;
    float* tree_acc_dst = nullptr;
    std::vector<int> fast_active, slow_active;
    const bool have_cr = tier_ && tier_->card_share_rates().size() >= (size_t) nc && nc > 0;
    const double link0_rt = have_cr ? std::max(tier_->card_share_rates()[0].link0, 1e9) : 0.0;
    for (int c = 0; c < nc; ++c) {
        if (peer_lists[(size_t) c].empty()) continue;
        const prefill::PeerShare* sh = share_at(c);
        if (sh && sh->can_reduce(T) && (!have_cr || tier_->card_share_rates()[(size_t) c].link1 >= 0.70 * link0_rt))
            fast_active.push_back(c);
        else
            slow_active.push_back(c);
    }

    // Build a collision-free balanced binary broadcast tree across all active peers:
    //   Hop 1 (3.5 ms): G0->G1
    //   Hop 2 (3.5 ms): G0->G3 || G1->G2
    //   Hop 3 (3.5 ms): G3->G4 || G2->G5 (and G4->G6 for slow x8 peer)
    // Zero GPU has two concurrent outgoing TX copies, so every x16 peer receives d_act in <= 10.5 ms!
    std::vector<int> all_active;
    all_active.reserve((size_t) nc);
    for (int c : fast_active) all_active.push_back(c);
    for (int c : slow_active) all_active.push_back(c);

    std::vector<std::pair<int, int>> bcast_plan;   // (card, relay_card or -1)
    const size_t na = all_active.size();
    auto add_bcast = [&](size_t idx, int relay_idx) {
        if (idx >= na) return;
        const int c = all_active[idx];
        int rc = -1;
        if (peer_xq != nullptr && relay_idx >= 0 && (size_t) relay_idx < na) {
            const int cand = all_active[(size_t) relay_idx];
            if (share_at(cand) && share_at(cand)->p2p_active() &&
                core::can_access_peer(share_at(c)->peer_device(), share_at(cand)->peer_device()))
                rc = cand;
        }
        bcast_plan.emplace_back(c, rc);
    };
    if (na > 0) add_bcast(0, -1);   // G1 <- G0
    if (na > 2) add_bcast(2, -1);   // G3 <- G0
    if (na > 1) add_bcast(1, 0);    // G2 <- G1
    if (na > 3) add_bcast(3, 2);    // G4 <- G3 (PHB)
    if (na > 4) add_bcast(4, 1);    // G5 <- G2 (no collision on G1!)
    if (na > 5) add_bcast(5, 3);    // G6 <- G4 (zero contention with G0/G1/G2/G3!)
    for (size_t i = 6; i < na; ++i) add_bcast(i, (int) ((i - 1) / 2));

    // Run the pipelined Ring Reduce-Scatter -> Gather to G0 over fast-link peers (>= 70% of main link speed, e.g.
    // x16 GPUs G1..G5) while slow-link peers (e.g. x8 GPU G6) stream their smaller raw rows overlapped with compute.
    const bool use_tree = w != nullptr && can_tree_reduce(fast_active, T);
    std::vector<uint8_t> is_fast((size_t) nc, 0);
    for (int c : fast_active) is_fast[(size_t) c] = 1;

    if (use_tree) {
        std::vector<uint8_t> in_tree_ok((size_t) nc, 0);
        for (const auto& [c, rc] : bcast_plan) {
            const bool keep = is_fast[(size_t) c] != 0;
            int64_t end = at;
            const float* acc = nullptr;
            prefill::PeerShare* relay = rc >= 0 ? share_at(rc) : nullptr;
            if (!start_peer(il, c, T, x, w, by, peer_lists[(size_t) c], at, end, map_h, acc, st, err, peer_ev,
                            /*allow_reduce=*/keep, peer_xq, /*keep_on_peer=*/keep, relay))
                return false;
            if (keep && acc) {
                in_tree_ok[(size_t) c] = 1;
            } else {
                at = end;
                launched_peers.push_back(c);
            }
        }
        // Preserve natural hardware order (G1, G2, G3, G4, G5) for PHB-local ring adjacency (G1->G2, G3->G4).
        tree_peers.reserve(fast_active.size());
        for (int c : fast_active)
            if (in_tree_ok[(size_t) c]) tree_peers.push_back(c);
        if (!tree_peers.empty()) {
            tree_acc_dst = rows_ + (size_t) at * (size_t) g_.n_embd;
            peer_acc = tree_acc_dst;
            at += (int64_t) T;
        }
    } else {
        for (const auto& [c, rc] : bcast_plan) {
            const bool allow_red = (c == owner_c);
            int64_t end = at;
            const float* acc = nullptr;
            prefill::PeerShare* relay = rc >= 0 ? share_at(rc) : nullptr;
            if (!start_peer(il, c, T, x, w, by, peer_lists[(size_t) c], at, end, map_h, acc, st, err, peer_ev,
                            allow_red, peer_xq, /*keep_on_peer=*/false, relay))
                return false;
            if (acc) peer_acc = acc;
            at = end;
            launched_peers.push_back(c);
        }
    }
    const bool defer_peer_stage =
        !tree_peers.empty() && (int64_t) T * (int64_t) g_.n_embd * 4 >= (128ll << 20);
    if (tl_cur + 1 < run_layers_ && !defer_peer_stage) prepare_peer(il + 1);

    // Precompute every group's sub-range bounds and upload tok_all_, map_ and bnd_all_ together before the loop so the
    // compute stream never stalls behind copy_'s H2D prefetches mid-layer or right before weighted_sum_tokens.
    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    std::vector<std::vector<Range>> granges((size_t) G);
    size_t bnd_total = 0;
    for (int g = 0; g < G; ++g) {
        const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                rows += here(q1);
                max_rows = std::max<int64_t>(max_rows, here(q1));
                if (here(q1) > 0) last = q1;
                ++q1;
            }
            q1 = last + 1;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_total;
            for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
            granges[(size_t) g].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (bnd_total > 0) cudaMemcpyAsync(bnd_all_, h_bnd_[buf], bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);

    const bool zero_copy = direct_weights(el, g_);
    const bool defer_next =
        (!launched_peers.empty() || !tree_peers.empty()) && peer_acc != nullptr &&
        (int64_t) T * (int64_t) g_.n_embd * 4 >= (128ll << 20);
    // On large-token layers where copy_ has slack, hold the next layer's H2D copies behind PeerShare::done_event() so
    // the reduced return transfer into main-card memory gets uncontested PCIe RX bandwidth.
    const int lim_layer = defer_next ? tl_cur : -1;

    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % kAheadDesc];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (const Range& rg : granges[(size_t) g]) {
            const int q0 = rg.q0, q1 = rg.q1;
            const int64_t rows = rg.rows, max_rows = rg.max_rows;
            const int32_t* const bnd_d = bnd_all_ + rg.bnd_off;
            const int32_t* tk = tok_all_ + start[(size_t) q0];
            const int32_t* pr = ident_ + start[(size_t) q0];
            uint8_t* blobs = zero_copy ? nullptr : (D.blobs + staged_stride(el) * (size_t) (q0 - e0));
            const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
            const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
            mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : blobs;
            p.w_ptrs = w_gu;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = q1 - q0;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (blobs + L.down_off);
            d.w_ptrs = w_dn;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = q1 - q0;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = pr;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (can_issue_next(lim_layer))
            if (!issue_next(err)) return false;
    }
    std::vector<void*> ring_rx_evs;
    if (tree_peers.size() >= 2) {
        if (!launch_peer_reduce_tree(il, tree_peers, T, tree_acc_dst, tree_done_evs, err, &ring_rx_evs)) return false;
    } else if (tree_peers.size() == 1) {
        const int c = tree_peers[0];
        prefill::PeerShare* sh = share_at(c);
        if (!sh->drain_submit(err)) return false;
        const int dev = sh->peer_device();
        cudaStream_t sout = (cudaStream_t) sh->peer_out_stream();
        cudaEvent_t ready = (cudaEvent_t) sh->peer_acc_ready_event();
        cudaEvent_t consumed = (cudaEvent_t) sh->peer_acc_consumed_event();
        core::OnDevice od(dev);
        cudaStreamWaitEvent(sout, ready, 0);
        cudaMemcpyPeerAsync(tree_acc_dst, device_, sh->peer_acc_ptr(), dev, (size_t) T * (size_t) g_.n_embd * 4, sout);
        cudaEventRecord(consumed, sout);
        (void) cudaStreamQuery(sout);
        tree_done_evs.push_back((void*) consumed);
    }
    if (defer_peer_stage && tl_cur + 1 < run_layers_) {
        // Hold next layer's peer H2D staging only until this peer's ring RX (add_vec4_kernel) finishes, so next-layer
        // H2D RX overlaps Gather-to-G0 TX in full duplex AND Layer L+1's 35 ms Attention!
        const auto& wait_evs = !ring_rx_evs.empty() ? ring_rx_evs : tree_done_evs;
        for (size_t pi = 0; pi < tree_peers.size(); ++pi) {
            if (pi < wait_evs.size() && wait_evs[pi])
                share_at(tree_peers[pi])->wait_stage(wait_evs[pi]);
        }
        prepare_peer(il + 1);
    }
    // Run the shared expert on GPU 0 while peers complete their Ring Reduce-Scatter + Gather-to-G0, completely hiding
    // shared_expert inside GPU 0's idle gap before weighted_sum_tokens!
    if (shared_out && !shared(il, T, x, shared_out, st, err)) return false;
    for (int c : launched_peers)
        if (!share_at(c)->join(st, err)) return false;
    for (void* ev : tree_done_evs) {
        if (!ev) continue;
        const cudaError_t we = cudaStreamWaitEvent(st, (cudaEvent_t) ev, 0);
        if (we != cudaSuccess) {
            err = std::string("deepseek41: P2P ring join: ") + cudaGetErrorString(we);
            return false;
        }
    }
    if (defer_next) {
        for (int c : launched_peers)
            if (void* ev = share_at(c)->done_event())
                cudaStreamWaitEvent(copy_, (cudaEvent_t) ev, 0);
        for (void* ev : tree_done_evs)
            if (ev) cudaStreamWaitEvent(copy_, (cudaEvent_t) ev, 0);
        const int next_lim =
            (tl_cur + 1 < run_layers_ &&
             (int64_t) layer_tokens_[(size_t) (tl_cur + 1)] * (int64_t) g_.n_embd * 4 >= (128ll << 20))
                ? (tl_cur + 1)
                : -1;
        while (can_issue_next(next_lim))
            if (!issue_next(err)) return false;
    }
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, peer_acc);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        // The next card reuses the pinned ring. Drain the copies even when the event could not be recorded.
        const cudaError_t recorded = stop_prefetch();
        const cudaError_t drained = cudaStreamSynchronize(copy_);
        if (recorded != cudaSuccess || drained != cudaSuccess) {
            err = std::string("deepseek41: releasing the prompt ring: ") +
                  cudaGetErrorString(recorded != cudaSuccess ? recorded : drained);
            return false;
        }
    }
    return true;
}

cudaError_t PrefillFfnImpl::stop_prefetch() {
    cudaError_t recorded = cudaSuccess;
    if (pf_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        pf_th_.join();
        recorded = cudaEventRecord(ring_free_, copy_);   // a chunk that ended early leaves copies out of the ring
    }
    pf_on_ = false;
    return recorded;
}

// Blobs of the pack's file, around the file cache; all have landed on return. The read-ahead's thread and the plain path
// never read at the same time: stop_prefetch() comes between them.
bool PrefillFfnImpl::read_blobs(const std::vector<core::FileReads::Blob>& blobs, std::string& err) {
    if (!blob_reads_.is_open() && !blob_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
    blob_reads_.start(blobs);
    return blob_reads_.wait(err);
}

bool PrefillFfnImpl::in_file(int tl, int e) const {
    if (!tier_) return true;
    const core::ExpertTier::Source src = tier_->locate(tl, e);
    return !src.dev && !src.pinned && !src.peer;
}

// The file's pages that hold expert `e` of the tier's layer `tl`: read whole, they land in the ring without a staging copy.
prefillp::FileSpan PrefillFfnImpl::file_place(int tl, int e) const {
    const auto& range = m_.pack().experts_range;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + tl)];
    return prefillp::file_span(range.offset, range.bytes, range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes,
                               platform::DirectFile::alignment());
}

// Starts the reads of the layer's next file experts, as many as the ring holds.
bool PrefillFfnImpl::start_files(int tl, std::string& err) {
    // a tier that planned no file experts made no ring: one that failed later reads through a launch's staging
    const PromptHost& host = m_.prompt_host();
    const size_t stride = prefillp::file_stride(slot_, platform::DirectFile::alignment());
    const size_t places = (size_t) (host.ring ? host.ring_pieces : kStageExperts) * slot_ / stride;
    file_at_ = host.ring ? host.ring : host.stage[0];
    if (!blob_reads_.is_open() && !blob_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
    if (!blob_reads_.wait(err)) return false;
    if (cudaEventSynchronize(ring_free_) != cudaSuccess) {
        err = "deepseek41: waiting for the prompt ring's copies failed";
        return false;
    }
    files_.first = files_.end;
    files_.end = std::min({files_.experts.size(), files_.first + places, files_.first + file_ready_.size()});
    std::vector<core::FileReads::Blob> blobs;
    blobs.reserve(files_.end - files_.first);
    for (size_t i = files_.first; i < files_.end; ++i) {
        const prefillp::FileSpan span = file_place(tl, files_.experts[i]);
        const size_t at = i - files_.first;
        blobs.push_back({span.offset, span.bytes, file_at_ + at * stride, &file_ready_[at]});
    }
    blob_reads_.start(blobs);
    return true;
}

// The bytes of file expert `e`, the next in the order of the reads, once they landed; null on a failure.
const uint8_t* PrefillFfnImpl::take_file(int tl, int e, std::string& err) {
    if (files_.next >= files_.experts.size() || files_.experts[files_.next] != e) {
        err = "deepseek41: a prompt expert's place changed while its layer ran";
        return nullptr;
    }
    if (files_.next == files_.end) {
        if (cudaEventRecord(ring_free_, copy_) != cudaSuccess) {
            err = "deepseek41: recording the prompt ring's copies failed";
            return nullptr;
        }
        if (!start_files(tl, err)) return nullptr;
    }
    const size_t at = files_.next - files_.first;
    if (!blob_reads_.wait_one(file_ready_[at], err)) return nullptr;
    ++files_.next;
    return file_at_ + at * prefillp::file_stride(slot_, platform::DirectFile::alignment()) + file_place(tl, e).skip;
}

void PrefillFfnImpl::prefetch_loop(int nl) {
    for (int l = 0; l < nl; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const std::vector<int>& list = pf_list_[(size_t) l];
        for (size_t i0 = 0; i0 < list.size();) {
            const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
            int64_t room = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                if (pf_stop_) return;
                room = pf_released_ + ring_pieces_ - s0;
            }
            const size_t i1 = std::min(list.size(), i0 + (size_t) room);
            auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
            std::vector<core::FileReads::Blob> blobs;
            blobs.reserve(i1 - i0);
            for (size_t i = i0; i < i1; ++i)
                blobs.push_back({m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes, el.blob_bytes, at(i)});
            std::string why;
            const bool ok = read_blobs(blobs, why);
            if (!ok) basalt::log::error("basalt deepseek41", "a prompt's experts from the file: %s", why.c_str());
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (!ok) pf_failed_ = true;
            pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
            pf_cv_.notify_all();
            i0 = i1;
        }
    }
}

}  // namespace basalt::models::deepseek41
