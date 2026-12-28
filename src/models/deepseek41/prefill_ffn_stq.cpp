// src/models/deepseek41/prefill_ffn_stq.cpp - PrefillFfnImpl routed_stq, the STQ/EXL3 routed path.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {
bool stq_prefill_tc_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_STQ_PREFILL_TC");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
int64_t stq_prefill_tc_row_cutoff(int dev) {
    static std::atomic<int> cc_major[16]{};
    if (dev < 0 || dev >= 16) return 448;
    int m = cc_major[dev].load(std::memory_order_relaxed);
    if (m == 0) {
        if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || m <= 0) m = 8;
        cc_major[dev].store(m, std::memory_order_relaxed);
    }
    return (m >= 12) ? 448 : 768;
}
}  // namespace

bool PrefillFfnImpl::acquire_bank(size_t bank, std::string& err) {
    auto& fence = file_free_[bank];
    const auto rc = fence ? cudaEventSynchronize(fence) : cudaEventCreateWithFlags(&fence, cudaEventDisableTiming);
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: STQ prompt staging: ") + cudaGetErrorString(rc);
    return false;
}

const uint8_t* PrefillFfnImpl::file_request(int il, int expert, size_t index, std::vector<core::FileReads::Blob>& reads) {
    const auto& range = m_.pack().experts_range;
    const auto& el = m_.pack().experts[(size_t) il];
    const auto span = prefillp::file_span(range.offset, range.bytes, range.offset + el.blob_offset(expert),
                                        el.blob_size(expert), platform::DirectFile::alignment());
    auto* dst = m_.prompt_host().ring + index * file_stride_;
    reads.push_back({span.offset, span.bytes, dst});
    return dst + span.skip;
}

bool PrefillFfnImpl::prime_files(int il, int rows, std::string& err) {
    if (!file_stride_ || rows < prefillp::kShortPrompt) return true;
    constexpr size_t batch = prefillp::kFileBatch;
    const int tl = il - tier_lo_;
    std::vector<core::FileReads::Blob> reads;
    primed_.assign(g_.n_expert, nullptr);
    for (int r = 0; r < g_.n_expert && reads.size() < batch * (prefillp::kFileBanks - 2); ++r) {
        const int e = tier_->ranked(tl, r);
        const auto src = tier_->locate(tl, e);
        if (src.dev || src.pinned || src.peer) continue;
        if (reads.size() % batch == 0 && !acquire_bank(reads.size() / batch, err)) return false;
        primed_[e] = file_request(il, e, reads.size(), reads);
    }
    if (reads.empty()) return true;
    if (!stq_reads_.is_open() && !stq_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err)) return false;
    stq_reads_.start(reads);
    return true;
}

// STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
// ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
bool PrefillFfnImpl::routed_stq(int il, int T, const float* x, bool x_pre_staged, const float* w, float* out,
                               cudaStream_t st, std::string& err, float* shared_out) {
    const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
    struct DrainReads {
        core::FileReads& io;
        ~DrainReads() { if (io.busy()) { std::string ignored; io.wait(ignored); } }
    } drain{stq_reads_};
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int tl = il - tier_lo_;
    // --gpu-mode peer / split: a long chunk hands peer card(s) their own experts (all peers in parallel when
    // PeerSplit is active, or the layer's single peer card otherwise); under ~64 tokens the per-layer x-copy and
    // return cost more than parallel products save.
    const bool multi_peer = (T >= 16 && tier_ && tier_->peer_split().on() && stq_peers_.size() > 1);
    StqPeerPrefill* sp = (!multi_peer && T >= 16) ? stq_peer_for(tl) : nullptr;
    if (sp && T > sp->max_tokens()) sp = nullptr;
    const size_t n_mpeers = multi_peer ? stq_peers_.size() : 0;
    std::vector<StqPeerPrefill*> msp(n_mpeers, nullptr);
    bool any_mpeer = false;
    for (size_t c = 0; c < n_mpeers; ++c) {
        if (stq_peers_[c] && stq_peers_[c]->is_open() && T <= stq_peers_[c]->max_tokens()) {
            msp[c] = stq_peers_[c].get();
            any_mpeer = true;
        }
    }
    const bool is_split_peer = (sp != nullptr && sp == split_stq_);
    const bool can_reduce = (sp != nullptr && sp->has_reduce());
    const int buf = il & 1;
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
    bool unique_tok = true;
    for (int p = 0; p < T * K; ++p) {
        if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        auto& v = by[(size_t) h_ids_[p]];
        if (!v.empty() && v.back() / K == p / K) unique_tok = false;
        v.push_back(p);
    }
    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout L{};
        core::ExpertTier::Source src{};
        const uint8_t* peer_blob = nullptr;
        const uint8_t* file_blob = nullptr;
        bool early = false;
        bool peer_on_main = false;
        bool from_ram = true;
        int peer_card = -1;
    };
    std::vector<ActiveExp> res_small, other, peer_list, ram_list;
    std::vector<std::vector<ActiveExp>> mpeer_lists(n_mpeers);
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) by[(size_t) e].size();
        ae.L = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff);
        ae.ebytes = el.blob_size(e);
        if (ae.L.bytes != ae.ebytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        if (tier_) {
            ae.src = tier_->locate(tl, e);
            if (ae.src.peer) ae.peer_card = tier_->home_card(tl, e);
        }
        if (any_mpeer) {
            if (ae.src.peer && ae.peer_card >= 0 && (size_t) ae.peer_card < n_mpeers && msp[(size_t) ae.peer_card]) {
                // Keep peer experts local on their owning GPU whenever FP16 activation broadcast is available (including
                // 64 <= T < 512 agentic turns!), avoiding pulling ~160 GB of peer blobs over PCIe to GPU 0.
                if (x_f16_ == nullptr && msp[(size_t) ae.peer_card]->fp16_x_only() && ae.ne <= kStqFusedRows) {
                    other.push_back(ae);
                } else {
                    mpeer_lists[(size_t) ae.peer_card].push_back(ae);
                }
                continue;
            }
            if (!ae.src.dev && !ae.src.peer && ae.src.pinned && (ae.ne > kStqFusedRows || x_f16_ != nullptr)) {
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            other.push_back(ae);
            continue;
        }
        if (sp) {
            if (ae.src.peer) {   // the second card's own experts
                peer_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {   // RAM-only experts: the second card may take a priced share
                ae.from_ram = true;
                ram_list.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows) {
                res_small.push_back(ae);
                continue;
            }
            if (is_split_peer && ae.src.dev && ae.ne > kStqFusedRows) {
                // Split mode: main VRAM experts can also be offloaded to the idle partner GPU; prefer the pinned RAM
                // copy (uses partner's own PCIe RX without contending with main) and fall back to P2P from main VRAM.
                const uint8_t* pb = tier_ ? tier_->pinned_blob(tl, e) : nullptr;
                ae.peer_blob = pb ? pb : ae.src.dev;
                ae.peer_on_main = (pb == nullptr);
                ae.from_ram = false;
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the main card's link reads them from the file
            other.push_back(ae);
            continue;
        }
        if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }
    int32_t tok_n = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = tok_n;
            for (int32_t p : by[(size_t) ae.e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
    };
    int64_t peer_pos = 0;
    const bool use_reduce = (sp != nullptr && can_reduce && unique_tok && peer_list.empty());
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy
        // only when the FP16 x_copy byte savings strictly outweigh the extra peer blob copies.
        bool peer_f16_ok = false;
        if (x_f16_ != nullptr) {
            uint64_t fused_peer_bytes = 0;
            for (const ActiveExp& ae : peer_list)
                if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
            const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
            if (fused_peer_bytes == 0) {
                peer_f16_ok = true;
            } else if (sp->fp16_x_only() || fused_peer_bytes * 2 < x_f16_bytes) {
                size_t w = 0;
                for (size_t i = 0; i < peer_list.size(); ++i) {
                    if (peer_list[i].ne <= kStqFusedRows) {
                        main_bytes += (double) peer_list[i].ebytes;
                        other.push_back(peer_list[i]);
                    } else {
                        peer_list[w++] = peer_list[i];
                    }
                }
                peer_list.resize(w);
                peer_f16_ok = true;
            }
        }
        if (const prefill::ShareRates* rates = stq_share_rates_for(tl)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                    if (ae.from_ram) main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
            if (use_reduce) {
                // With peer-side reduction, output P2P volume is fixed at [T], so offload RAM-only experts first and
                // largest-row experts first to maximize peer compute per transferred blob.
                std::sort(ram_elig.begin(), ram_elig.end(), [](const ActiveExp& a, const ActiveExp& b) {
                    if (a.from_ram != b.from_ram) return a.from_ram > b.from_ram;
                    return a.ne > b.ne;
                });
            } else {
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });
            }

            auto exp_work = [](int64_t ne) -> double {
                return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
            };
            double main_work = 0.0;
            for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

            std::vector<prefillp::StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes, false});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes, ae.from_ram});

            const prefillp::StqPeerSplit split = prefillp::plan_stq_peer_split(
                rates->link0, rates->link1, rates->rows0, rates->rows1, T, n, kStqFusedRows, peer_f16_ok,
                main_work, main_bytes, p_items, r_items, use_reduce);
            if (split.pull_from_peer > 0) {
                other.insert(other.end(), peer_list.begin(),
                             peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (ptrdiff_t) split.give_from_ram);
            other.insert(other.end(), ram_elig.begin() + (ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            other.insert(other.end(), ram_list.begin(), ram_list.end());
        }
    }
    // Plan PHB-aware 3-hop broadcast order FIRST using true per-card STQ throughput (HBM BW + TC compute),
    // then distribute pinned RAM experts to minimize (hop_arrival_delay + compute_time), and finally interleave
    // RAM experts inside each peer's execution list so RAM H2D overlaps 100% with local VRAM compute!
    std::vector<uint8_t> mpeer_fast(n_mpeers, 0);
    std::vector<size_t> planned_fast_order, planned_slow_order;
    if (any_mpeer) {
        const auto& cr = tier_->card_share_rates();
        const double link0 = !cr.empty() ? cr[0].link0 : 0.0;
        for (size_t c = 0; c < n_mpeers; ++c) {
            if (!msp[c]) continue;
            mpeer_fast[c] = (c >= cr.size() || link0 <= 0.0 || cr[c].link1 >= 0.70 * link0) ? 1 : 0;
        }
        // Cache true per-device STQ speed (measured HBM BW & compute capacity) and P2P performance rank once.
        auto dev_stq_speed = [](int dev) -> std::pair<double, double> {
            // Returns {eff_hbm_bytes_per_s, eff_tc_flops_per_s}.
            static std::array<std::pair<double, double>, 16> cache{};
            static std::array<bool, 16> ready{};
            if (dev >= 0 && dev < 16 && ready[(size_t) dev]) return cache[(size_t) dev];
            cudaDeviceProp prop{};
            double hbm = 900e9, flops = 150e12;
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                int mem_khz = 0;
                cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
                // GDDR7/GDDR6X peak BW * 0.85 realistic copy/dequant efficiency.
                const double peak_hbm = 2.0 * (double) mem_khz * 1e3 * ((double) prop.memoryBusWidth / 8.0);
                if (peak_hbm > 100e9) hbm = 0.85 * peak_hbm;
                // Empirically calibrated FP16xFP16->FP32 effective TC throughput per SM (sm_120 vs sm_89).
                const double per_sm_tf = (prop.major >= 12) ? 1.15e12 : 0.98e12;
                flops = std::max(50e12, (double) prop.multiProcessorCount * per_sm_tf);
            }
            if (dev >= 0 && dev < 16) {
                cache[(size_t) dev] = {hbm, flops};
                ready[(size_t) dev] = true;
            }
            return {hbm, flops};
        };
        auto p2p_rank = [](int src_dev, int dst_dev) -> int {
            if (src_dev == dst_dev) return 0;
            int rank = 100;
            if (cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, src_dev, dst_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                rank = 100;
            }
            return rank;
        };
        const bool tc_on = stq_prefill_tc_enabled();
        const double dq_bytes_fp16 = 2.0 * (double) (3ull * (uint64_t) n * (uint64_t) ff * 2ull);
        const double dq_bytes_comp = (double) (3ull * (uint64_t) n * (uint64_t) ff) * 0.35;
        const double flops_per_row = 2.0 * 3.0 * (double) n * (double) ff;
        auto exp_sec = [&](size_t c, int64_t ne) -> double {
            const int pdev = msp[c]->peer_device();
            const auto [hbm, flops] = dev_stq_speed(pdev);
            if (tc_on && ne <= stq_prefill_tc_row_cutoff(pdev)) {
                const double t_base = dq_bytes_comp / hbm + 35e-6;
                const double t_gemm = (flops_per_row * (double) ne) / (0.68 * flops);
                return std::max(t_base, t_gemm) + 0.15 * std::min(t_base, t_gemm);
            }
            const double t_dq = dq_bytes_fp16 / hbm;
            const double t_gemm = (flops_per_row * (double) ne) / flops;
            // dequant on dq_st_ overlaps GEMM on comp_st_, with ~30% SM/HBM contention overhead.
            return std::max(t_dq, t_gemm) + 0.30 * std::min(t_dq, t_gemm);
        };
        std::vector<double> local_sec(n_mpeers, 0.0);
        std::vector<size_t> fast_ids, slow_ids;
        for (size_t c = 0; c < n_mpeers; ++c) {
            if (!msp[c]) continue;
            for (const ActiveExp& ae : mpeer_lists[c]) local_sec[c] += exp_sec(c, ae.ne);
            if (mpeer_fast[c]) fast_ids.push_back(c);
            else if (!mpeer_lists[c].empty()) slow_ids.push_back(c);
        }
        // Build PHB-aware 3-hop broadcast order among fast x16 peers:
        //   Hop 1 (p[0]): slowest-computing fast peer (e.g. 4090 GPU 3)
        //   Hop 2 (p[2], fed from p[0]): p[0]'s lowest-rank (PHB) peer among remaining slowest cards (e.g. 4090 GPU 4)
        //   Hop 2 (p[1], fed from G0):   next slowest remaining card (e.g. 4090 GPU 5, which also feeds PHB leaf GPU 6!)
        //   Hop 3 (p[3], fed from G0):   G0's PHB partner if remaining (e.g. 5090 GPU 1)
        //   Hop 3 (p[4], fed from p[0]): remaining fast peer (e.g. 5090 GPU 2)
        if (fast_ids.size() >= 3) {
            std::vector<size_t> rem = fast_ids;
            std::stable_sort(rem.begin(), rem.end(), [&](size_t a, size_t b) { return local_sec[a] > local_sec[b]; });
            auto take_idx = [&](size_t pos) {
                size_t v = rem[pos];
                rem.erase(rem.begin() + (ptrdiff_t) pos);
                return v;
            };
            const size_t p0 = take_idx(0);
            // Prefer p0's PHB partner for p2 (receives from p0 at Hop 2) if it's among the slower tier (>= 85% of max rem).
            size_t p2_pos = 0;
            const double slow_thresh = 0.85 * local_sec[rem[0]];
            int best_r0 = p2p_rank(msp[p0]->peer_device(), msp[rem[0]]->peer_device());
            for (size_t i = 1; i < rem.size(); ++i) {
                if (local_sec[rem[i]] < slow_thresh) continue;
                const int r = p2p_rank(msp[p0]->peer_device(), msp[rem[i]]->peer_device());
                if (r < best_r0) { best_r0 = r; p2_pos = i; }
            }
            const size_t p2 = take_idx(p2_pos);
            // Prefer a peer that is PHB with slow_ids[0] for p1 (since p1 feeds p5 = slow_ids[0] at Hop 3!).
            size_t p1_pos = 0;
            if (!slow_ids.empty() && rem.size() > 1) {
                const double s_thr = 0.85 * local_sec[rem[0]];
                int best_rs = p2p_rank(msp[rem[0]]->peer_device(), msp[slow_ids[0]]->peer_device());
                for (size_t i = 1; i < rem.size(); ++i) {
                    if (local_sec[rem[i]] < s_thr) continue;
                    const int r = p2p_rank(msp[rem[i]]->peer_device(), msp[slow_ids[0]]->peer_device());
                    if (r < best_rs) { best_rs = r; p1_pos = i; }
                }
            }
            const size_t p1 = take_idx(p1_pos);
            planned_fast_order = {p0, p1, p2};
            // Among remaining Hop-3 peers, put main_device's PHB partner first (p[3], fed directly by GPU 0!).
            if (!rem.empty()) {
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                size_t p3_pos = 0;
                int best_rm = p2p_rank(main_dev, msp[rem[0]]->peer_device());
                for (size_t i = 1; i < rem.size(); ++i) {
                    const int r = p2p_rank(main_dev, msp[rem[i]]->peer_device());
                    if (r < best_rm) { best_rm = r; p3_pos = i; }
                }
                planned_fast_order.push_back(take_idx(p3_pos));
                for (size_t c : rem) planned_fast_order.push_back(c);
            }
        } else {
            planned_fast_order = fast_ids;
            std::stable_sort(planned_fast_order.begin(), planned_fast_order.end(),
                             [&](size_t a, size_t b) { return local_sec[a] > local_sec[b]; });
        }
        planned_slow_order = slow_ids;

        std::vector<size_t> ram_peers = planned_fast_order;
        if (!ram_list.empty()) {
            if (!ram_peers.empty()) {
                std::sort(ram_list.begin(), ram_list.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
                const double x_bytes = (double) T * (double) n * (x_f16_ != nullptr ? 2.0 : 4.0);
                const double bw_hop = (link0 > 0.0) ? link0 : 26e9;
                const double t_hop = x_bytes / bw_hop;
                std::vector<double> hop_sec(n_mpeers, 0.0);
                if (planned_fast_order.size() == 1 && !planned_slow_order.empty()) {
                    // Asymmetric 2-peer broadcast (Stage 1: GPU 6 x8 first, then GPU 2 x16): GPU 2 starts after
                    // GPU 6's x_f16 copy finishes on main's TX link.
                    const size_t cs = planned_slow_order[0];
                    const double link_s = (cs < cr.size() && cr[cs].link1 > 0.0) ? cr[cs].link1 : 13e9;
                    const size_t cf = planned_fast_order[0];
                    const double link_f = (cf < cr.size() && cr[cf].link1 > 0.0) ? cr[cf].link1 : 25e9;
                    hop_sec[cf] = x_bytes / link_s + x_bytes / link_f;
                } else {
                    for (size_t idx = 0; idx < planned_fast_order.size(); ++idx) {
                        const size_t c = planned_fast_order[idx];
                        const int hop = (idx == 0) ? 1 : ((idx <= 2) ? 2 : 3);
                        hop_sec[c] = (double) hop * t_hop;
                    }
                }
                std::vector<double> finish_sec(n_mpeers, 0.0);
                std::vector<double> h2d_sec(n_mpeers, 0.0);
                const double acc_bytes = (double) T * (double) n * sizeof(float);
                for (size_t c : ram_peers) {
                    double ret_sec = 0.0;
                    if (msp[c] && msp[c]->has_reduce()) {
                        const double link_c = (c < cr.size() && cr[c].link1 > 0.0) ? cr[c].link1 : 25e9;
                        ret_sec = acc_bytes / link_c;
                    }
                    finish_sec[c] = hop_sec[c] + local_sec[c] + ret_sec;
                }
                // Compute true main-GPU finish time (including shared_expert overlapped inside routed_stq) and H2D time
                // so RAM experts load-balance evenly across main + fast peers + reducing slow peers (e.g. Stage 1
                // GPU 1 + GPU 2 + GPU 6 = 3 independent PCIe H2D links instead of bottlenecking GPU 1!).
                auto main_exp_sec = [&](int64_t ne) -> double {
                    const auto [hbm, flops] = dev_stq_speed(device_);
                    if (tc_on && ne <= stq_prefill_tc_row_cutoff(device_)) {
                        const double t_base = dq_bytes_comp / hbm + 35e-6;
                        const double t_gemm = (flops_per_row * (double) ne) / (0.68 * flops);
                        return std::max(t_base, t_gemm) + 0.15 * std::min(t_base, t_gemm);
                    }
                    const double t_dq = dq_bytes_fp16 / hbm;
                    const double t_gemm = (flops_per_row * (double) ne) / flops;
                    return std::max(t_dq, t_gemm) + 0.30 * std::min(t_dq, t_gemm);
                };
                double main_finish_sec = 0.0;
                if (shared_out) {
                    const auto [mhbm, mflops] = dev_stq_speed(device_);
                    (void) mhbm;
                    main_finish_sec += (flops_per_row * (double) T) / (0.60 * mflops) + 0.35e-3;
                }
                for (const ActiveExp& ae : res_small) main_finish_sec += main_exp_sec(ae.ne);
                for (const ActiveExp& ae : other) main_finish_sec += main_exp_sec(ae.ne);
                double main_h2d_sec = 0.0;
                const double main_link = (link0 > 0.0) ? link0 : 25e9;
                for (const ActiveExp& ae : ram_list) {
                    int best_c = -1;
                    double best_t = std::max(main_finish_sec + main_exp_sec(ae.ne),
                                             main_h2d_sec + (double) ae.ebytes / main_link);
                    for (size_t c : ram_peers) {
                        const double t_comp = finish_sec[c] + exp_sec(c, ae.ne);
                        const double link_c = (c < cr.size() && cr[c].link1 > 0.0) ? cr[c].link1 : 25e9;
                        const double t_h2d = hop_sec[c] + h2d_sec[c] + (double) ae.ebytes / link_c;
                        const double cand_t = std::max(t_comp, t_h2d);
                        if (cand_t < best_t) {
                            best_t = cand_t;
                            best_c = (int) c;
                        }
                    }
                    if (best_c >= 0) {
                        const size_t bc = (size_t) best_c;
                        mpeer_lists[bc].push_back(ae);
                        finish_sec[bc] += exp_sec(bc, ae.ne);
                        const double link_c = (bc < cr.size() && cr[bc].link1 > 0.0) ? cr[bc].link1 : 25e9;
                        h2d_sec[bc] += (double) ae.ebytes / link_c;
                    } else {
                        other.push_back(ae);
                        main_finish_sec += main_exp_sec(ae.ne);
                        main_h2d_sec += (double) ae.ebytes / main_link;
                    }
                }
            } else {
                other.insert(other.end(), ram_list.begin(), ram_list.end());
            }
            ram_list.clear();
        }
        // Interleave RAM experts (!src.dev) evenly across main GPU's local VRAM experts in `other`
        // so `copy_` RAM H2D overlaps 100% with local VRAM compute on Stage 1 (GPU 1) & Stage 0 (GPU 0).
        if (other.size() >= 2) {
            std::vector<ActiveExp> loc, rem_e;
            for (const ActiveExp& ae : other) {
                if (ae.src.dev) loc.push_back(ae);
                else rem_e.push_back(ae);
            }
            if (!loc.empty() && !rem_e.empty()) {
                std::vector<ActiveExp> mixed;
                mixed.reserve(other.size());
                size_t li = 0, ri = 0;
                const size_t n_loc = loc.size(), n_rem = rem_e.size();
                while (li < n_loc || ri < n_rem) {
                    if (ri < n_rem && (li >= n_loc || li * n_rem > ri * n_loc)) {
                        mixed.push_back(rem_e[ri++]);
                    } else {
                        mixed.push_back(loc[li++]);
                    }
                }
                other.swap(mixed);
            }
        }
        // Interleave RAM experts (!src.peer) evenly across each peer's local experts so copy_st_ RAM H2D overlaps
        // 100% with local VRAM compute instead of stalling behind all local experts at the tail. For short/medium
        // chunks (T < 1536) keep all on-peer small experts (ne <= kStqFusedRows) together at the front so
        // StqPeerPrefill executes them in a single batched exl3_expert_grouped_v8 launch!
        for (size_t idx = 0; idx < ram_peers.size(); ++idx) {
            const size_t c = ram_peers[idx];
            auto& lst = mpeer_lists[c];
            std::vector<ActiveExp> loc_small, loc, rem_e;
            for (const ActiveExp& ae : lst) {
                if (ae.src.peer) {
                    if (T < 1536 && ae.ne <= kStqFusedRows) loc_small.push_back(ae);
                    else loc.push_back(ae);
                } else {
                    rem_e.push_back(ae);
                }
            }
            if (!loc_small.empty() || (!loc.empty() && !rem_e.empty())) {
                std::vector<ActiveExp> mixed;
                mixed.reserve(lst.size());
                for (const ActiveExp& ae : loc_small) mixed.push_back(ae);
                // Broadcast parents (idx 0, 1) forward x_f16 during the first few local experts; start RAM H2D
                // after a tiny head lead so copy_st_ never contends with x_f16 P2P forwarding.
                const bool is_bcast_parent = (idx <= 1 && idx < planned_fast_order.size());
                const size_t lead = (is_bcast_parent && loc.size() > 4 && loc_small.empty()) ? 3 : (loc.empty() ? 0 : 1);
                size_t li = 0, ri = 0;
                while (li < lead && li < loc.size()) mixed.push_back(loc[li++]);
                const size_t rem_loc = loc.size() - li;
                const size_t n_ram = rem_e.size();
                size_t emitted_loc = 0;
                while (li < loc.size() || ri < n_ram) {
                    if (ri < n_ram && (li >= loc.size() || emitted_loc * n_ram >= ri * rem_loc)) {
                        mixed.push_back(rem_e[ri++]);
                    } else {
                        mixed.push_back(loc[li++]);
                        ++emitted_loc;
                    }
                }
                lst.swap(mixed);
            }
        }
        for (size_t c : planned_slow_order) {
            auto& lst = mpeer_lists[c];
            if (T >= 1536 || lst.size() < 2) continue;
            std::vector<ActiveExp> loc_small, rest;
            loc_small.reserve(lst.size());
            rest.reserve(lst.size());
            for (const ActiveExp& ae : lst) {
                if (ae.src.peer && ae.ne <= kStqFusedRows) loc_small.push_back(ae);
                else rest.push_back(ae);
            }
            if (!loc_small.empty() && !rest.empty()) {
                loc_small.insert(loc_small.end(), rest.begin(), rest.end());
                lst.swap(loc_small);
            }
        }
        // Keep slow x8 peers computing locally at Hop 3 (fed from a Hop-2 peer, zero GPU 0 TX contention) unless
        // their active blobs are strictly smaller than x_f16 RX + row return TX.
        if (x_f16_ != nullptr && T >= 1024) {
            const uint64_t x_f16_b = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
            for (size_t c = 0; c < n_mpeers; ++c) {
                if (!msp[c] || mpeer_fast[c] || mpeer_lists[c].empty()) continue;
                uint64_t blob_b = 0, rows_b = 0;
                for (const ActiveExp& ae : mpeer_lists[c]) {
                    blob_b += ae.ebytes;
                    rows_b += (uint64_t) ae.ne * (uint64_t) n * sizeof(float);
                }
                const uint64_t remote_b = x_f16_b + std::min<uint64_t>(rows_b, (uint64_t) T * (uint64_t) n * sizeof(float) * 2);
                if (blob_b <= remote_b) {
                    other.insert(other.end(), mpeer_lists[c].begin(), mpeer_lists[c].end());
                    mpeer_lists[c].clear();
                }
            }
        }
        // For medium chunks (256 <= T < 512) when no peer is already fp16_x_only, pull tiny fused experts out of peers
        // only when unlocking FP16 x saves more P2P bytes than copying those few tiny blobs; when any peer is
        // fp16_x_only, FP16 broadcast is already active so keeping experts local on peers avoids PCIe blob traffic.
        bool any_mpeer_f16_only = false;
        for (size_t c = 0; c < n_mpeers; ++c)
            if (msp[c] && msp[c]->fp16_x_only()) any_mpeer_f16_only = true;
        if (x_f16_ != nullptr && !any_mpeer_f16_only && T >= 256 && T < 512) {
            uint64_t fused_bytes = 0;
            size_t n_active = 0;
            for (size_t c = 0; c < n_mpeers; ++c) {
                if (mpeer_lists[c].empty()) continue;
                ++n_active;
                for (const ActiveExp& ae : mpeer_lists[c])
                    if (ae.ne <= kStqFusedRows) fused_bytes += ae.ebytes;
            }
            const uint64_t x_f16_saved = (uint64_t) T * (uint64_t) n * sizeof(uint16_t) * (uint64_t) std::max<size_t>(1, n_active);
            if (fused_bytes > 0 && fused_bytes * 2 < x_f16_saved) {
                for (size_t c = 0; c < n_mpeers; ++c) {
                    size_t widx = 0;
                    for (size_t i = 0; i < mpeer_lists[c].size(); ++i) {
                        if (mpeer_lists[c][i].ne <= kStqFusedRows) {
                            other.push_back(mpeer_lists[c][i]);
                        } else {
                            mpeer_lists[c][widx++] = mpeer_lists[c][i];
                        }
                    }
                    mpeer_lists[c].resize(widx);
                }
            }
        }
    }
    assign_rows(res_small);
    assign_rows(other);
    std::vector<int64_t> mpeer_pos(n_mpeers, 0);
    std::vector<std::vector<int32_t>> mpeer_tok(n_mpeers), mpeer_pair(n_mpeers);
    std::vector<uint8_t> mpeer_in_ring(n_mpeers, 0);
    std::vector<size_t> active_mpeers, ring_mpeers;
    bool mpeer_ring_reduce = false;
    if (any_mpeer) {
        int64_t ring_rows = 0;
        // Preserve the PHB-aware Hop-1/2/3 broadcast order computed above!
        for (size_t c : planned_fast_order) {
            if (mpeer_lists[c].empty()) continue;
            active_mpeers.push_back(c);
            if (msp[c]->has_reduce()) {
                ring_mpeers.push_back(c);
                for (const ActiveExp& ae : mpeer_lists[c]) ring_rows += ae.ne;
            }
        }
        for (size_t c : planned_slow_order) {
            if (mpeer_lists[c].empty()) continue;
            active_mpeers.push_back(c);
            if (msp[c]->has_reduce()) {
                ring_mpeers.push_back(c);
                for (const ActiveExp& ae : mpeer_lists[c]) ring_rows += ae.ne;
            }
        }
        int64_t non_ring_rows = 0;
        for (size_t c : active_mpeers) {
            if (std::find(ring_mpeers.begin(), ring_mpeers.end(), c) != ring_mpeers.end()) continue;
            for (const ActiveExp& ae : mpeer_lists[c]) non_ring_rows += ae.ne;
        }
        const int64_t rows_cap = (int64_t) cap_ * (int64_t) K;
        // Enable peer-side weighted pre-reduction for both multi-peer rings (Stage 0: {3,4,5}) AND single fast
        // peers (Stage 1: GPU 2, cutting GPU 2 -> GPU 1 PCIe return traffic ~4x and fusing accum into TC GEMM!)
        // whenever combined ring peer rows exceed T and the reduced [T, n] output fits beside non-ring rows.
        mpeer_ring_reduce =
            unique_tok && ring_mpeers.size() >= 1 && ring_rows > T && (tok_n + non_ring_rows + T <= rows_cap);
        if (mpeer_ring_reduce) {
            for (size_t c : ring_mpeers) {
                mpeer_in_ring[c] = 1;
                int64_t rows_c = 0;
                for (const ActiveExp& ae : mpeer_lists[c]) rows_c += ae.ne;
                mpeer_tok[c].reserve((size_t) rows_c);
                mpeer_pair[c].reserve((size_t) rows_c);
                for (ActiveExp& ae : mpeer_lists[c]) {
                    ae.pos = (int64_t) mpeer_tok[c].size();
                    for (int32_t p : by[(size_t) ae.e]) {
                        map_h[(size_t) p] = -1;
                        mpeer_tok[c].push_back(p / K);
                        mpeer_pair[c].push_back(p);
                    }
                }
            }
        }
        for (size_t c : active_mpeers) {
            if (mpeer_in_ring[c]) continue;
            mpeer_pos[c] = tok_n;
            assign_rows(mpeer_lists[c]);
        }
    }
    int64_t peer_rows = 0;
    for (const ActiveExp& ae : peer_list) peer_rows += ae.ne;
    const bool reduce_out = (use_reduce && !peer_list.empty() && peer_rows > T);
    std::vector<int32_t> peer_tok, peer_pair;
    if (sp) {
        peer_pos = tok_n;
        if (reduce_out) {
            peer_tok.reserve((size_t) peer_rows);
            peer_pair.reserve((size_t) peer_rows);
            for (ActiveExp& ae : peer_list) {
                ae.pos = (int64_t) peer_tok.size();
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = -1;
                    peer_tok.push_back(p / K);
                    peer_pair.push_back(p);
                }
            }
        } else {
            assign_rows(peer_list);
        }
    }
    // Row positions were assigned above. Interleave resident products with file reads
    // without changing the map or the reduction order. Only routed experts are used.
    constexpr size_t batch = prefillp::kFileBatch, banks = prefillp::kFileBanks;
    std::vector<ActiveExp*> disk;
    size_t early = 0, reserved = 0;
    if (file_stride_) {
        auto split = std::stable_partition(other.begin(), other.end(), [](const ActiveExp& a) { return a.src.dev || a.src.pinned; });
        if (stq_reads_.busy()) {
            // Retry on demand if a speculative read failed: it may not be needed.
            std::string ignored;
            if (stq_reads_.wait(ignored)) {
                for (auto it = split; it != other.end(); ++it) {
                    it->file_blob = primed_[it->e];
                    it->early = it->file_blob != nullptr;
                    early += it->early;
                }
                if (early) {
                    reserved = banks - 2;
                    std::stable_partition(split, other.end(), [](const ActiveExp& a) { return a.early; });
                }
            }
        }
        const size_t local = split - other.begin(), files = other.size() - local;
        if (local && files > batch) {
            std::vector<ActiveExp> ordered;
            ordered.reserve(other.size());
            size_t r = 0;
            for (size_t f = 0; f < files; ++f) {
                const size_t to = local * std::min(f + batch, files) / files;
                while (r < to) ordered.push_back(other[r++]);
                ordered.push_back(other[local + f]);
            }
            other.swap(ordered);
        }
        for (auto& a : other) if (!a.src.dev && !a.src.pinned && !a.early) disk.push_back(&a);
        if (!disk.empty() && !stq_reads_.is_open() && !stq_reads_.open(m_.pack().experts_range.path, m_.experts_fd(), err))
            return false;
    }
    size_t issued = 0, ready = 0, consumed = 0;
    std::vector<core::FileReads::Blob> reads;
    auto issue = [&]() {
        const size_t count = std::min(batch, disk.size() - issued);
        if (!count) return true;
        const size_t bank = (reserved + issued / batch) % banks;
        if (!acquire_bank(bank, err)) return false;
        reads.clear();
        for (size_t j = 0; j < count; ++j) {
            auto& a = *disk[issued++];
            a.file_blob = file_request(il, a.e, bank * batch + j, reads);
        }
        stq_reads_.start(reads);
        return true;
    };
    if (!issue()) return false;
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    if (T * K > 0) cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "deepseek41: cublasSetStream failed in STQ prefill";
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const float limit = g_.clamp_exp[(size_t) il];
    auto* const x_f16 = (uint16_t*) xq1_;
    auto* const h_f16 = (uint16_t*) xq2_;
    bool any_mpeer_work = false;
    for (size_t c = 0; c < n_mpeers; ++c)
        if (!mpeer_lists[c].empty()) any_mpeer_work = true;
    if (x_f16_ && !x_pre_staged && (!other.empty() || !peer_list.empty() || any_mpeer_work))
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

    // The second card(s) start on their experts before the main card's phases queue, so their copies and products run
    // beside them; when x_f16_ was pre-staged before shared(), pass x_f16_ev_ so peers start during shared().
    struct MultiPeerGuard {
        std::vector<StqPeerPrefill*> armed;
        std::vector<uint8_t> in_ring;
        void* stream = nullptr;
        ~MultiPeerGuard() {
            std::string ignored;
            for (size_t i = 0; i < armed.size(); ++i)
                if (armed[i]) (void) armed[i]->join(in_ring[i] ? nullptr : stream, ignored);
            armed.clear();
        }
    } mpj;
    mpj.stream = st;
    const int64_t rows_cap_final = (int64_t) cap_ * (int64_t) K;
    const bool has_slow_ring_peer =
        std::any_of(ring_mpeers.begin(), ring_mpeers.end(), [&](size_t c) { return !mpeer_fast[c]; });
    // Asymmetric 2-peer direct reduce-to-main (Stage 1: GPU 2 x16 + GPU 6 x8): bypasses the 2-peer ring where slow x8
    // GPU 6 had to wait for GPU 2, RX half, TX half to GPU 2, and TX half to GPU 1. Instead each peer streams its
    // reduced [T, n] accumulator straight to disjoint slots in `rows_` the microsecond its compute ends, and GPU 1
    // sums them in one 0.09 ms add_inplace_vec4 kernel (bit-exact FP32 sum).
    const bool direct_2peer_reduce =
        mpeer_ring_reduce && ring_mpeers.size() == 2 && has_slow_ring_peer &&
        (tok_n + 2 * (int64_t) T <= rows_cap_final);
    float* const mpeer_acc_dev = mpeer_ring_reduce ? (rows_ + (size_t) tok_n * (size_t) n) : nullptr;
    float* const mpeer_acc2_dev = direct_2peer_reduce ? (mpeer_acc_dev + (size_t) T * (size_t) n) : nullptr;
    if (any_mpeer_work) {
        // NEVER force FP16 activations when peers have small fused experts (ne <= kStqFusedRows), as that disables
        // queue_fused and forces 70.8 MiB FP16 dequantization per tiny expert!
        bool any_peer_f16_only = false;
        bool any_peer_fused = false;
        for (size_t c : active_mpeers) {
            if (msp[c]->fp16_x_only()) any_peer_f16_only = true;
            for (const ActiveExp& ae : mpeer_lists[c])
                if (ae.ne <= kStqFusedRows) any_peer_fused = true;
        }
        // Use batched FP32 v8 fused kernel on peers for short/medium agentic turns (T < 1536, where most experts have
        // <= 24 rows) instead of forcing FP16 activations and 60x per-expert TC launches!
        const bool use_f16_bcast = (x_f16_ != nullptr) && (any_peer_f16_only || !any_peer_fused || T >= 1536);
        // Order x_f16 + d_w_ broadcasts for >= 2 peers too! For an asymmetric 2-peer stage (Stage 1: GPU 2 x16 +
        // GPU 6 x8), feed slow x8 GPU 6 FIRST (atomically with its d_w_) so its 14.4 ms critical chain starts at
        // t=0.5 ms instead of having d_w_ blocked behind GPU 2, then feed fast x16 GPU 2 immediately after!
        const bool use_2hop = active_mpeers.size() >= 2 && (use_f16_bcast || !any_peer_f16_only);
        if (use_2hop) {
            auto stage_one = [&](size_t c, StqPeerPrefill* src_p, void* order_ev) -> bool {
                const bool need_w = mpeer_in_ring[c] != 0;
                return msp[c]->stage_x_from(x, x_f16_, use_f16_bcast, T, st,
                                            x_pre_staged ? (void*) x_f16_ev_ : nullptr, src_p, err,
                                            need_w ? w : nullptr, need_w ? T * K : 0, order_ev);
            };
            if (active_mpeers.size() == 2) {
                const bool slow_first = mpeer_fast[active_mpeers[0]] && !mpeer_fast[active_mpeers[1]];
                const size_t c0 = slow_first ? active_mpeers[1] : active_mpeers[0];
                const size_t c1 = slow_first ? active_mpeers[0] : active_mpeers[1];
                if (!stage_one(c0, nullptr, nullptr)) return false;
                if (!stage_one(c1, nullptr, msp[c0]->x_on_peer_ev())) return false;
            } else {
                // Contention-free 3-hop binary broadcast tree (0 shared TX/RX links on any hop!):
                //   Hop 1: G0   -> p[0] (slowest fast peer)
                //   Hop 2: G0   -> p[1] || p[0] -> p[2]
                //   Hop 3: G0   -> p[3] || p[0] -> p[4] || p[1] -> p[5] (slow x8 leaf, zero G0/fast-peer contention!)
                for (size_t idx = 0; idx < active_mpeers.size(); ++idx) {
                    StqPeerPrefill* src_p = nullptr;
                    void* order_ev = nullptr;
                    if (idx == 0) {
                        src_p = nullptr;
                        order_ev = nullptr;
                    } else if (idx == 1) {
                        src_p = nullptr;
                        order_ev = msp[active_mpeers[0]]->x_on_peer_ev();
                    } else if (idx == 2) {
                        src_p = msp[active_mpeers[0]];
                        order_ev = msp[active_mpeers[0]]->x_on_peer_ev();
                    } else if (idx == 3) {
                        src_p = nullptr;
                        order_ev = msp[active_mpeers[1]]->x_on_peer_ev();
                    } else if (idx == 4) {
                        src_p = msp[active_mpeers[0]];
                        order_ev = msp[active_mpeers[2]]->x_on_peer_ev();
                    } else if (idx == 5) {
                        src_p = msp[active_mpeers[1]];
                        order_ev = msp[active_mpeers[1]]->x_on_peer_ev();
                    } else {
                        src_p = msp[active_mpeers[(idx - 1) / 2]];
                        order_ev = msp[active_mpeers[idx - 2]]->x_on_peer_ev();
                    }
                    if (!stage_one(active_mpeers[idx], src_p, order_ev)) return false;
                }
            }
        }
        for (size_t idx = 0; idx < active_mpeers.size(); ++idx) {
            const size_t c = active_mpeers[idx];
            const bool red_c = mpeer_in_ring[c] != 0;
            std::vector<StqPeerPrefill::Expert> peer_ex;
            peer_ex.reserve(mpeer_lists[c].size());
            for (const ActiveExp& ae : mpeer_lists[c]) {
                StqPeerPrefill::Expert pe;
                if (ae.src.peer) {
                    pe.blob = ae.src.peer;
                    pe.on_peer = true;
                } else {
                    pe.blob = ae.src.pinned;
                    pe.on_peer = false;
                }
                pe.L = ae.L;
                pe.ebytes = ae.ebytes;
                pe.tok = red_c ? (mpeer_tok[c].data() + ae.pos) : (tok_h + ae.pos);
                pe.pair = red_c ? (mpeer_pair[c].data() + ae.pos) : nullptr;
                pe.n = (int) ae.ne;
                pe.out_off = red_c ? 0 : (ae.pos - mpeer_pos[c]);
                peer_ex.push_back(pe);
            }
            const bool keep_acc_c = red_c && !direct_2peer_reduce && (ring_mpeers.size() >= 2);
            float* dst_c = nullptr;
            if (red_c) {
                dst_c = (direct_2peer_reduce && c == ring_mpeers[1]) ? mpeer_acc2_dev : mpeer_acc_dev;
            } else {
                dst_c = rows_ + (size_t) mpeer_pos[c] * (size_t) n;
            }
            if (!msp[c]->run(x, T, limit, peer_ex, dst_c, st, err, x_f16_,
                             red_c ? w : nullptr, red_c ? T * K : 0,
                             x_pre_staged ? (void*) x_f16_ev_ : nullptr, use_2hop, use_f16_bcast, keep_acc_c))
                return false;
            mpj.armed.push_back(msp[c]);
            mpj.in_ring.push_back(keep_acc_c ? 1 : 0);
        }
    }
    StqPeerGuard pj;
    float* const peer_acc_dev = reduce_out ? (rows_ + (size_t) peer_pos * (size_t) n) : nullptr;
    if (sp && !peer_list.empty()) {
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_list.size());
        for (const ActiveExp& ae : peer_list) {
            StqPeerPrefill::Expert pe;
            if (ae.src.peer) {
                pe.blob = ae.src.peer;
                pe.on_peer = true;
            } else if (ae.src.pinned) {
                pe.blob = ae.src.pinned;
            } else {
                pe.blob = ae.peer_blob;
                pe.on_main = ae.peer_on_main;
            }
            pe.L = ae.L;
            pe.ebytes = ae.ebytes;
            pe.tok = reduce_out ? (peer_tok.data() + ae.pos) : (tok_h + ae.pos);
            pe.pair = reduce_out ? (peer_pair.data() + ae.pos) : nullptr;
            pe.n = (int) ae.ne;
            pe.out_off = reduce_out ? 0 : (ae.pos - peer_pos);
            peer_ex.push_back(pe);
        }
        if (!sp->run(x, T, limit, peer_ex, rows_ + (size_t) peer_pos * (size_t) n, st, err, x_f16_,
                     reduce_out ? w : nullptr, reduce_out ? T * K : 0, x_pre_staged ? (void*) x_f16_ev_ : nullptr))
            return false;
        pj.sp = sp;
        pj.stream = st;
        pj.armed = true;
    }

    // Phase 1: batch all VRAM-resident small experts (ne <= kStqFusedRows) into chunked exl3_expert_grouped_v8
    // launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2 touches `gu_`).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
            kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ down rates in prefill batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].L.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            uint32_t* const hp = h_base + plan_off;
            uint32_t* const dp = d_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            ident_ + batch_pos, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_, rows_, st,
                                            limit);
            plan_off = (plan_off + total_words + 1) & ~size_t(1);
            b0 = b1;
        }
    }

    // Phase 2: non-resident small experts (staged fused) and all large experts (fused PAIR1 TC or 2-stream FP16 dq+GEMM).
    const int64_t main_tc_cut = stq_prefill_tc_row_cutoff(device_);
    for (size_t i = 0; i < other.size(); ++i) {
        const ActiveExp& ae = other[i];
        const int e = ae.e;
        const int64_t pos = ae.pos;
        const int64_t ne = ae.ne;
        const kernels::NativeExpertLayout& L = ae.L;
        const uint64_t ebytes = ae.ebytes;
        const core::ExpertTier::Source& src = ae.src;
        const void* blob_dev = nullptr;
        Stage* staged = nullptr;
        if (src.dev) {
            blob_dev = src.dev;
        } else {
            Stage& B = stage_[stq_stage_seq_++ & 1];
            staged = &B;
            cudaStreamWaitEvent(copy_, B.done, 0);
            if (src.pinned) {
                cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            } else if (src.peer && tier_) {
                const int hc = ae.peer_card >= 0 ? ae.peer_card : tier_->home_card(tl, e);
                const int peer_dev = (hc >= 0 && (size_t) hc < tier_->peers().size())
                                         ? tier_->peers()[(size_t) hc]->device()
                                         : (tier_->peer_for(tl) ? tier_->peer_for(tl)->device() : -1);
                if (peer_dev < 0) {
                    err = "deepseek41: peer copy of an STQ expert blob has no owner card";
                    return false;
                }
                int main_dev = 0;
                cudaGetDevice(&main_dev);
                const cudaError_t pe =
                    cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, peer_dev, (size_t) ebytes, copy_);
                if (pe != cudaSuccess) {
                    err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            } else if (ae.file_blob) {
                if (!ae.early && consumed == ready) {
                    if (!stq_reads_.wait(err)) return false;
                    ready = issued;
                    if (!issue()) return false;
                }
                cudaError_t rc = cudaMemcpyAsync(B.blobs, ae.file_blob, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                if (ae.early) {
                    if (--early == 0) for (size_t b = 0; b < reserved && rc == cudaSuccess; ++b)
                        if (file_free_[b]) rc = cudaEventRecord(file_free_[b], copy_);
                } else if (++consumed == ready && rc == cudaSuccess) {
                    rc = cudaEventRecord(file_free_[(reserved + (consumed - 1) / batch) % banks], copy_);
                }
                if (rc != cudaSuccess) {
                    err = std::string("deepseek41: STQ prompt copy: ") + cudaGetErrorString(rc);
                    return false;
                }
            } else {
                cudaEventSynchronize(B.copied);
                const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                    err = "deepseek41: short read of an STQ expert blob";
                    return false;
                }
                cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            blob_dev = B.blobs;
        }
        // Small-row fast path: run fused exl3_expert_grouped directly on the compressed PAIR1 blob
        // instead of writing and re-reading 70.8 MiB of FP16 weights for a handful of tokens.
        if (ne <= kStqFusedRows) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            const size_t pslot = (size_t) buf * (size_t) NE + i;
            StqFusedPlan& hp = h_fused_plan_[pslot];
            hp.ptr = (unsigned long long) blob_dev;
            hp.start[0] = 0;
            hp.start[1] = (int32_t) ne;
            hp.ng = 1;
            StqFusedPlan* dp = stq_fused_plan_ + pslot;
            cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
            kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_ + pos, tok_all_ + pos, 1, ne, x,
                                         stq_fused_scr_, rows_, st, 1, limit);
            if (staged) cudaEventRecord(staged->done, st);
            continue;
        }
        const size_t dq_gu_bytes = 2 * (size_t) ff * (size_t) n * sizeof(uint16_t);
        const bool pair_tc = stq_prefill_tc_enabled() &&
                             ne <= main_tc_cut &&
                             kernels::cpu::stq_pair_supported(L.gu_type) &&
                             kernels::cpu::stq_pair_supported(L.d_type) &&
                             (((uintptr_t) blob_dev & 15u) == 0);
        const int64_t tc_cap = pair_tc ? kernels::exl3_pair_prefill_tc_max_rows(dq_gu_bytes, n, ff) : 0;
        if (tc_cap > 0) {
            if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
            for (int64_t r0 = 0; r0 < ne; r0 += tc_cap) {
                const int nc = (int) std::min<int64_t>(tc_cap, ne - r0);
                kernels::exl3_pair_expert_prefill_tc(
                    L, blob_dev, x_f16_ ? (const void*) x_f16_ : (const void*) x, x_f16_ != nullptr,
                    tok_all_ + pos + r0, nc, limit, (void*) dq_gu_[0],
                    rows_ + (size_t) (pos + r0) * (size_t) n, nullptr, nullptr, nullptr, st);
            }
            if (staged) cudaEventRecord(staged->done, st);
            cudaEventRecord(dq_free_[0], st);
            continue;
        }
        const int d = (int) (stq_dq_seq_++ & 1);
        if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
        cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
        kernels::exl3_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
        kernels::exl3_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
        cudaEventRecord(dq_done_[d], dq_st_);
        if (staged) cudaEventRecord(staged->done, dq_st_);

        cudaStreamWaitEvent(st, dq_done_[d], 0);
        const int64_t chunk_rows = std::min<int64_t>(kStqChunkRows, max_rows_);
        for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
            const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
            if (x_f16_)
                gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
            else
                gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d], CUDA_R_16F, n,
                             x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill gate/up GEMM failed";
                return false;
            }
            swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d], CUDA_R_16F, ff,
                             h_f16, CUDA_R_16F, ff, &zero, rows_ + (size_t) (pos + r0) * (size_t) n, CUDA_R_32F, n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41: STQ prefill down GEMM failed";
                return false;
            }
        }
        cudaEventRecord(dq_free_[d], st);
    }
    // Run the shared expert on main GPU while peer GPUs finish their experts and P2P ring reduction,
    // hiding ~2 ms/layer behind peer latency on both Stage 0 and Stage 1 (xq1_/xq2_/gu_ are idle on `st`).
    if (shared_out && !shared(il, T, x, shared_out, st, err)) return false;
    if (pj.armed) {
        // the peer's rows must land before the weighted sum reads them
        if (!sp->join(st, err)) return false;
        pj.disarm();
    }
    if (!mpj.armed.empty()) {
        // Join peer workers AFTER queuing main GPU Phase 1 + Phase 2 + shared(), eliminating the 1.8-3.2 ms
        // dead-idle startup gap on GPU 0 and GPU 1 while peer worker threads CPU-queue their ~800 kernels!
        for (size_t i = 0; i < mpj.armed.size(); ++i) {
            if (!mpj.armed[i]) continue;
            if (!mpj.armed[i]->join(mpj.in_ring[i] ? nullptr : (void*) st, err)) return false;
            mpj.armed[i] = nullptr;
        }
        if (direct_2peer_reduce) {
            kernels::add_inplace_vec4(mpeer_acc_dev, mpeer_acc2_dev, (int64_t) T * (int64_t) n, st);
        } else if (mpeer_ring_reduce && ring_mpeers.size() >= 2) {
            const int M = (int) ring_mpeers.size();
            const int steps = M - 1;
            int64_t min_recv_rows = INT64_MAX;
            for (int v = 0; v < M; ++v) {
                const int64_t re = msp[ring_mpeers[(size_t) v]]->recv_buf_elems();
                min_recv_rows = std::min<int64_t>(min_recv_rows, re / (int64_t) n);
            }
            int S = (T >= 2048) ? 4 : 1;
            if (min_recv_rows > 0) {
                const int need_s = (int) ((T + (int64_t) M * min_recv_rows - 1) / ((int64_t) M * min_recv_rows));
                S = std::max(S, need_s);
            }
            S = std::min(S, kStqRingMaxSlices);
            if (steps > kStqRingMaxSteps) {
                err = "deepseek41: STQ ring peer count exceeds event ring capacity";
                return false;
            }
            if (stq_ring_evs_.size() < n_mpeers) stq_ring_evs_.resize(n_mpeers);
            const size_t per_card = (size_t) kStqRingDepth * (size_t) kStqRingMaxSlices * (size_t) kStqRingMaxSteps;
            for (int v = 0; v < M; ++v) {
                const size_t cid = ring_mpeers[(size_t) v];
                if (stq_ring_evs_[cid].size() < per_card) {
                    core::OnDevice od(msp[cid]->peer_device());
                    const size_t old = stq_ring_evs_[cid].size();
                    stq_ring_evs_[cid].resize(per_card, nullptr);
                    for (size_t k = old; k < per_card; ++k) {
                        if (cudaEventCreateWithFlags(&stq_ring_evs_[cid][k], cudaEventDisableTiming) != cudaSuccess) {
                            err = "deepseek41: STQ ring event create failed";
                            return false;
                        }
                    }
                }
            }
            const size_t depth_off =
                (size_t) (stq_ring_seq_++ % (uint64_t) kStqRingDepth) * (size_t) kStqRingMaxSlices * (size_t) kStqRingMaxSteps;
            auto ev_at = [&](int v, int step, int s) -> cudaEvent_t {
                return stq_ring_evs_[ring_mpeers[(size_t) v]]
                                    [depth_off + (size_t) s * (size_t) kStqRingMaxSteps + (size_t) step];
            };
            auto seg_bounds = [&](int s, int c_idx, int64_t& off, int64_t& len) {
                const int idx = s * M + c_idx;
                const int total_segs = S * M;
                const int t0 = (int) (((int64_t) T * idx) / total_segs);
                const int t1 = (int) (((int64_t) T * (idx + 1)) / total_segs);
                off = (int64_t) t0 * (int64_t) n;
                len = (int64_t) (t1 - t0) * (int64_t) n;
            };
            for (int s = 0; s < S; ++s) {
                for (int step = 0; step < steps; ++step) {
                    for (int v = 0; v < M; ++v) {
                        const int u = (v + M - 1) % M;
                        const int chunk = (v + M - 1 - step) % M;
                        int64_t off = 0, len = 0;
                        seg_bounds(s, chunk, off, len);
                        StqPeerPrefill* pv = msp[ring_mpeers[(size_t) v]];
                        StqPeerPrefill* pu = msp[ring_mpeers[(size_t) u]];
                        cudaStream_t sv = (cudaStream_t) pv->out_stream();
                        cudaEvent_t w_ev = (step == 0) ? (cudaEvent_t) pu->acc_ready_ev() : ev_at(u, step - 1, s);
                        cudaEvent_t r_ev = ev_at(v, step, s);
                        core::OnDevice od(pv->peer_device());
                        if (step == 0 && s == 0 &&
                            cudaStreamWaitEvent(sv, (cudaEvent_t) pv->acc_ready_ev(), 0) != cudaSuccess) {
                            err = "deepseek41: STQ ring self wait failed";
                            return false;
                        }
                        if (cudaStreamWaitEvent(sv, w_ev, 0) != cudaSuccess) {
                            err = "deepseek41: STQ ring peer wait failed";
                            return false;
                        }
                        if (len > 0) {
                            if (pv->recv_buf() && len <= pv->recv_buf_elems()) {
                                if (cudaMemcpyPeerAsync(pv->recv_buf(), pv->peer_device(), pu->acc_dev() + off,
                                                        pu->peer_device(), (size_t) len * sizeof(float), sv) !=
                                    cudaSuccess) {
                                    err = "deepseek41: STQ ring DMA recv failed";
                                    return false;
                                }
                                kernels::add_inplace_vec4(pv->acc_dev() + off, pv->recv_buf(), len, sv);
                            } else {
                                kernels::add_inplace_vec4(pv->acc_dev() + off, pu->acc_dev() + off, len, sv);
                            }
                        }
                        if (cudaEventRecord(r_ev, sv) != cudaSuccess) {
                            err = "deepseek41: STQ ring record failed";
                            return false;
                        }
                    }
                }
            }
            for (int v = 0; v < M; ++v) {
                StqPeerPrefill* pv = msp[ring_mpeers[(size_t) v]];
                core::OnDevice od(pv->peer_device());
                (void) cudaStreamQuery((cudaStream_t) pv->out_stream());
            }
            for (int s = 0; s < S; ++s) {
                for (int v = 0; v < M; ++v) {
                    const int c_fin = (v + 1) % M;
                    int64_t off = 0, len = 0;
                    seg_bounds(s, c_fin, off, len);
                    StqPeerPrefill* pv = msp[ring_mpeers[(size_t) v]];
                    if (cudaStreamWaitEvent(copy_, ev_at(v, steps - 1, s), 0) != cudaSuccess) {
                        err = "deepseek41: STQ ring gather wait failed";
                        return false;
                    }
                    if (len > 0 && cudaMemcpyPeerAsync(mpeer_acc_dev + off, device_, pv->acc_dev() + off,
                                                       pv->peer_device(), (size_t) len * sizeof(float), copy_) != cudaSuccess) {
                        err = "deepseek41: STQ ring gather failed";
                        return false;
                    }
                }
            }
            if (cudaEventRecord(stq_gather_ev_, copy_) != cudaSuccess) {
                err = "deepseek41: STQ ring gather event record failed";
                return false;
            }
            for (int v = 0; v < M; ++v) {
                const int succ = (v + 1) % M;
                StqPeerPrefill* pv = msp[ring_mpeers[(size_t) v]];
                cudaStream_t sv = (cudaStream_t) pv->out_stream();
                core::OnDevice od(pv->peer_device());
                if (cudaStreamWaitEvent(sv, ev_at(succ, steps - 1, S - 1), 0) != cudaSuccess ||
                    cudaStreamWaitEvent(sv, stq_gather_ev_, 0) != cudaSuccess ||
                    cudaEventRecord((cudaEvent_t) pv->out1_free_ev(), sv) != cudaSuccess ||
                    cudaEventRecord((cudaEvent_t) pv->acc_free_ev(), sv) != cudaSuccess) {
                    err = "deepseek41: STQ ring release failed";
                    return false;
                }
                (void) cudaStreamQuery(sv);
            }
            if (cudaStreamWaitEvent(st, stq_gather_ev_, 0) != cudaSuccess) {
                err = "deepseek41: STQ ring main wait failed";
                return false;
            }
        }
        mpj.armed.clear();
        mpj.in_ring.clear();
    }
    cudaEventRecord(h_done_[buf], st);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        cudaStreamSynchronize(copy_);
        cudaStreamSynchronize(dq_st_);
    }
    weighted_sum_tokens(rows_, map_, w, T, K, n, out, st, mpeer_ring_reduce ? mpeer_acc_dev : peer_acc_dev);
    return true;
}

}  // namespace basalt::models::deepseek41
