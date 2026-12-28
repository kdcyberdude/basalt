// src/kernels/cuda/sampler_wide_fast.cuh - zero-radix-sort compact wide sampler (arbitrary n_vocab, plain & drawn drafts).
//
// For whole-vocab wide sampling (top_k == 0 or >= n_vocab, no penalties/bias/mask/xtc/dynatemp), collects only tokens
// near the peak into shared memory (<= 1024 candidates), bitonic-sorts them in exact descending-logit / ascending-id
// order, and handles both Leviathan/Chen speculative verification (n_drawn > 0) and plain temperature / top_p / min_p
// draws in 3 coalesced kernels instead of CUB DeviceRadixSort over the full vocabulary + strided search.
// Any row whose top set exceeds 1024 or whose draw/cut falls within 1e-9 of a boundary writes -1 so the caller retries
// ONLY that row on the original sample_wide() path with the exact same Philox seed -> 100% bitwise identical.
#pragma once

#include "sampler_wide.cuh"

namespace basalt::kernels {
namespace {

constexpr int kFastWideBlocks = 64;
constexpr int kFastWideThreads = 256;
constexpr int kFastWideCap = 1024;
constexpr int kFastWideMaxRows = 320;

struct alignas(16) FastWideRow {
    unsigned long long item[kFastWideCap];   // (wide_key(s) << 32) | (uint32_t) id
    unsigned peak[kFastWideBlocks];
    double part1[kFastWideBlocks];
    double part2[kFastWideBlocks];
    float d_val;
    float q_val[kWideMaxQ];
    int n;
    int pad_[3];
};

__device__ __forceinline__ unsigned fw_warp_min(unsigned x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor_sync(kFullMask, x, d));
    return x;
}

__device__ __forceinline__ double fw_warp_sum(double x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(kFullMask, x, d);
    return x;
}

__device__ __forceinline__ unsigned long long fw_bitonic_sort(unsigned long long x, unsigned long long* shared, int n) {
    const int i = (int) threadIdx.x;
    for (int size = 2; size / 2 < n; size <<= 1) {
        for (int off = size >> 1; off; off >>= 1) {
            unsigned long long other;
            if (off >= 32) {
                shared[i] = x;
                __syncthreads();
                other = shared[i ^ off];
                __syncthreads();
            } else {
                other = __shfl_xor_sync(kFullMask, x, off);
            }
            const bool low = ((i & size) == 0) == ((i & off) == 0);
            if (low ? other < x : other > x) x = other;
        }
    }
    return x;
}

// Exclusive/inclusive block scan over 1024 threads in double. Returns inclusive sum at lane i and writes total to *tot.
__device__ __forceinline__ double fw_block_incl_scan(double v, double* warp_ends, double& total_out) {
    const int i = (int) threadIdx.x, lane = i & 31, w = i >> 5;
    double incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double o = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off) incl += o;
    }
    if (lane == 31) warp_ends[w] = incl;
    __syncthreads();
    if (w == 0) {
        double x = warp_ends[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const double o = __shfl_up_sync(kFullMask, x, off);
            if (lane >= off) x += o;
        }
        warp_ends[lane] = x;
    }
    __syncthreads();
    total_out = warp_ends[31];
    return w > 0 ? incl + warp_ends[w - 1] : incl;
}

__global__ void __launch_bounds__(kFastWideThreads)
fast_wide_peak_kernel(const float* __restrict__ logits, int n_vocab, FastWideRow* __restrict__ rows) {
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, tid = (int) threadIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const int stride = kFastWideBlocks * kFastWideThreads;
    unsigned best = 0xffffffffu;
    for (int id = b * kFastWideThreads + tid; id < n_vocab; id += stride) {
        const unsigned k = wide_key(l[id]);
        if (k < best) best = k;
    }
    best = fw_warp_min(best);
    __shared__ unsigned wmin[kFastWideThreads / 32];
    if ((tid & 31) == 0) wmin[tid >> 5] = best;
    __syncthreads();
    if (tid < 32) {
        unsigned v = tid < (kFastWideThreads / 32) ? wmin[tid] : 0xffffffffu;
        v = fw_warp_min(v);
        if (tid == 0) {
            rows[t].peak[b] = v;
            if (b == 0) rows[t].n = 0;
        }
    }
}

__global__ void __launch_bounds__(kFastWideThreads)
fast_wide_mass_kernel(const float* __restrict__ logits, int n_vocab, const SamplerParams p,
                      FastWideRow* __restrict__ rows) {
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tid & 31;
    FastWideRow& r = rows[t];
    __shared__ unsigned s_peak_key;
    __shared__ double s_w1[kFastWideThreads / 32], s_w2[kFastWideThreads / 32];
    if (tid < 32) {
        unsigned pk = min(r.peak[tid], r.peak[tid + 32]);
        pk = fw_warp_min(pk);
        if (tid == 0) s_peak_key = pk;
    }
    __syncthreads();
    const float x0 = wide_value(s_peak_key);
    const float ninf = __int_as_float(0xff800000);
    const float inv_t = 1.0f / p.temperature;
    const float smx = x0 * inv_t;
    if (!(x0 > ninf) || !isfinite(x0) || !isfinite(smx)) {
        if (b == 0 && tid == 0) r.n = -1;
        return;
    }
    const bool need_s1 = p.top_p < 1.0f;
    const bool unfiltered = (p.top_p >= 1.0f && p.min_p <= 0.0f);
    const float cut_val = p.min_p > 0.0f ? (x0 + logf(p.min_p))
                                         : (need_s1 ? (x0 - 8.0f) : (x0 - fmaxf(12.0f * p.temperature, 4.0f)));
    const unsigned cut_key = wide_key(cut_val);
    const float* l = logits + (size_t) t * n_vocab;
    const int stride = kFastWideBlocks * kFastWideThreads;
    double s1 = 0.0, s2 = 0.0;
    for (int id = b * kFastWideThreads + tid; id < n_vocab; id += stride) {
        const unsigned k = wide_key(l[id]);
        const float sv = wide_value(k);
        if (sv > ninf) {
            if (need_s1) s1 += exp((double) sv - (double) x0);
            if (unfiltered) s2 += exp((double) (sv * inv_t) - (double) smx);
        }
        const bool keep = (sv > ninf) && (k <= cut_key);
        const unsigned mask = __ballot_sync(kFullMask, keep);
        if (mask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&r.n, __popc(mask));
            base = __shfl_sync(kFullMask, base, 0);
            const unsigned bit = 1u << lane;
            const int at = base + __popc(mask & (bit - 1u));
            if (keep && (unsigned) at < (unsigned) kFastWideCap)
                r.item[at] = ((unsigned long long) k << 32) | (unsigned) id;
        }
    }
    if (need_s1) {
        s1 = fw_warp_sum(s1);
        if (lane == 0) s_w1[tid >> 5] = s1;
    }
    if (unfiltered) {
        s2 = fw_warp_sum(s2);
        if (lane == 0) s_w2[tid >> 5] = s2;
    }
    __syncthreads();
    if (tid < 32) {
        if (need_s1) {
            double v = tid < (kFastWideThreads / 32) ? s_w1[tid] : 0.0;
            v = fw_warp_sum(v);
            if (tid == 0) r.part1[b] = v;
        }
        if (unfiltered) {
            double v = tid < (kFastWideThreads / 32) ? s_w2[tid] : 0.0;
            v = fw_warp_sum(v);
            if (tid == 0) r.part2[b] = v;
        }
    }
    if (b == 0 && t < p.n_drawn && p.drafts != nullptr && p.q_ids != nullptr && p.q_p != nullptr && p.q_n > 0) {
        const int d = p.drafts[t];
        if (d >= 0) {
            if (tid == 0) r.d_val = d < n_vocab ? wide_value(wide_key(l[d])) : ninf;
            const int qn = p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ;
            if (tid < qn) {
                const int qid = p.q_ids[(size_t) t * p.q_n + tid];
                r.q_val[tid] = (qid >= 0 && qid < n_vocab) ? wide_value(wide_key(l[qid])) : ninf;
            }
        }
    }
}

__global__ void __launch_bounds__(kFastWideCap)
fast_wide_draw_kernel(const FastWideRow* __restrict__ rows, int n_vocab, const SamplerParams p,
                      int* __restrict__ out) {
    const int t = (int) blockIdx.x, i = (int) threadIdx.x;
    const FastWideRow& r = rows[t];
    const float ninf = __int_as_float(0xff800000);
    const float inv_t = 1.0f / p.temperature;
    const bool need_s1 = p.top_p < 1.0f;
    const bool unfiltered = (p.top_p >= 1.0f && p.min_p <= 0.0f);

    __shared__ unsigned s_peak_key;
    __shared__ double s_tot1, s_tot2, s_wends[32];
    __shared__ unsigned long long s_sort[kFastWideCap];
    __shared__ double s_cum[kFastWideCap];
    __shared__ int s_id[kFastWideCap];
    __shared__ int s_qi[kWideMaxQ];
    __shared__ double s_qp[kWideMaxQ];
    __shared__ int s_flag, s_pick, s_cut, s_below;

    if (i < 32) {
        unsigned pk = min(r.peak[i], r.peak[i + 32]);
        pk = fw_warp_min(pk);
        if (i == 0) s_peak_key = pk;
    } else if (i < 64 && need_s1) {
        const int j = i - 32;
        double v = r.part1[j] + r.part1[j + 32];
        v = fw_warp_sum(v);
        if (j == 0) s_tot1 = v;
    } else if (i < 96 && unfiltered) {
        const int j = i - 64;
        double v = r.part2[j] + r.part2[j + 32];
        v = fw_warp_sum(v);
        if (j == 0) s_tot2 = v;
    }
    if (i == 0) {
        s_flag = 0;   // 0: continue, 1: done, -1: fallback
        s_pick = kFastWideCap + 1;
        s_cut = kFastWideCap + 1;
        s_below = kFastWideCap + 1;
    }
    __syncthreads();

    const float x0 = wide_value(s_peak_key);
    const float smx = x0 * inv_t;
    if (!(x0 > ninf) || !isfinite(x0) || !isfinite(smx)) {
        if (i == 0) out[t] = -1;
        return;
    }
    const bool has_draft = (t < p.n_drawn && p.drafts != nullptr && p.drafts[t] >= 0 &&
                            p.q_ids != nullptr && p.q_p != nullptr && p.q_n > 0);
    const int qn = has_draft ? (p.q_n < kWideMaxQ ? p.q_n : kWideMaxQ) : 0;
    if (has_draft && i < qn) {
        s_qi[i] = p.q_ids[(size_t) t * p.q_n + i];
        s_qp[i] = (double) p.q_p[(size_t) t * p.q_n + i];
    }
    __syncthreads();

    // Fast path A: unfiltered (top_p == 1, min_p == 0) + speculative draft accepted (works even when r.n > 1024!).
    if (unfiltered && has_draft) {
        if (i == 0) {
            const double tot2 = s_tot2;
            if (!isfinite(tot2) || tot2 <= 0.0) {
                s_flag = -1;
            } else {
                const int d = p.drafts[t];
                double qd = 0.0;
                for (int j = 0; j < qn; ++j)
                    if (s_qi[j] == d) { qd = s_qp[j]; break; }
                const double pd = (r.d_val > ninf) ? (exp((double) (r.d_val * inv_t) - (double) smx) / tot2) : 0.0;
                const float keep = philox_uniform(row_seed(p, t), row_counter(p, t), kPhiloxKeep);
                if (qd > 0.0) {
                    const double kqd = (double) keep * qd;
                    if (fabs(pd - qd) <= 1e-9 || fabs(pd - kqd) <= 1e-9) {
                        s_flag = -1;   // too close to decision boundary: verify on exact sorted path
                    } else if (pd >= qd || kqd < pd) {
                        out[t] = d;
                        s_flag = 1;    // accepted!
                    }
                }
            }
        }
        __syncthreads();
        if (s_flag != 0) {
            if (s_flag < 0 && i == 0) out[t] = -1;
            return;
        }
    }

    const int n = r.n;
    if (n <= 0 || n > kFastWideCap) {
        if (i == 0) out[t] = -1;
        return;
    }

    unsigned long long item = i < n ? r.item[i] : ~0ull;
    item = fw_bitonic_sort(item, s_sort, n);
    s_sort[i] = item;
    const float val = i < n ? wide_value((unsigned) (item >> 32)) : ninf;
    const int id = i < n ? (int) (unsigned) item : -1;
    s_id[i] = id;
    __syncthreads();

    int n_keep = n;
    double total2 = s_tot2;

    if (!unfiltered) {
        // Compute min_p cutoff and top_p cutoff on the sorted top prefix.
        if (p.min_p > 0.0f) {
            const float thresh = x0 + logf(p.min_p);
            if (i < n && val < thresh) atomicMin(&s_below, i);
        }
        if (need_s1) {
            const double tot1 = s_tot1;
            const double e1 = (i < n && val > ninf) ? exp((double) val - (double) x0) : 0.0;
            double dummy_tot = 0.0;
            const double c1 = fw_block_incl_scan(e1, s_wends, dummy_tot);
            const double thr1 = (double) p.top_p * tot1;
            if (!isfinite(tot1) || tot1 < 1.0) {
                if (i == 0) s_flag = -1;
            } else if (i < n) {
                if (fabs(c1 - thr1) <= 1e-9 * tot1) atomicMin(&s_cut, -1);
                else if (c1 >= thr1) atomicMin(&s_cut, i);
            }
        }
        __syncthreads();
        if (s_flag < 0 || s_cut < 0) {
            if (i == 0) out[t] = -1;
            return;
        }
        int cut = n;
        if (need_s1) {
            if (s_cut >= n) {
                // top_p threshold did not cross within the collected prefix: fallback unless min_p already truncated earlier.
                if (p.min_p <= 0.0f) {
                    if (i == 0) out[t] = -1;
                    return;
                }
                cut = n;
            } else {
                cut = s_cut + 1;
            }
            const int mk = p.min_keep < n_vocab ? p.min_keep : n_vocab;
            if (cut < mk) {
                if (mk > n) {
                    if (i == 0) out[t] = -1;
                    return;
                }
                cut = mk;
            }
        }
        const int below = s_below < n ? s_below : n;
        n_keep = cut < below ? cut : below;
        if (n_keep <= 0) {
            if (i == 0) out[t] = -1;
            return;
        }
        const double e2 = (i < n_keep && val > ninf) ? exp((double) (val * inv_t) - (double) smx) : 0.0;
        const double c2 = fw_block_incl_scan(e2, s_wends, total2);
        s_cum[i] = c2;
        if (i == 0) s_tot2 = total2;
        __syncthreads();
        if (!isfinite(total2) || total2 <= 0.0) {
            if (i == 0) out[t] = -1;
            return;
        }
        // Check draft acceptance on filtered kept prefix.
        if (has_draft) {
            const int d = p.drafts[t];
            if (i < n_keep && id == d) {
                double qd = 0.0;
                for (int j = 0; j < qn; ++j)
                    if (s_qi[j] == d) { qd = s_qp[j]; break; }
                const double pd = e2 / total2;
                const float keep = philox_uniform(row_seed(p, t), row_counter(p, t), kPhiloxKeep);
                if (qd > 0.0) {
                    const double kqd = (double) keep * qd;
                    if (fabs(pd - qd) <= 1e-9 || fabs(pd - kqd) <= 1e-9) {
                        s_flag = -1;
                    } else if (pd >= qd || kqd < pd) {
                        out[t] = d;
                        s_flag = 1;
                    }
                }
            }
            __syncthreads();
            if (s_flag != 0) {
                if (s_flag < 0 && i == 0) out[t] = -1;
                return;
            }
        }
    } else {
        // Unfiltered: total2 was computed over full vocab in Kernel 2; scan prefix terms in shared memory.
        if (!isfinite(total2) || total2 <= 0.0) {
            if (i == 0) out[t] = -1;
            return;
        }
        const double e2 = (i < n_keep && val > ninf) ? exp((double) (val * inv_t) - (double) smx) : 0.0;
        double prefix_tot = 0.0;
        const double c2 = fw_block_incl_scan(e2, s_wends, prefix_tot);
        s_cum[i] = c2;
        __syncthreads();
    }

    if (!has_draft) {
        const double thr = (double) philox_uniform(row_seed(p, t), row_counter(p, t)) * total2;
        if (i < n_keep && thr < s_cum[i]) atomicMin(&s_pick, i);
        __syncthreads();
        if (i == 0) {
            const int pk = s_pick;
            const double eps = 1e-9 * total2;
            if (pk < n_keep && fabs(s_cum[pk] - thr) > eps && (pk == 0 || fabs(s_cum[pk - 1] - thr) > eps)) {
                out[t] = s_id[pk];
            } else {
                out[t] = -1;
            }
        }
        return;
    }

    // Residual draw for rejected speculative draft: rv_i = max(p_i - q_i, 0).
    const double e2 = (i < n_keep && val > ninf) ? exp((double) (val * inv_t) - (double) smx) : 0.0;
    double qi_v = 0.0;
    if (i < n_keep) {
        for (int j = 0; j < qn; ++j)
            if (s_qi[j] == id) { qi_v = s_qp[j]; break; }
    }
    const double pi_v = e2 / total2;
    const double rv = i < n_keep ? fmax(pi_v - qi_v, 0.0) : 0.0;
    double rpref_tot = 0.0;
    const double rcum = fw_block_incl_scan(rv, s_wends, rpref_tot);
    s_cum[i] = rcum;

    // Exact total overlap across all qn proposals (including any proposal token outside top-1024 in unfiltered mode).
    __shared__ double s_ov_tot;
    if (i < 64) {
        double ov = 0.0;
        if (i < qn) {
            if (unfiltered) {
                const float qv = r.q_val[i];
                if (qv > ninf) {
                    const double pq = exp((double) (qv * inv_t) - (double) smx) / total2;
                    ov = fmin(pq, s_qp[i]);
                }
            } else {
                const int target_id = s_qi[i];
                for (int k = 0; k < n_keep; ++k) {
                    if (s_id[k] == target_id) {
                        const float vk = wide_value((unsigned) (s_sort[k] >> 32));
                        const double pk = vk > ninf ? exp((double) (vk * inv_t) - (double) smx) / total2 : 0.0;
                        ov = fmin(pk, s_qp[i]);
                        break;
                    }
                }
            }
        }
        // Store per-proposal overlap in s_qp[i] (no longer needed) and sum on thread 0.
        if (i < qn) s_qp[i] = ov;
    }
    __syncthreads();
    if (i == 0) {
        double ov_sum = 0.0;
        for (int j = 0; j < qn; ++j) ov_sum += s_qp[j];
        s_ov_tot = ov_sum;
    }
    __syncthreads();

    const double mass = 1.0 - s_ov_tot;
    if (!isfinite(mass) || mass <= 1e-9) {
        if (i == 0) out[t] = -1;
        return;
    }
    const double thr = (double) philox_uniform(row_seed(p, t), row_counter(p, t)) * mass;
    if (i < n_keep && rv > 0.0 && thr < s_cum[i]) atomicMin(&s_pick, i);
    __syncthreads();
    if (i == 0) {
        const int pk = s_pick;
        const double eps = 1e-9 * mass;
        if (pk < n_keep && fabs(s_cum[pk] - thr) > eps && (pk == 0 || fabs(s_cum[pk - 1] - thr) > eps)) {
            out[t] = s_id[pk];
        } else {
            out[t] = -1;
        }
    }
}

}  // namespace

bool try_sample_wide_fast(const float* logits, int n_tokens, int n_vocab, const SamplerParams& p,
                          int* out, void* stream) {
    if (n_tokens <= 0 || n_tokens > kFastWideMaxRows || n_vocab <= 0 || !logits || !out || stream_capturing(stream))
        return false;
    if (p.greedy || p.temperature <= 0.0f || p.penalty_last_n > 0 || p.logit_bias != nullptr ||
        p.allow_mask != nullptr || p.top_ids != nullptr || p.n_top != 0 || p.xtc_prob > 0.0f ||
        p.dyna_low != p.dyna_high || p.smooth_factor != 0.0f || p.tfs_z > 0.0f || p.typical_p > 0.0f ||
        p.top_a > 0.0f || p.q_n > kWideMaxQ)
        return false;
    if (sampler_list_len(p.top_k, n_vocab) < n_vocab) return false;
    // Reuse WideBuffers' keys_in..ids storage (zero extra VRAM on >= 128K vocabs).
    WideBuffers w{};
    if (!wide_buffers(stream, n_vocab, w)) return false;
    const size_t avail = 4ull * (size_t) kWideRows * (size_t) n_vocab * 4ull;
    if ((size_t) n_tokens * sizeof(FastWideRow) > avail) return false;
    auto* rows = reinterpret_cast<FastWideRow*>(w.keys_in);
    const cudaStream_t cs = (cudaStream_t) stream;
    fast_wide_peak_kernel<<<dim3((unsigned) kFastWideBlocks, (unsigned) n_tokens), kFastWideThreads, 0, cs>>>(
        logits, n_vocab, rows);
    fast_wide_mass_kernel<<<dim3((unsigned) kFastWideBlocks, (unsigned) n_tokens), kFastWideThreads, 0, cs>>>(
        logits, n_vocab, p, rows);
    fast_wide_draw_kernel<<<(unsigned) n_tokens, kFastWideCap, 0, cs>>>(rows, n_vocab, p, out);
    if (cudaEventRecordWithFlags(w.done, cs, 0) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace basalt::kernels
