// src/kernels/cuda/exl3_prefill_tc.cuh - Fused in-register PAIR1 STQ -> FP16 Tensor-Core prefill GEMM.
// Factors W = diag(svh) H inner H diag(suh) directly on activations (eliminating the 70.8 MiB FP16 HBM dequant
// write + read round-trip per expert) and decodes PAIR1 codewords in registers inside a 64x32 XOR-swizzled
// cp.async.cg double-buffered Tensor-Core GEMM (24 KiB SMEM -> 4 CTAs/SM, 0 register spills on sm_89 & sm_120).
// Supports all 25 W16 and 11 W18 PAIR1 rates via 3 template instantiations (<1,16>, <2,16>, <2,18>).
#pragma once

#include "exl3_band_pair.cuh"
#include "exl3_codes.cuh"
#include "exl3_common.cuh"

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// Single-read 128-thread input transform: gathers x[tok[r]] once (FP16 or FP32), multiplies by suh_g and suh_u,
// applies normalized fwht128, and scales each 128-element block by a power-of-two into normal FP16 range.
template<typename XType>
__global__ void k_prefill_tc_in_gu(const XType* __restrict__ x, const int32_t* __restrict__ tok,
                                   const __half* __restrict__ suh_g, const __half* __restrict__ suh_u,
                                   int nc, int n_in,
                                   __half* __restrict__ xg, float* __restrict__ inv_g,
                                   __half* __restrict__ xu, float* __restrict__ inv_u) {
    const int b = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (r >= nc) return;
    const int t128 = (int) threadIdx.x;
    const int col = b * 128 + t128;
    const int tid = tok[r];
    __shared__ float sm[128];
    __shared__ float smax[4];
    const float xv = std::is_same_v<XType, __half> ? __half2float(x[(size_t) tid * (size_t) n_in + (size_t) col])
                                                   : (float) x[(size_t) tid * (size_t) n_in + (size_t) col];
    const int warp = t128 >> 5, lane = t128 & 31;
    const int nb = n_in >> 7;
    auto emit = [&](const __half* suh, __half* dst, float* inv_dst) {
        const float v = fwht128(xv * __half2float(suh[col]), sm, t128);
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) smax[warp] = am;
        __syncthreads();
        const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        const bool live = amax >= 0x1p-100f;
        const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
        const float inv = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
        dst[(size_t) r * (size_t) n_in + (size_t) col] = __float2half_rn(v * s);
        if (t128 == 0) inv_dst[(size_t) r * (size_t) nb + (size_t) b] = inv;
        __syncthreads();
    };
    emit(suh_g, xg, inv_g);
    emit(suh_u, xu, inv_u);
}

// Output Hadamard for gate & up -> svh_g/svh_u -> clamped SwiGLU -> suh_d -> fwht128 -> normalized FP16 down input.
__global__ void k_prefill_tc_mid_swiglu(const float* __restrict__ yg, const float* __restrict__ yu,
                                        const __half* __restrict__ svh_g, const __half* __restrict__ svh_u,
                                        const __half* __restrict__ suh_d,
                                        int nc, int n_ff, float clamp_limit,
                                        __half* __restrict__ xh, float* __restrict__ inv_h) {
    const int b = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (r >= nc) return;
    const int t128 = (int) threadIdx.x;
    const int col = b * 128 + t128;
    __shared__ float sm[128];
    __shared__ float smax[4];
    float gv = fwht128(yg[(size_t) r * (size_t) n_ff + (size_t) col], sm, t128) * __half2float(svh_g[col]);
    float uv = fwht128(yu[(size_t) r * (size_t) n_ff + (size_t) col], sm, t128) * __half2float(svh_u[col]);
    if (clamp_limit > 0.f) {
        gv = fminf(gv, clamp_limit);
        uv = fmaxf(fminf(uv, clamp_limit), -clamp_limit);
    }
    const float h = (gv / (1.f + expf(-gv))) * uv;
    const float hv = fwht128(h * __half2float(suh_d[col]), sm, t128);
    const int warp = t128 >> 5, lane = t128 & 31;
    float am = fabsf(hv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) smax[warp] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    const float inv = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
    xh[(size_t) r * (size_t) n_ff + (size_t) col] = __float2half_rn(hv * s);
    if (t128 == 0) inv_h[(size_t) r * (size_t) (n_ff >> 7) + (size_t) b] = inv;
}

// Down output Hadamard -> svh_d -> contiguous row output [nc][n_embd].
__global__ void k_prefill_tc_out_dn(const float* __restrict__ yd, const __half* __restrict__ svh_d,
                                    int nc, int n_embd, float* __restrict__ out) {
    const int b = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (r >= nc) return;
    const int t128 = (int) threadIdx.x;
    const int col = b * 128 + t128;
    __shared__ float sm[128];
    out[(size_t) r * (size_t) n_embd + (size_t) col] =
        fwht128(yd[(size_t) r * (size_t) n_embd + (size_t) col], sm, t128) * __half2float(svh_d[col]);
}

// Down output Hadamard -> svh_d -> fused weighted accumulation directly into acc[tok[r]][col] (skips d_out_ +
// separate accum_weighted_rows kernel on peer-reduced prefill; requires unique tok[r] within this expert).
__global__ void k_prefill_tc_out_dn_accum(const float* __restrict__ yd, const __half* __restrict__ svh_d,
                                          const int32_t* __restrict__ tok, const float* __restrict__ w,
                                          const int32_t* __restrict__ pair,
                                          int nc, int n_embd, float* __restrict__ acc) {
    const int b = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    if (r >= nc) return;
    const int t128 = (int) threadIdx.x;
    const int col = b * 128 + t128;
    __shared__ float sm[128];
    const float v = fwht128(yd[(size_t) r * (size_t) n_embd + (size_t) col], sm, t128) * __half2float(svh_d[col]);
    const float wt = w[pair[r]];
    const size_t dst = (size_t) tok[r] * (size_t) n_embd + (size_t) col;
    acc[dst] = fmaf(wt, v, acc[dst]);
}

__device__ __forceinline__ void tc_cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

// 64x32 fused PAIR1 -> FP16 Tensor-Core GEMM (4 warps = 128 threads = 2 band-pairs; 4 n8 MMA tiles/warp).
// Uses XOR-swizzled sm_x[2][32][128] (16 KiB) + sm_w[2][2][kWStage] (<= 8 KiB) = <= 24 KiB SMEM (4 CTAs/SM at
// MaxShared carveout, 0 register spills on sm_89 & sm_120). Plain cp.async.cg (no L2::cache_hint descriptor)
// avoids an sm_120 ptxas odd-UR descriptor bug under 128-reg launch bounds.
template<int KIND, int W>
__global__ void __launch_bounds__(128, 4)
k_exl3_pair_gemm_tc_64x32(const uint8_t* __restrict__ w_base, size_t up_off,
                          int pair_n, uint32_t mult, uint32_t mask0, uint32_t mask1,
                          const __half* __restrict__ x0, const float* __restrict__ inv0,
                          const __half* __restrict__ x1, const float* __restrict__ inv1,
                          float* __restrict__ y0, float* __restrict__ y1,
                          int nc, int n_in, int n_out) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 32;
    constexpr int N_BP = 2;
    constexpr int N_NT = 4;
    constexpr int kWStage = (KIND == 1) ? 336 : 512;

    const int tiles_m = n_out / TILE_M;
    const int mat = (int) blockIdx.x / tiles_m;
    const int tm = (int) blockIdx.x % tiles_m;
    const int tn = (int) blockIdx.y;
    const int tok0 = tn * TILE_N;
    if (tok0 >= nc) return;
    const int n_tok_tile = min(TILE_N, nc - tok0);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int bp = warp >> 1;
    const int bside = warp & 1;
    const int t64 = (bside << 5) | lane;

    const int kt_n = n_in >> 4;
    const int nb = n_in >> 7;
    const int TW = pair_n >> 1;
    const int bp_global = tm * N_BP + bp;

    const uint32_t* __restrict__ w_mat = (const uint32_t*) (w_base + (size_t) mat * up_off);
    const uint32_t* __restrict__ bp_tiles = w_mat + (size_t) bp_global * (size_t) kt_n * (size_t) pair_n;

    const __half* __restrict__ x_mat = (mat == 0) ? x0 : x1;
    const float* __restrict__ inv_mat = (mat == 0) ? inv0 : inv1;
    float* __restrict__ y_mat = (mat == 0) ? y0 : y1;

    __shared__ __align__(16) __half sm_x[2][TILE_N][128];
    __shared__ __align__(16) uint32_t sm_w[2][N_BP][kWStage];

    const PairLaneWin<KIND, W> lw(lane, pair_n);

    auto issue_block = [&](int stg, int b) {
        const int c8 = tid & 15;
        const int col8 = c8 << 3;
        const int r0 = tid >> 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = r0 + (s << 3);
            const int gr = tok0 + min(r, n_tok_tile - 1);
            const int swz_col = (c8 ^ (r & 7)) << 3;
            const void* src = x_mat + (size_t) gr * (size_t) n_in + (size_t) b * 128 + col8;
            tc_cp_async_cg_16(&sm_x[stg][r][swz_col], src);
        }
        const uint4* w_src4 = (const uint4*) (bp_tiles + (size_t) (b << 3) * (size_t) pair_n);
        uint4* w_dst4 = (uint4*) sm_w[stg][bp];
        const int n_u4 = pair_n << 1;
        if (t64 < n_u4) tc_cp_async_cg_16(w_dst4 + t64, w_src4 + t64);
        if (t64 + 64 < n_u4) tc_cp_async_cg_16(w_dst4 + t64 + 64, w_src4 + t64 + 64);
        cp_async_commit();
    };

    float acc[N_NT][4];
#pragma unroll
    for (int ni = 0; ni < N_NT; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.f;

    issue_block(0, 0);
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        if (b + 1 < nb) {
            issue_block(cur ^ 1, b + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float d[N_NT][4];
#pragma unroll
        for (int ni = 0; ni < N_NT; ++ni)
#pragma unroll
            for (int j = 0; j < 4; ++j) d[ni][j] = 0.f;

        const uint32_t* w_base_sm = sm_w[cur][bp] + bside * TW;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t wv[PairLaneWin<KIND, W>::NW], a[4];
            load_pair_words<KIND, W>(lw, w_base_sm + k * pair_n, wv);
            pair_frag<KIND, W>(lw, wv, mult, mask0, mask1, a);

            const int swz0 = ((k << 1) ^ gid) << 3;
            const int swz1 = (((k << 1) | 1) ^ gid) << 3;
#pragma unroll
            for (int ni = 0; ni < N_NT; ++ni) {
                const int r = (ni << 3) + gid;
                const uint32_t b0 = *(const uint32_t*) &sm_x[cur][r][swz0 + (tig << 1)];
                const uint32_t b1 = *(const uint32_t*) &sm_x[cur][r][swz1 + (tig << 1)];
                mma16816(d[ni], a, b0, b1);
            }
        }

#pragma unroll
        for (int ni = 0; ni < N_NT; ++ni) {
            const int r0i = tok0 + min((ni << 3) + (tig << 1), n_tok_tile - 1);
            const int r1i = tok0 + min((ni << 3) + (tig << 1) + 1, n_tok_tile - 1);
            const float s0 = __ldg(inv_mat + (size_t) r0i * (size_t) nb + (size_t) b);
            const float s1 = __ldg(inv_mat + (size_t) r1i * (size_t) nb + (size_t) b);
            acc[ni][0] = fmaf(d[ni][0], s0, acc[ni][0]);
            acc[ni][1] = fmaf(d[ni][1], s1, acc[ni][1]);
            acc[ni][2] = fmaf(d[ni][2], s0, acc[ni][2]);
            acc[ni][3] = fmaf(d[ni][3], s1, acc[ni][3]);
        }
        if (b + 1 < nb) __syncthreads();
    }

    static_assert(sizeof(sm_x) >= (size_t) TILE_N * (size_t) TILE_M * sizeof(float));
    float* sm_out = (float*) &sm_x[0][0][0];
    __syncthreads();
#pragma unroll
    for (int ni = 0; ni < N_NT; ++ni) {
        const int t0 = (ni << 3) + (tig << 1);
        const int r0 = (warp << 4) + gid;
        sm_out[t0 * TILE_M + r0] = acc[ni][0];
        sm_out[(t0 + 1) * TILE_M + r0] = acc[ni][1];
        sm_out[t0 * TILE_M + r0 + 8] = acc[ni][2];
        sm_out[(t0 + 1) * TILE_M + r0 + 8] = acc[ni][3];
    }
    __syncthreads();

    const int c4 = tid & 15;
    const int row0 = tid >> 4;
    const int out_col0 = tm * TILE_M + (c4 << 2);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = row0 + (s << 3);
        if (r < n_tok_tile) {
            const float4 v = *(const float4*) &sm_out[r * TILE_M + (c4 << 2)];
            *(float4*) (y_mat + (size_t) (tok0 + r) * (size_t) n_out + (size_t) out_col0) = v;
        }
    }
}

inline void ensure_prefill_tc_carveout() {
    static std::atomic<uint32_t> s_done{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << (unsigned) dev;
    if ((s_done.load(std::memory_order_acquire) & bit) != 0) return;
    (void) cudaFuncSetAttribute(k_exl3_pair_gemm_tc_64x32<1, 16>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void) cudaFuncSetAttribute(k_exl3_pair_gemm_tc_64x32<2, 16>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void) cudaFuncSetAttribute(k_exl3_pair_gemm_tc_64x32<2, 18>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    s_done.fetch_or(bit, std::memory_order_release);
}

inline void launch_pair_gemm_tc_64x32(const uint8_t* w_base, size_t up_off, int pair_n, int window,
                                      uint32_t mult, uint32_t mask0, uint32_t mask1,
                                      const __half* x0, const float* inv0, const __half* x1, const float* inv1,
                                      float* y0, float* y1, int n_mat, int nc, int n_in, int n_out, cudaStream_t st) {
    const dim3 grid((unsigned) (n_mat * (n_out / 64)), (unsigned) ((nc + 31) / 32));
    if (pair_n <= 42) {
        k_exl3_pair_gemm_tc_64x32<1, 16><<<grid, 128, 0, st>>>(
            w_base, up_off, pair_n, mult, mask0, mask1, x0, inv0, x1, inv1, y0, y1, nc, n_in, n_out);
    } else if (window == cpu::kStqPairW18Window) {
        k_exl3_pair_gemm_tc_64x32<2, 18><<<grid, 128, 0, st>>>(
            w_base, up_off, pair_n, mult, mask0, mask1, x0, inv0, x1, inv1, y0, y1, nc, n_in, n_out);
    } else {
        k_exl3_pair_gemm_tc_64x32<2, 16><<<grid, 128, 0, st>>>(
            w_base, up_off, pair_n, mult, mask0, mask1, x0, inv0, x1, inv1, y0, y1, nc, n_in, n_out);
    }
}

}  // namespace
}  // namespace basalt::kernels
