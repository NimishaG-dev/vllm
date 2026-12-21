#ifndef CPU_ATTN_VEC_HPP
#define CPU_ATTN_VEC_HPP

#include <array>
#include <cstdio>
#include <cstdlib>

#include "cpu_attn_fp8.hpp"
#include "cpu_attn_impl.hpp"

namespace cpu_attention {

namespace {

// Load 32 kv_cache_t elements starting at ptr and return them as two FP32Vec16s
// covering the lower 16 and upper 16 positions.
// For FP8: both halves come from a single BF16Vec32 dequant of 32 bytes.
// For BF16/FP16/FP32: two separate vector loads at ptr and ptr+16.
template <typename kv_cache_t>
FORCE_INLINE std::pair<vec_op::FP32Vec16, vec_op::FP32Vec16> load_b_pair_vec(
    const kv_cache_t* ptr) {
  if constexpr (std::is_same_v<kv_cache_t, c10::Float8_e4m3fn>) {
    // BF16 container, but values are in the FP16 exponent range (bias 15 not
    // 127).
    vec_op::BF16Vec32 bf16_b_reg(reinterpret_cast<const uint8_t*>(ptr),
                                 vec_op::fp8_e4m3_tag{});
    return {vec_op::FP32Vec16(bf16_b_reg, 0), vec_op::FP32Vec16(bf16_b_reg, 1)};
  } else if constexpr (std::is_same_v<kv_cache_t, c10::Float8_e5m2>) {
    vec_op::BF16Vec32 bf16_b_reg(reinterpret_cast<const uint8_t*>(ptr),
                                 vec_op::fp8_e5m2_tag{});
    return {vec_op::FP32Vec16(bf16_b_reg, 0), vec_op::FP32Vec16(bf16_b_reg, 1)};
  } else {
    using load_vec_t = typename VecTypeTrait<kv_cache_t>::vec_t;
    return std::make_pair(vec_op::FP32Vec16(load_vec_t(ptr)),
                          vec_op::FP32Vec16(load_vec_t(ptr + 16)));
  }
}

// 8-2-16 pattern, 8 regs for A, 2 regs for B, 16 regs for C, [8, K] @ [k, 32]
template <typename kv_cache_t>
class TileGemm82 {
 public:
  template <AttentionGemmPhase phase, int32_t k_size>
  FORCE_INLINE static void gemm(const int32_t m_size,
                                float* __restrict__ a_tile,
                                kv_cache_t* __restrict__ b_tile,
                                float* __restrict__ c_tile, const int64_t lda,
                                const int64_t ldb, const int64_t ldc,
                                const int32_t block_size,
                                const int32_t dynamic_k_size,
                                const bool accum_c) {
    switch (m_size) {
      case 1:
        gemm_micro<1>(a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
                      dynamic_k_size, accum_c);
        break;
      case 2:
        gemm_micro<2>(a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
                      dynamic_k_size, accum_c);
        break;
      case 3:
      case 4:
        gemm_micro<4>(a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
                      dynamic_k_size, accum_c);
        break;
      case 5:
      case 6:
        gemm_micro<6>(a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
                      dynamic_k_size, accum_c);
        break;
      case 7:
      case 8:
        gemm_micro<8>(a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
                      dynamic_k_size, accum_c);
        break;
    }
  }

  template <int32_t M>
  static void gemm_micro(float* __restrict__ a_tile,
                         kv_cache_t* __restrict__ b_tile,
                         float* __restrict__ c_tile, const int64_t lda,
                         const int64_t ldb, const int64_t ldc,
                         const int32_t block_size, const int32_t dynamic_k_size,
                         const bool accum_c) {
    static_assert(0 < M && M <= 8);

    float* __restrict__ curr_c_0 = c_tile;
    float* __restrict__ curr_c_1 = c_tile + 16;

    vec_op::FP32Vec16 c_regs[M * 2];
    if (accum_c) {
      float* __restrict__ curr_m_c_0 = curr_c_0;
      float* __restrict__ curr_m_c_1 = curr_c_1;
      vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
        c_regs[i * 2] = vec_op::FP32Vec16(curr_m_c_0);
        c_regs[i * 2 + 1] = vec_op::FP32Vec16(curr_m_c_1);

        // update
        curr_m_c_0 += ldc;
        curr_m_c_1 += ldc;
      });
    }

    float* __restrict__ curr_a = a_tile;
    kv_cache_t* __restrict__ curr_b = b_tile;

    for (int32_t k = 0; k < dynamic_k_size; ++k) {
      auto fp32_b_regs = load_b_pair_vec(curr_b);
      auto fp32_b_0_reg = fp32_b_regs.first;
      auto fp32_b_1_reg = fp32_b_regs.second;

      float* __restrict__ curr_m_a = curr_a;
      vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
        vec_op::FP32Vec16 a_reg(*curr_m_a);
        vec_op::fma(c_regs[i * 2], a_reg, fp32_b_0_reg);
        vec_op::fma(c_regs[i * 2 + 1], a_reg, fp32_b_1_reg);

        // update
        curr_m_a += lda;
      });

      // update
      curr_a += 1;
      curr_b += ldb;
    }

    vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
      c_regs[i * 2].save(curr_c_0);
      c_regs[i * 2 + 1].save(curr_c_1);

      // update
      curr_c_0 += ldc;
      curr_c_1 += ldc;
    });
  }
};

#ifdef __AVX512BF16__
// BF16 bits of load_b_pair_vec's output for FP8 codes 0-127: low bytes in
// [0, 128), high bytes in [128, 256). Exact: FP8 mantissas fit in BF16, and
// the vec decode keeps subnormals.
template <typename kv_cache_t>
const uint8_t* fp8_bf16_lut() {
  alignas(64) static const std::array<uint8_t, 256> lut = []() {
    std::array<uint8_t, 256> table{};
    alignas(64) uint8_t codes[128];
    for (int32_t i = 0; i < 128; ++i) {
      codes[i] = static_cast<uint8_t>(i);
    }
    for (int32_t i = 0; i < 128; i += 32) {
      auto fp32_regs =
          load_b_pair_vec(reinterpret_cast<const kv_cache_t*>(codes + i));
      alignas(64) uint16_t bf16_bits[32];
      _mm512_store_si512(bf16_bits, (__m512i)_mm512_cvtne2ps_pbh(
                                        fp32_regs.second.reg,
                                        fp32_regs.first.reg));
      for (int32_t j = 0; j < 32; ++j) {
        table[i + j] = static_cast<uint8_t>(bf16_bits[j]);
        table[128 + i + j] = static_cast<uint8_t>(bf16_bits[j] >> 8);
      }
    }
    return table;
  }();
  return lut.data();
}

// QK with BF16 pair dot products; PV stays on TileGemm82.
// a_tile holds BF16 Q written by copy_q_heads_tile_bf16: row i starts at
// a_tile + i * lda (float units).
template <typename kv_cache_t>
class TileGemm82BF16QK {
 public:
  template <AttentionGemmPhase phase, int32_t k_size>
  FORCE_INLINE static void gemm(const int32_t m_size,
                                float* __restrict__ a_tile,
                                kv_cache_t* __restrict__ b_tile,
                                float* __restrict__ c_tile, const int64_t lda,
                                const int64_t ldb, const int64_t ldc,
                                const int32_t block_size,
                                const int32_t dynamic_k_size,
                                const bool accum_c) {
    if constexpr (phase == AttentionGemmPhase::PV) {
      TileGemm82<kv_cache_t>::template gemm<phase, k_size>(
          m_size, a_tile, b_tile, c_tile, lda, ldb, ldc, block_size,
          dynamic_k_size, accum_c);
    } else {
      static_assert(k_size % 2 == 0);
      switch (m_size) {
        case 1:
          gemm_micro<1>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 2:
          gemm_micro<2>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 3:
          gemm_micro<3>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 4:
          gemm_micro<4>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 5:
          gemm_micro<5>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 6:
          gemm_micro<6>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 7:
          gemm_micro<7>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
        case 8:
          gemm_micro<8>(a_tile, b_tile, c_tile, lda, ldb, ldc, dynamic_k_size,
                        accum_c);
          break;
      }
    }
  }

  // VBMI byte permutes for the FP8 lookup; bf16_qk_enabled() checks the CPU.
  template <int32_t M>
  __attribute__((target("avx512vbmi"))) static void gemm_micro(
      float* __restrict__ a_tile, kv_cache_t* __restrict__ b_tile,
      float* __restrict__ c_tile, const int64_t lda, const int64_t ldb,
      const int64_t ldc, const int32_t dynamic_k_size, const bool accum_c) {
    static_assert(0 < M && M <= 8);

    const u32_alias_t* __restrict__ a_pairs[M];
    vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
      a_pairs[i] = reinterpret_cast<const u32_alias_t*>(a_tile + i * lda);
    });

    constexpr bool fp8_b = !std::is_same_v<kv_cache_t, c10::BFloat16>;
    __m512i lut_lo_0, lut_lo_1, lut_hi_0, lut_hi_1, pair_idx;
    if constexpr (fp8_b) {
      const uint8_t* lut = fp8_bf16_lut<kv_cache_t>();
      lut_lo_0 = _mm512_load_si512(lut);
      lut_lo_1 = _mm512_load_si512(lut + 64);
      lut_hi_0 = _mm512_load_si512(lut + 128);
      lut_hi_1 = _mm512_load_si512(lut + 192);
      // Byte 16 * l + 2 * p + r takes row r, token 8 * l + p: the pair order
      // that the BF16 unpack below produces.
      alignas(64) static constexpr std::array<uint8_t, 64> idx = []() {
        std::array<uint8_t, 64> t{};
        for (int32_t i = 0; i < 64; ++i) {
          t[i] = static_cast<uint8_t>((i & 1) * 32 + (i >> 4) * 8 +
                                      ((i & 15) >> 1));
        }
        return t;
      }();
      pair_idx = _mm512_load_si512(idx.data());
    }

    vec_op::FP32Vec16 c_regs[M * 2];
    kv_cache_t* __restrict__ curr_b = b_tile;
    for (int32_t k = 0; k < dynamic_k_size; k += 2) {
      // Pair dims k and k+1 per token. unpack works per 128-bit lane, so b_lo
      // holds tokens 0-3, 8-11, 16-19, 24-27 and b_hi tokens 4-7, 12-15, ...
      __m512i b_lo_reg, b_hi_reg;
      if constexpr (fp8_b) {
        const __m512i codes = _mm512_permutexvar_epi8(
            pair_idx,
            _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(curr_b))),
                _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(curr_b + ldb)),
                1));
        const __m512i lo_bytes =
            _mm512_permutex2var_epi8(lut_lo_0, codes, lut_lo_1);
        // The table holds magnitudes; FP8 bit 7 is the BF16 sign bit.
        const __m512i hi_bytes = _mm512_ternarylogic_epi32(
            _mm512_permutex2var_epi8(lut_hi_0, codes, lut_hi_1), codes,
            _mm512_set1_epi8(static_cast<char>(0x80)), 0xF8);
        b_lo_reg = _mm512_unpacklo_epi8(lo_bytes, hi_bytes);
        b_hi_reg = _mm512_unpackhi_epi8(lo_bytes, hi_bytes);
      } else {
        vec_op::BF16Vec32 b_row_0(curr_b);
        vec_op::BF16Vec32 b_row_1(curr_b + ldb);
        b_lo_reg = _mm512_unpacklo_epi16(b_row_0.reg, b_row_1.reg);
        b_hi_reg = _mm512_unpackhi_epi16(b_row_0.reg, b_row_1.reg);
      }
      vec_op::BF16Vec32 b_lo(b_lo_reg);
      vec_op::BF16Vec32 b_hi(b_hi_reg);

      vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
        vec_op::BF16Vec32 a_pair(_mm512_set1_epi32(a_pairs[i][k / 2]));
        vec_op::fma(c_regs[i * 2], a_pair, b_lo);
        vec_op::fma(c_regs[i * 2 + 1], a_pair, b_hi);
      });

      curr_b += 2 * ldb;
    }

    const __m512i token_0_15 = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4,
                                                 5, 6, 7, 20, 21, 22, 23);
    const __m512i token_16_31 = _mm512_setr_epi32(
        8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
    float* __restrict__ curr_c = c_tile;
    vec_op::unroll_loop<int32_t, M>([&](int32_t i) {
      vec_op::FP32Vec16 c_0(_mm512_permutex2var_ps(
          c_regs[i * 2].reg, token_0_15, c_regs[i * 2 + 1].reg));
      vec_op::FP32Vec16 c_1(_mm512_permutex2var_ps(
          c_regs[i * 2].reg, token_16_31, c_regs[i * 2 + 1].reg));
      if (accum_c) {
        c_0 = c_0 + vec_op::FP32Vec16(curr_c);
        c_1 = c_1 + vec_op::FP32Vec16(curr_c + 16);
      }
      c_0.save(curr_c);
      c_1.save(curr_c + 16);

      // update
      curr_c += ldc;
    });
  }
};
#endif

}  // namespace

// This is a general but naive implementation based on vector instructions
template <typename scalar_t, int64_t head_dim, typename kv_cache_scalar_t,
          int64_t head_dim_v>
class AttentionImpl<ISA::VEC, scalar_t, head_dim, kv_cache_scalar_t,
                    head_dim_v> {
  static constexpr bool fp8_kv =
      std::is_same_v<kv_cache_scalar_t, c10::Float8_e4m3fn> ||
      std::is_same_v<kv_cache_scalar_t, c10::Float8_e5m2>;
#ifdef __AVX512BF16__
  static constexpr bool bf16_qk_supported =
      std::is_same_v<scalar_t, c10::BFloat16> && head_dim % 32 == 0;
#else
  static constexpr bool bf16_qk_supported = false;
#endif

  // BF16 Q x K with VLLM_CPU_ATTN_BF16_QK=1; copy_q_heads_tile and
  // execute_attention must agree on it, as it changes the q_buffer format.
  static bool bf16_qk_enabled() {
    if constexpr (bf16_qk_supported) {
      static const bool enabled = []() {
        const char* val = std::getenv("VLLM_CPU_ATTN_BF16_QK");
        const bool on = val && std::atoi(val) != 0 &&
                        __builtin_cpu_supports("avx512vbmi");
        if (on) {
          std::fprintf(stderr, "[cpu_attn] VEC BF16 QxK enabled, head_dim=%ld\n",
                       static_cast<long>(head_dim));
        }
        return on;
      }();
      return enabled;
    } else {
      return false;
    }
  }

 public:
  using query_t = scalar_t;
  using q_buffer_t = float;
  using kv_cache_t = kv_cache_scalar_t;
  using logits_buffer_t = float;
  using partial_output_buffer_t = float;
  using prob_buffer_t = float;

  constexpr static int64_t BlockSizeAlignment =
      32;  // KV token num unit of QK and PV phases
  constexpr static int64_t HeadDimAlignment =
      32;  // headdim num unit of PV phase
  constexpr static int64_t MaxQHeadNumPerIteration = 8;
  constexpr static int64_t HeadDim = head_dim;
  constexpr static int64_t HeadDimV = head_dim_v;
  constexpr static ISA ISAType = ISA::VEC;
  constexpr static bool scale_on_logits = fp8_kv;

  float k_scale = 1.0f;
  float v_scale = 1.0f;

 public:
  void init_from_input(const AttentionInput* input) {
    if constexpr (fp8_kv) {
      k_scale = input->k_scale_fp8;
      v_scale = input->v_scale_fp8;
    }
  }

  float get_output_v_scale() const noexcept {
    if constexpr (fp8_kv) {
      // VEC dequant unpacks FP8 into a pseudo-FP16 layout (exponent bias 15).
      // E4M3 (bias=7) needs correction 2^(15-7) = 2^8; E5M2 bias matches FP16
      // so no correction.
      if constexpr (std::is_same_v<kv_cache_t, c10::Float8_e5m2>) {
        return v_scale;
      } else {
        return v_scale * 0x1p8f;
      }
    }
    return 1.0f;
  }

  template <template <typename tile_gemm_t> typename attention>
  FORCE_INLINE void execute_attention(DEFINE_CPU_ATTENTION_PARAMS) {
    if constexpr (fp8_kv) {
      // Same bias correction as get_output_v_scale: VEC FP8→pseudo-FP16 dequant
      // uses bias 15; E4M3 (bias=7) needs ×2^8, E5M2 (bias=15) needs no
      // correction.
      if constexpr (std::is_same_v<kv_cache_t, c10::Float8_e5m2>) {
        scale *= k_scale;
      } else {
        scale *= k_scale * 0x1p8f;
      }
    }
#ifdef __AVX512BF16__
    if constexpr (bf16_qk_supported) {
      if (bf16_qk_enabled()) {
        attention<TileGemm82BF16QK<kv_cache_t>> attention_iteration;
        attention_iteration(CPU_ATTENTION_PARAMS);
        return;
      }
    }
#endif
    attention<TileGemm82<kv_cache_t>> attention_iteration;
    attention_iteration(CPU_ATTENTION_PARAMS);
  }

  // k_cache_token_group_stride: stride of K cache when move to next
  // BlockSizeAlignment tokens in a block
  constexpr static int64_t k_cache_token_group_stride(
      const int32_t block_size) {
    return BlockSizeAlignment;  // layout of k_cache block is [head_dim,
                                // block_size], row-major
  }

  // v_cache_token_group_stride: stride of V cache when move to next
  // BlockSizeAlignment tokens in a block
  constexpr static int64_t v_cache_token_group_stride(
      const int32_t block_size) {
    return head_dim_v * BlockSizeAlignment;  // layout of v_cache is
                                             // [block_size, head_dim_v]
  }

  // v_cache_head_group_stride: stride of V cache when move to next
  // HeadDimAlignment head dims in a block
  constexpr static int64_t v_cache_head_group_stride(const int32_t block_size) {
    return HeadDimAlignment;  // layout of v_cache is [block_size, head_dim],
                              // row-major
  }

  // Copy q to q_buffer as FP32, or as BF16 when bf16_qk_enabled().
  void copy_q_heads_tile(scalar_t* __restrict__ src,
                         float* __restrict__ q_buffer, const int32_t q_num,
                         const int32_t q_heads_per_kv,
                         const int64_t q_num_stride,
                         const int64_t q_head_stride, float scale) {
#ifdef __AVX512BF16__
    if constexpr (bf16_qk_supported) {
      if (bf16_qk_enabled()) {
        copy_q_heads_tile_bf16(src, q_buffer, q_num, q_heads_per_kv,
                               q_num_stride, q_head_stride, scale);
        return;
      }
    }
#endif
    copy_q_heads_tile_fp32(src, q_buffer, q_num, q_heads_per_kv, q_num_stride,
                           q_head_stride, scale);
  }

  // Copy q to q_buffer and cast it to fp32.
  // FP8: QK scale is folded into execute_attention; copy Q unscaled here.
  void copy_q_heads_tile_fp32(scalar_t* __restrict__ src,
                              float* __restrict__ q_buffer, const int32_t q_num,
                              const int32_t q_heads_per_kv,
                              const int64_t q_num_stride,
                              const int64_t q_head_stride, float scale) {
    static_assert(head_dim % 16 == 0);
    constexpr int32_t unroll_size = head_dim / 16;
    using load_vec_t = typename VecTypeTrait<scalar_t>::vec_t;

    const float effective_scale = fp8_kv ? 1.0f : scale;
    vec_op::FP32Vec16 scale_vec(effective_scale);
    for (int32_t q_num_idx = 0; q_num_idx < q_num; ++q_num_idx) {
      for (int32_t q_head_idx = 0; q_head_idx < q_heads_per_kv; ++q_head_idx) {
        scalar_t* __restrict__ curr_q =
            src + q_num_idx * q_num_stride + q_head_idx * q_head_stride;
        float* __restrict__ curr_q_buffer =
            q_buffer + q_num_idx * q_heads_per_kv * head_dim +
            q_head_idx * head_dim;

        vec_op::unroll_loop<int32_t, unroll_size>([&](int32_t i) {
          load_vec_t vec(curr_q);
          vec_op::FP32Vec16 fp32_vec(vec);
          fp32_vec = fp32_vec * scale_vec;
          fp32_vec.save(curr_q_buffer);

          curr_q += 16;
          curr_q_buffer += 16;
        });
      }
    }
  }

#ifdef __AVX512BF16__
  // BF16 Q for TileGemm82BF16QK. Rows keep the FP32 row stride (head_dim
  // floats), as the driver offsets q_buffer in float units.
  void copy_q_heads_tile_bf16(scalar_t* __restrict__ src,
                              float* __restrict__ q_buffer,
                              const int32_t q_num, const int32_t q_heads_per_kv,
                              const int64_t q_num_stride,
                              const int64_t q_head_stride, const float scale) {
    static_assert(head_dim % 32 == 0);
    constexpr int32_t unroll_size = head_dim / 32;
    using load_vec_t = typename VecTypeTrait<scalar_t>::vec_t;

    vec_op::FP32Vec16 scale_vec(fp8_kv ? 1.0f : scale);
    for (int32_t q_num_idx = 0; q_num_idx < q_num; ++q_num_idx) {
      for (int32_t q_head_idx = 0; q_head_idx < q_heads_per_kv; ++q_head_idx) {
        scalar_t* __restrict__ curr_q =
            src + q_num_idx * q_num_stride + q_head_idx * q_head_stride;
        c10::BFloat16* __restrict__ curr_q_buffer =
            reinterpret_cast<c10::BFloat16*>(
                q_buffer + q_num_idx * q_heads_per_kv * head_dim +
                q_head_idx * head_dim);

        vec_op::unroll_loop<int32_t, unroll_size>([&](int32_t i) {
          vec_op::FP32Vec16 q_0 =
              vec_op::FP32Vec16(load_vec_t(curr_q)) * scale_vec;
          vec_op::FP32Vec16 q_1 =
              vec_op::FP32Vec16(load_vec_t(curr_q + 16)) * scale_vec;
          _mm512_storeu_si512(curr_q_buffer,
                              (__m512i)_mm512_cvtne2ps_pbh(q_1.reg, q_0.reg));

          curr_q += 32;
          curr_q_buffer += 32;
        });
      }
    }
  }
#endif

  // reshape K as column-major and V as row-major
  static void reshape_and_cache(
      const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
      kv_cache_t* __restrict__ key_cache, kv_cache_t* __restrict__ value_cache,
      const int64_t* __restrict__ slot_mapping, const int64_t token_num,
      const int64_t key_token_num_stride, const int64_t value_token_num_stride,
      const int64_t head_num, const int64_t key_head_num_stride,
      const int64_t value_head_num_stride, const int64_t num_blocks,
      const int64_t num_blocks_stride, const int64_t cache_head_num_stride,
      const int64_t block_size, const int64_t block_size_stride,
      const float k_inv = 0.0f, const float v_inv = 0.0f) {
    if constexpr (fp8_kv) {
      constexpr auto qfn = select_fp8_quant_fn<kv_cache_t>();
      reshape_and_cache_fp8_vec_impl<scalar_t, qfn>(
          key, value, reinterpret_cast<uint8_t*>(key_cache),
          reinterpret_cast<uint8_t*>(value_cache), slot_mapping, token_num,
          head_num, head_dim, head_dim_v, block_size, key_token_num_stride,
          key_head_num_stride, value_token_num_stride, value_head_num_stride,
          num_blocks_stride, cache_head_num_stride, num_blocks_stride,
          cache_head_num_stride, k_inv, v_inv);
      return;
    }

#pragma omp parallel for collapse(2)
    for (int64_t token_idx = 0; token_idx < token_num; ++token_idx) {
      for (int64_t head_idx = 0; head_idx < head_num; ++head_idx) {
        const int64_t pos = slot_mapping[token_idx];
        if (pos < 0) {
          // skip
          continue;
        }

        const int64_t block_idx = pos / block_size;
        const int64_t block_offset = pos % block_size;
        {
          // Write Key as column-major
          const scalar_t* key_start_ptr = key +
                                          token_idx * key_token_num_stride +
                                          head_idx * key_head_num_stride;
          scalar_t* key_cache_start_ptr =
              reinterpret_cast<scalar_t*>(key_cache) +
              block_idx * num_blocks_stride + head_idx * cache_head_num_stride +
              block_offset;

#pragma GCC unroll 8
          for (int64_t i = 0, j = 0; i < head_dim; ++i, j += block_size) {
            key_cache_start_ptr[j] = key_start_ptr[i];
          }
        }
        {
          // Write Value as row-major
          const scalar_t* value_start_ptr = value +
                                            token_idx * value_token_num_stride +
                                            head_idx * value_head_num_stride;
          scalar_t* value_cache_start_ptr =
              reinterpret_cast<scalar_t*>(value_cache) +
              block_idx * num_blocks_stride + head_idx * cache_head_num_stride +
              block_offset * head_dim_v;
          std::memcpy(value_cache_start_ptr, value_start_ptr,
                      sizeof(scalar_t) * head_dim_v);
        }
      }
    }
  }
};

}  // namespace cpu_attention

#endif
