// Fast host casts: f16/f32/BF16-RNE single-pass SIMD + OpenMP for zero_runtime hot outputs.
// Matches PyTorch/NumPy round-to-nearest-even for finite values; NaN stays NaN.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static inline __m256i f32x8_to_bf16x8_bits(__m256 v) {
    __m256i u = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i add = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    u = _mm256_add_epi32(u, add);
    u = _mm256_and_si256(u, _mm256_set1_epi32((int)0xFFFF0000u));
    return u;
}

static inline float f32_bf16_scalar(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

extern "C" __declspec(dllexport)
void fast_f16_to_f32_bf16(float* dst, const uint16_t* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        __m256i b = f32x8_to_bf16x8_bits(f);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(b));
    }
    for (int64_t i = nv; i < n; ++i) {
        float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(src[i])));
        dst[i] = f32_bf16_scalar(f);
    }
}

extern "C" __declspec(dllexport)
void fast_f16_to_f32(float* dst, const uint16_t* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (int64_t i = nv; i < n; ++i)
        dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(src[i])));
}

extern "C" __declspec(dllexport)
void fast_f32_to_f16(uint16_t* dst, const float* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m256 f = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(f, 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (int64_t i = nv; i < n; ++i) {
        __m128i h = _mm_cvtps_ph(_mm_set_ss(src[i]), 0);
        dst[i] = (uint16_t)_mm_cvtsi128_si32(h);
    }
}

extern "C" __declspec(dllexport)
void fast_f32_bf16(float* dst, const float* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m256 f = _mm256_loadu_ps(src + i);
        __m256i b = f32x8_to_bf16x8_bits(f);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(b));
    }
    for (int64_t i = nv; i < n; ++i)
        dst[i] = f32_bf16_scalar(src[i]);
}

extern "C" __declspec(dllexport)
int fast_all_finite_f16(const uint16_t* src, int64_t n) {
    int64_t nv = n & ~(int64_t)15;
    const __m256i mask = _mm256_set1_epi16((short)0x7C00);
    for (int64_t i = 0; i < nv; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i bad = _mm256_cmpeq_epi16(_mm256_and_si256(v, mask), mask);
        if (_mm256_movemask_epi8(bad) != 0) return 0;
    }
    for (int64_t i = nv; i < n; ++i)
        if ((src[i] & 0x7C00u) == 0x7C00u) return 0;
    return 1;
}

extern "C" __declspec(dllexport)
int fast_all_finite_f32(const float* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
    const __m256i mask = _mm256_set1_epi32((int)0x7F800000u);
    for (int64_t i = 0; i < nv; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(v, mask), mask);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(bad)) != 0) return 0;
    }
    for (int64_t i = nv; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7F800000u) == 0x7F800000u) return 0;
    }
    return 1;
}

// Row-strided 2D variants (strides in elements, non-negative, cols contiguous).
extern "C" __declspec(dllexport)
void fast_f16_to_f32_bf16_2d(float* dst, const uint16_t* src,
                             int64_t rows, int64_t cols,
                             int64_t dst_stride, int64_t src_stride) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        float* d = dst + r * dst_stride;
        const uint16_t* s = src + r * src_stride;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            __m256 f = _mm256_cvtph_ps(h);
            __m256i b = f32x8_to_bf16x8_bits(f);
            _mm256_storeu_ps(d + i, _mm256_castsi256_ps(b));
        }
        for (; i < cols; ++i) {
            float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
            d[i] = f32_bf16_scalar(f);
        }
    }
}

extern "C" __declspec(dllexport)
void fast_f32_to_f16_2d(uint16_t* dst, const float* src,
                        int64_t rows, int64_t cols,
                        int64_t dst_stride, int64_t src_stride) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        uint16_t* d = dst + r * dst_stride;
        const float* s = src + r * src_stride;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m256 f = _mm256_loadu_ps(s + i);
            __m128i h = _mm256_cvtps_ph(f, 0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h);
        }
        for (; i < cols; ++i) {
            __m128i h = _mm_cvtps_ph(_mm_set_ss(s[i]), 0);
            d[i] = (uint16_t)_mm_cvtsi128_si32(h);
        }
    }
}

extern "C" __declspec(dllexport)
void fast_f16_to_f32_2d(float* dst, const uint16_t* src,
                        int64_t rows, int64_t cols,
                        int64_t dst_stride, int64_t src_stride) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        float* d = dst + r * dst_stride;
        const uint16_t* s = src + r * src_stride;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            _mm256_storeu_ps(d + i, _mm256_cvtph_ps(h));
        }
        for (; i < cols; ++i)
            d[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
    }
}

// 3D strided f16 -> f32 (strides in elements, last dim contiguous).
extern "C" __declspec(dllexport)
void fast_f16_to_f32_3d(float* dst, const uint16_t* src,
                        int64_t n0, int64_t n1, int64_t cols,
                        int64_t dst_s0, int64_t dst_s1,
                        int64_t src_s0, int64_t src_s1) {
#pragma omp parallel for schedule(static) if(n0 * n1 * cols >= 131072)
    for (int64_t a = 0; a < n0; ++a) {
        for (int64_t b = 0; b < n1; ++b) {
            float* d = dst + a * dst_s0 + b * dst_s1;
            const uint16_t* s = src + a * src_s0 + b * src_s1;
            int64_t i = 0;
            for (; i + 8 <= cols; i += 8) {
                __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
                _mm256_storeu_ps(d + i, _mm256_cvtph_ps(h));
            }
            for (; i < cols; ++i)
                d[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
        }
    }
}

extern "C" __declspec(dllexport)
void fast_f16_to_f32_bf16_3d(float* dst, const uint16_t* src,
                             int64_t n0, int64_t n1, int64_t cols,
                             int64_t dst_s0, int64_t dst_s1,
                             int64_t src_s0, int64_t src_s1) {
#pragma omp parallel for schedule(static) if(n0 * n1 * cols >= 131072)
    for (int64_t a = 0; a < n0; ++a) {
        for (int64_t b = 0; b < n1; ++b) {
            float* d = dst + a * dst_s0 + b * dst_s1;
            const uint16_t* s = src + a * src_s0 + b * src_s1;
            int64_t i = 0;
            for (; i + 8 <= cols; i += 8) {
                __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
                __m256 f = _mm256_cvtph_ps(h);
                __m256i bf = f32x8_to_bf16x8_bits(f);
                _mm256_storeu_ps(d + i, _mm256_castsi256_ps(bf));
            }
            for (; i < cols; ++i) {
                float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
                d[i] = f32_bf16_scalar(f);
            }
        }
    }
}

extern "C" __declspec(dllexport)
void fast_f32_to_f16_3d(uint16_t* dst, const float* src,
                        int64_t n0, int64_t n1, int64_t cols,
                        int64_t dst_s0, int64_t dst_s1,
                        int64_t src_s0, int64_t src_s1) {
#pragma omp parallel for schedule(static) if(n0 * n1 * cols >= 131072)
    for (int64_t a = 0; a < n0; ++a) {
        for (int64_t b = 0; b < n1; ++b) {
            uint16_t* d = dst + a * dst_s0 + b * dst_s1;
            const float* s = src + a * src_s0 + b * src_s1;
            int64_t i = 0;
            for (; i + 8 <= cols; i += 8) {
                __m256 f = _mm256_loadu_ps(s + i);
                __m128i h = _mm256_cvtps_ph(f, 0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h);
            }
            for (; i < cols; ++i) {
                __m128i h = _mm_cvtps_ph(_mm_set_ss(s[i]), 0);
                d[i] = (uint16_t)_mm_cvtsi128_si32(h);
            }
        }
    }
}

// 3D strided f32 -> f16 with fused scalar multiply (attention Q tile copy/scale).
// Layout: [n0, n1, cols] with cols contiguous in both src/dst; strides in elements.
extern "C" __declspec(dllexport)
void fast_scale_f32_to_f16_3d(uint16_t* dst, const float* src,
                              int64_t n0, int64_t n1, int64_t cols,
                              int64_t dst_s0, int64_t dst_s1,
                              int64_t src_s0, int64_t src_s1,
                              float scale) {
    __m256 vs = _mm256_set1_ps(scale);
#pragma omp parallel for schedule(static) if(n0 * n1 * cols >= 131072)
    for (int64_t a = 0; a < n0; ++a) {
        for (int64_t b = 0; b < n1; ++b) {
            uint16_t* d = dst + a * dst_s0 + b * dst_s1;
            const float* s = src + a * src_s0 + b * src_s1;
            int64_t i = 0;
            for (; i + 8 <= cols; i += 8) {
                __m256 f = _mm256_mul_ps(_mm256_loadu_ps(s + i), vs);
                __m128i h = _mm256_cvtps_ph(f, 0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h);
            }
            for (; i < cols; ++i) {
                __m128i h = _mm_cvtps_ph(_mm_set_ss(s[i] * scale), 0);
                d[i] = (uint16_t)_mm_cvtsi128_si32(h);
            }
        }
    }
}

// Fused f16 copy + BF16 RNE round (dst = bf16_round(src), both f16).
extern "C" __declspec(dllexport)
void fast_copy_f16_bf16_round(uint16_t* dst, const uint16_t* src, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 f = _mm256_cvtph_ps(h);
        __m256i b = f32x8_to_bf16x8_bits(f);
        __m128i h2 = _mm256_cvtps_ph(_mm256_castsi256_ps(b), 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h2);
    }
    for (int64_t i = nv; i < n; ++i) {
        float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(src[i])));
        f = f32_bf16_scalar(f);
        __m128i h = _mm_cvtps_ph(_mm_set_ss(f), 0);
        dst[i] = (uint16_t)_mm_cvtsi128_si32(h);
    }
}

extern "C" __declspec(dllexport)
void fast_copy_f16_bf16_round_2d(uint16_t* dst, const uint16_t* src,
                                 int64_t rows, int64_t cols,
                                 int64_t dst_stride, int64_t src_stride) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        uint16_t* d = dst + r * dst_stride;
        const uint16_t* s = src + r * src_stride;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            __m256 f = _mm256_cvtph_ps(h);
            __m256i b = f32x8_to_bf16x8_bits(f);
            __m128i h2 = _mm256_cvtps_ph(_mm256_castsi256_ps(b), 0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h2);
        }
        for (; i < cols; ++i) {
            float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
            f = f32_bf16_scalar(f);
            __m128i h = _mm_cvtps_ph(_mm_set_ss(f), 0);
            d[i] = (uint16_t)_mm_cvtsi128_si32(h);
        }
    }
}

// Fused residual Add: out_f32 = bf16_round(f16_to_f32(a) + b), optional round.
extern "C" __declspec(dllexport)
void fast_add_f16_f32_bf16(float* dst, const uint16_t* a, const float* b,
                           int64_t n, int do_round) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m256 fa = _mm256_cvtph_ps(h);
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256 s = _mm256_add_ps(fa, fb);
        if (do_round) {
            __m256i bits = f32x8_to_bf16x8_bits(s);
            s = _mm256_castsi256_ps(bits);
        }
        _mm256_storeu_ps(dst + i, s);
    }
    for (int64_t i = nv; i < n; ++i) {
        float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a[i])));
        float s = fa + b[i];
        if (do_round) s = f32_bf16_scalar(s);
        dst[i] = s;
    }
}

// Fused residual Add to f16 storage: dst = f16(bf16_round(a + b)).
extern "C" __declspec(dllexport)
void fast_add_f16_f16_to_f16_bf16(uint16_t* dst, const uint16_t* a,
                                  const uint16_t* b, int64_t n,
                                  int do_round) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m256 fa = _mm256_cvtph_ps(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 fb = _mm256_cvtph_ps(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 s = _mm256_add_ps(fa, fb);
        if (do_round) {
            s = _mm256_castsi256_ps(f32x8_to_bf16x8_bits(s));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(s, 0));
    }
    for (int64_t i = nv; i < n; ++i) {
        float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a[i])));
        float fb = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b[i])));
        float s = fa + fb;
        if (do_round) s = f32_bf16_scalar(s);
        __m128i h = _mm_cvtps_ph(_mm_set_ss(s), 0);
        dst[i] = (uint16_t)_mm_cvtsi128_si32(h);
    }
}

extern "C" __declspec(dllexport)
void fast_add_f16_f32_to_f16_bf16(uint16_t* dst, const uint16_t* a,
                                  const float* b, int64_t n, int do_round) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m256 fa = _mm256_cvtph_ps(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256 s = _mm256_add_ps(fa, fb);
        if (do_round) {
            s = _mm256_castsi256_ps(f32x8_to_bf16x8_bits(s));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(s, 0));
    }
    for (int64_t i = nv; i < n; ++i) {
        float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a[i])));
        float s = fa + b[i];
        if (do_round) s = f32_bf16_scalar(s);
        __m128i h = _mm_cvtps_ph(_mm_set_ss(s), 0);
        dst[i] = (uint16_t)_mm_cvtsi128_si32(h);
    }
}

// Strided 2D variant: dst[r,c] = f16(bf16_round(f16(a[r,c]) + f32(b[r,c]))).
// Used to fold a Linear residual accumulator into the f16 activation chain
// without a f16->f32 materialization plus torch add_ plus a second read pass.
extern "C" __declspec(dllexport)
void fast_add_f16_f32_to_f16_bf16_2d(uint16_t* dst, int64_t dst_s0,
                                     const uint16_t* a, int64_t a_s0,
                                     const float* b, int64_t b_s0,
                                     int64_t rows, int64_t cols,
                                     int do_round) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        uint16_t* d = dst + r * dst_s0;
        const uint16_t* s = a + r * a_s0;
        const float* t = b + r * b_s0;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m256 fa = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i)));
            __m256 fb = _mm256_loadu_ps(t + i);
            __m256 x = _mm256_add_ps(fa, fb);
            if (do_round) {
                x = _mm256_castsi256_ps(f32x8_to_bf16x8_bits(x));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i),
                             _mm256_cvtps_ph(x, 0));
        }
        for (; i < cols; ++i) {
            float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
            float x = fa + t[i];
            if (do_round) x = f32_bf16_scalar(x);
            __m128i h = _mm_cvtps_ph(_mm_set_ss(x), 0);
            d[i] = (uint16_t)_mm_cvtsi128_si32(h);
        }
    }
}

// Strided 2D f16+f16 residual add in the f16 activation chain:
// dst[r,c] = f16(bf16_round(f16(a[r,c]) + f16(b[r,c]))).
extern "C" __declspec(dllexport)
void fast_add_f16_f16_to_f16_bf16_2d(uint16_t* dst, int64_t dst_s0,
                                     const uint16_t* a, int64_t a_s0,
                                     const uint16_t* b, int64_t b_s0,
                                     int64_t rows, int64_t cols,
                                     int do_round) {
#pragma omp parallel for schedule(static) if(rows * cols >= 131072)
    for (int64_t r = 0; r < rows; ++r) {
        uint16_t* d = dst + r * dst_s0;
        const uint16_t* s = a + r * a_s0;
        const uint16_t* t = b + r * b_s0;
        int64_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            __m256 fa = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i)));
            __m256 fb = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(t + i)));
            __m256 x = _mm256_add_ps(fa, fb);
            if (do_round) {
                x = _mm256_castsi256_ps(f32x8_to_bf16x8_bits(x));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i),
                             _mm256_cvtps_ph(x, 0));
        }
        for (; i < cols; ++i) {
            float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
            float fb = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(t[i])));
            float x = fa + fb;
            if (do_round) x = f32_bf16_scalar(x);
            __m128i h = _mm_cvtps_ph(_mm_set_ss(x), 0);
            d[i] = (uint16_t)_mm_cvtsi128_si32(h);
        }
    }
}

// In-place f16 storage of BF16-RNE-rounded values (f16 value -> BF16 round ->
// f16; exact for BF16 results inside f16 range, NaN stays NaN).
extern "C" __declspec(dllexport)
void fast_f16_bf16_round_inplace(uint16_t* p, int64_t n) {
    int64_t nv = n & ~(int64_t)7;
#pragma omp parallel for schedule(static) if(n >= 131072)
    for (int64_t i = 0; i < nv; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        __m256 f = _mm256_cvtph_ps(h);
        __m256i b = f32x8_to_bf16x8_bits(f);
        __m128i h2 = _mm256_cvtps_ph(_mm256_castsi256_ps(b), 0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + i), h2);
    }
    for (int64_t i = nv; i < n; ++i) {
        float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(p[i])));
        f = f32_bf16_scalar(f);
        __m128i h = _mm_cvtps_ph(_mm_set_ss(f), 0);
        p[i] = (uint16_t)_mm_cvtsi128_si32(h);
    }
}

// 3D strided f16 -> f16 with fused scalar multiply (attention Q chain reuse).
extern "C" __declspec(dllexport)
void fast_scale_f16_to_f16_3d(uint16_t* dst, const uint16_t* src,
                              int64_t n0, int64_t n1, int64_t cols,
                              int64_t dst_s0, int64_t dst_s1,
                              int64_t src_s0, int64_t src_s1,
                              float scale) {
    __m256 vs = _mm256_set1_ps(scale);
#pragma omp parallel for schedule(static) if(n0 * n1 * cols >= 131072)
    for (int64_t a = 0; a < n0; ++a) {
        for (int64_t b = 0; b < n1; ++b) {
            uint16_t* d = dst + a * dst_s0 + b * dst_s1;
            const uint16_t* s = src + a * src_s0 + b * src_s1;
            int64_t i = 0;
            for (; i + 8 <= cols; i += 8) {
                __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
                __m256 f = _mm256_mul_ps(_mm256_cvtph_ps(h), vs);
                __m128i h2 = _mm256_cvtps_ph(f, 0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h2);
            }
            for (; i < cols; ++i) {
                float f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i])));
                __m128i h2 = _mm_cvtps_ph(_mm_set_ss(f * scale), 0);
                d[i] = (uint16_t)_mm_cvtsi128_si32(h2);
            }
        }
    }
}

// Per-group mean/biased variance over row-major (rows, inner), double accum.
extern "C" __declspec(dllexport)
void fast_gn_stats(const float* x, int64_t rows, int64_t inner,
                   double* mean_out, double* var_out) {
#pragma omp parallel for schedule(static) if(rows >= 2)
    for (int64_t r = 0; r < rows; ++r) {
        const float* p = x + r * inner;
        double s = 0.0;
        for (int64_t i = 0; i < inner; ++i) s += (double)p[i];
        double m = s / (double)inner;
        double v = 0.0;
        for (int64_t i = 0; i < inner; ++i) {
            double d = (double)p[i] - m;
            v += d * d;
        }
        mean_out[r] = m;
        var_out[r] = v / (double)inner;
    }
}