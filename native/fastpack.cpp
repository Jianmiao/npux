// 快速 ConstIO runs 重排：源权重按顺序连续，目标按 segs 的 (src_off, dst_off, len) 随机落位。
// 用 OpenMP 多线程 + 16B 向量搬运，替代 NumPy 单线程 fancy-index scatter。
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" __declspec(dllexport)
long long fast_scatter_runs(void* dstv, const void* srcv, const int64_t* segs, int64_t n_runs) {
    uint8_t* dst = static_cast<uint8_t*>(dstv);
    const uint8_t* src = static_cast<const uint8_t*>(srcv);
    const int n = static_cast<int>(n_runs);
#pragma omp parallel for schedule(guided, 64)
    for (int k = 0; k < n; ++k) {
        const int64_t i = segs[(int64_t)k * 3 + 0];
        const int64_t c = segs[(int64_t)k * 3 + 1];
        const int64_t L = segs[(int64_t)k * 3 + 2];
        uint8_t* d = dst + c * 2;
        const uint8_t* s = src + i * 2;
        size_t nb = static_cast<size_t>(L) * 2;
        while (nb >= 64) {
            __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0));
            __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
            __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
            __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0), a);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), b);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), x);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), y);
            s += 64; d += 64; nb -= 64;
        }
        while (nb >= 16) {
            __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
            s += 16; d += 16; nb -= 16;
        }
        if (nb) std::memcpy(d, s, nb);
    }
    return n_runs;
}