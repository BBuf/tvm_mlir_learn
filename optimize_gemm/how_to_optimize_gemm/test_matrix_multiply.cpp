#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "MMult0.h"
#include "MMult_4x4_8.h"

#ifndef GEMM_IMPL
#define GEMM_IMPL MY_MMult_4x4_8
#endif

static bool benchmark(int size, std::mt19937 &generator) {
    const int m = size, n = size, k = size;
    const int lda = k, ldb = n, ldc = n;
    std::vector<float> a(m * lda), b(k * ldb), c(m * ldc), initial(m * ldc);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    for (float &value : a) value = values(generator);
    for (float &value : b) value = values(generator);
    for (float &value : initial) value = values(generator);
    std::vector<float> expected(initial);
    MatrixMultiply(m, n, k, a.data(), lda, b.data(), ldb, expected.data(), ldc);

    double best = std::numeric_limits<double>::infinity();
    float max_error = 0;
    for (int trial = 0; trial < 20; ++trial) {
        c = initial;
        const auto start = std::chrono::steady_clock::now();
        GEMM_IMPL(m, n, k, a.data(), lda, b.data(), ldb, c.data(), ldc);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        best = std::min(best, std::chrono::duration<double>(elapsed).count());
        for (std::size_t index = 0; index < c.size(); ++index) {
            const float error = std::abs(c[index] - expected[index]);
            if (!std::isfinite(error) || error > 2e-4f + 1e-4f * std::abs(expected[index])) {
                std::fprintf(stderr, "size %d row %zu col %zu expected %g got %g\n",
                             size, index / n, index % n, expected[index], c[index]);
                return false;
            }
            max_error = std::max(max_error, error);
        }
    }
    if (best <= 0.0 || !std::isfinite(best)) return false;
    std::printf("%d %e %e\n", size, 2.0 * m * n * k / (best * 1e9), max_error);
    return true;
}

int main() {
    std::mt19937 generator(42);
    for (int size = 40; size <= 480; size += 40)
        if (!benchmark(size, generator)) return 1;
    return 0;
}
