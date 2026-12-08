// Run: c++ -std=c++11 -fsanitize=address,undefined test_fringe.cpp -o test_fringe && ./test_fringe
#include <vector>

#include "MMult_4x4_8.h"

static bool check(int m, int n, int k) {
    const int lda = k + 2, ldb = n + 3, ldc = n + 1;
    std::vector<float> a(m * lda, 17), b(k * ldb, 19), c(m * ldc, -3);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
            a[i * lda + p] = (i + p) % 7 - 3;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j)
            b[p * ldb + j] = (2 * p - j) % 5;
    std::vector<float> expected(c);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            for (int p = 0; p < k; ++p)
                expected[i * ldc + j] += a[i * lda + p] * b[p * ldb + j];
    MY_MMult_4x4_8(m, n, k, a.data(), lda, b.data(), ldb, c.data(), ldc);
    return c == expected;
}

int main() {
    return !(check(1, 3, 7) && check(5, 7, 3) && check(4, 4, 8) &&
             check(8, 5, 1) && check(7, 8, 0));
}
