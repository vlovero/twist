#pragma once

#include "GL/gl.h"
#include "fmt/core.h"
#include "fmt/ranges.h"
#include "krylov/bicgstab.h"
#include "linalg.h"
#include "profiling.h"
#include "shared.h"
#include "standing_wave.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cstddef>
#include <omp.h>
#include <stdexcept>
#include <type_traits>

extern "C" {
    void dger_(const int *m, const int *n, const double *alpha, const double *x, const int *incx, const double *y, const int *incy, double *a, const int *lda);
    void zger_(const int *m, const int *n, const std::complex<double> *alpha, const std::complex<double> *x, const int *incx, const std::complex<double> *y, const int *incy, std::complex<double> *a, const int *lda);
}

namespace TWIST::ColMat
{
    namespace linalg
    {
        template <typename data_t>
        void gemv(const char *trans, const int m, const int n, const data_t alpha, const data_t *A, const int lda, const data_t *x, const int incx, const data_t beta, data_t *y, const int incy)
        {
            if ((m == 0) || (n == 0)) {
                return;
            }
            if constexpr (std::is_same_v<data_t, double>) {
                dgemv_(trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                zgemv_(trans, &m, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
            }
        }

        template <typename data_t>
        void latrn(const ptrdiff_t n, data_t *A, const ptrdiff_t ldA)
        {
            data_t temp;
            ptrdiff_t i, j;
            for (i = 0; i < n; i++) {
                for (j = i + 1; j < n; j++) {
                    temp = A[i * ldA + j];
                    A[i * ldA + j] = A[j * ldA + i];
                    A[j * ldA + i] = temp;
                }
            }
        }

        template <typename data_t>
        void getrf(const int m, const int n, data_t *A, const int lda, int *ipiv, int *info)
        {
            if constexpr (std::is_same_v<data_t, double>) {
                dgetrf_(&m, &n, A, &lda, ipiv, info);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                zgetrf_(&m, &n, A, &lda, ipiv, info);
            }
        }

        template <typename data_t>
        void trsm(const char *side, const char *uplo, const char *transa, const char *diag, const int m, const int n, const data_t alpha, const RP(data_t) A, const int lda, RP(data_t) B, const int ldb)
        {
            if ((m == 0) || (n == 0)) {
                return;
            }
            const bool no_trans = (transa[0] == 'N' || transa[0] == 'n');
            if (no_trans && ((omp_in_parallel() != 0 && openblas_get_num_threads() > 1) || (n == 1) || (m <= 16 && n <= 16))) {
                const bool left = (side[0] == 'L' || side[0] == 'l');
                const bool lower = (uplo[0] == 'L' || uplo[0] == 'l');
                const bool unit = (diag[0] == 'U' || diag[0] == 'u');
                if (alpha != data_t(1.0)) {
                    for (int j = 0; j < n; j++) {
                        RP(data_t) Bj = &B[(size_t)j * ldb];
                        for (int i = 0; i < m; i++) {
                            Bj[i] *= alpha;
                        }
                    }
                }
                if (left) {
                    if (lower) {
                        for (int j = 0; j < n; j++) {
                            RP(data_t) Bj = &B[(size_t)j * ldb];
                            for (int k = 0; k < m; k++) {
                                const data_t xk = unit ? Bj[k] : (Bj[k] /= A[(size_t)k * lda + k]);
                                if (xk != data_t(0.0)) {
                                    const data_t *Ak = &A[(size_t)k * lda];
                                    for (int i = k + 1; i < m; i++) {
                                        Bj[i] -= Ak[i] * xk;
                                    }
                                }
                            }
                        }
                    }
                    else {
                        for (int j = 0; j < n; j++) {
                            RP(data_t) Bj = &B[(size_t)j * ldb];
                            for (int k = m - 1; k >= 0; k--) {
                                const data_t xk = unit ? Bj[k] : (Bj[k] /= A[(size_t)k * lda + k]);
                                if (xk != data_t(0.0)) {
                                    const data_t *Ak = &A[(size_t)k * lda];
                                    for (int i = 0; i < k; i++) {
                                        Bj[i] -= Ak[i] * xk;
                                    }
                                }
                            }
                        }
                    }
                }
                else {
                    if (!lower) {
                        for (int k = 0; k < n; k++) {
                            RP(data_t) Bk = &B[(size_t)k * ldb];
                            if (!unit) {
                                const data_t inv_akk = data_t(1.0) / A[(size_t)k * lda + k];
                                for (int i = 0; i < m; i++) {
                                    Bk[i] *= inv_akk;
                                }
                            }
                            for (int j = k + 1; j < n; j++) {
                                const data_t akj = A[(size_t)j * lda + k];
                                if (akj != data_t(0.0)) {
                                    RP(data_t) Bj = &B[(size_t)j * ldb];
                                    for (int i = 0; i < m; i++) {
                                        Bj[i] -= akj * Bk[i];
                                    }
                                }
                            }
                        }
                    }
                    else {
                        for (int k = n - 1; k >= 0; k--) {
                            RP(data_t) Bk = &B[(size_t)k * ldb];
                            if (!unit) {
                                const data_t inv_akk = data_t(1.0) / A[(size_t)k * lda + k];
                                for (int i = 0; i < m; i++) {
                                    Bk[i] *= inv_akk;
                                }
                            }
                            for (int j = 0; j < k; j++) {
                                const data_t akj = A[(size_t)j * lda + k];
                                if (akj != data_t(0.0)) {
                                    RP(data_t) Bj = &B[(size_t)j * ldb];
                                    for (int i = 0; i < m; i++) {
                                        Bj[i] -= akj * Bk[i];
                                    }
                                }
                            }
                        }
                    }
                }
                return;
            }
            if constexpr (std::is_same_v<data_t, double>) {
                dtrsm_(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                ztrsm_(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb);
            }
        }

        template <typename data_t>
        void gemm(const char *transa, const char *transb, const int nrow_op_a, const int ncol_op_b, const int nrow_op_b, const data_t alpha, const data_t *a, const int lda, const data_t *b, const int ldb, const data_t beta, data_t *c, const int ldc)
        {
            if (nrow_op_a == 0 || ncol_op_b == 0) {
                return;
            }
            const bool ta_n = (transa[0] == 'N' || transa[0] == 'n');
            const bool tb_n = (transb[0] == 'N' || transb[0] == 'n');
            if ((ncol_op_b == 1) && tb_n) {
                const int m_mat = ta_n ? nrow_op_a : nrow_op_b;
                const int n_mat = ta_n ? nrow_op_b : nrow_op_a;
                gemv<data_t>(transa, m_mat, n_mat, alpha, a, lda, b, 1, beta, c, 1);
                return;
            }
            if (ta_n && tb_n && ((omp_in_parallel() != 0 && openblas_get_num_threads() > 1) || (std::max({ nrow_op_a, ncol_op_b, nrow_op_b }) <= 16))) {
                for (int j = 0; j < ncol_op_b; j++) {
                    RP(data_t) Cj = &c[(size_t)j * ldc];
                    if (beta == data_t(0.0)) {
                        for (int i = 0; i < nrow_op_a; i++) {
                            Cj[i] = data_t(0.0);
                        }
                    }
                    else if (beta != data_t(1.0)) {
                        for (int i = 0; i < nrow_op_a; i++) {
                            Cj[i] *= beta;
                        }
                    }
                    const data_t *Bj = &b[(size_t)j * ldb];
                    for (int l = 0; l < nrow_op_b; l++) {
                        const data_t blj = alpha * Bj[l];
                        if (blj != data_t(0.0)) {
                            const data_t *Al = &a[(size_t)l * lda];
                            for (int i = 0; i < nrow_op_a; i++) {
                                Cj[i] += blj * Al[i];
                            }
                        }
                    }
                }
                return;
            }
            if constexpr (std::is_same_v<data_t, double>) {
                dgemm_(transa, transb, &nrow_op_a, &ncol_op_b, &nrow_op_b, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                zgemm_(transa, transb, &nrow_op_a, &ncol_op_b, &nrow_op_b, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
            }
        }

        template <typename data_t>
        void ger(const int m, const int n, const data_t alpha, const data_t *x, const int incx, const data_t *y, const int incy, data_t *a, const int lda)
        {
            if constexpr (std::is_same_v<data_t, double>) {
                dger_(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                zger_(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
            }
        }

        template <typename data_t>
        void lacpy(const char *uplo, const int m, const int n, const data_t *a, const int lda, data_t *b, const int ldb)
        {
            if constexpr (std::is_same_v<data_t, double>) {
                dlacpy_(uplo, &m, &n, a, &lda, b, &ldb);
            }
            else if constexpr (std::is_same_v<data_t, std::complex<double>>) {
                zlacpy_(uplo, &m, &n, a, &lda, b, &ldb);
            }
        }

        template <typename data_t>
        void laswpc(const int n, RP(data_t) a, const int lda, const int k1, const int k2, const int *ipiv, const int)
        {
            int i;
            ptrdiff_t j;
            for (i = k1; i < k2; i++) {
                for (j = 0; j < n; j++) {
                    std::swap(a[i * lda + j], a[ipiv[i] * lda + j]);
                }
            }
        }

        template <typename data_t>
        void laswpr(const int n, RP(data_t) a, const int lda, const int k1, const int k2, const int *ipiv, const int)
        {
            int i;
            ptrdiff_t j;
            for (j = 0; j < n; j++) {
                for (i = k1; i < k2; i++) {
                    std::swap(a[j * lda + i], a[j * lda + ipiv[i]]);
                }
            }
        }

        template <typename data_t>
        inline typename TypeOfData<data_t>::type pivot_mag(const data_t &x)
        {
            if constexpr (is_complex<data_t>()) {
                return std::abs(x.real()) + std::abs(x.imag());
            }
            else {
                return std::abs(x);
            }
        }

        template <typename data_t>
        void lacomp(const ptrdiff_t n, const ptrdiff_t m, const RP(data_t) A, const ptrdiff_t ldA, ptrdiff_t *ipiv, ptrdiff_t *jpiv)
        {
            ptrdiff_t i, j, imax, jmax;
            typename TypeOfData<data_t>::type dmax, tmp;

            imax = 0;
            jmax = 0;
            dmax = 0;
            for (j = 0; j < m; j++) {
                for (i = 0; i < n; i++) {
                    tmp = pivot_mag(A[j * ldA + i]);
                    if (dmax < tmp) {
                        dmax = tmp;
                        imax = i;
                        jmax = j;
                    }
                }
            }
            *ipiv = imax;
            *jpiv = jmax;
        }

        template <typename data_t>
        void larook(const ptrdiff_t n, const ptrdiff_t m, const RP(data_t) A, const ptrdiff_t ldA, ptrdiff_t *ipiv, ptrdiff_t *jpiv)
        {
            bool col;
            typename TypeOfData<data_t>::type dmax, tmp, refmax;
            ptrdiff_t j, imax, jmax, itmp;

            imax = 0;
            jmax = 0;
            dmax = 0.0;

            col = true;
            while (true) {
                refmax = 0.0;
                itmp = 0;
                if (col) {
                    // get max and argmax for current column
                    for (j = 0; j < n; j++) {
                        tmp = pivot_mag(A[jmax * ldA + j]);
                        if (refmax < tmp) {
                            itmp = j;
                            refmax = tmp;
                        }
                    }
                    // if not bigger break
                    if (refmax <= dmax) {
                        if (dmax == 0.0) {
                            lacomp(n, m, A, ldA, ipiv, jpiv);
                            return;
                        }
                        break;
                    }
                    // else update row index
                    dmax = refmax;
                    imax = itmp;
                    col = false;
                }
                else {
                    // get max and argmax for current row
                    for (j = 0; j < m; j++) {
                        tmp = pivot_mag(A[j * ldA + imax]);
                        if (refmax < tmp) {
                            itmp = j;
                            refmax = tmp;
                        }
                    }
                    // if not bigger break
                    if (refmax <= dmax) {
                        if (dmax == 0.0) {
                            lacomp(n, m, A, ldA, ipiv, jpiv);
                            return;
                        }
                        break;
                    }
                    // else update col index
                    dmax = refmax;
                    jmax = itmp;
                    col = true;
                }
            }
            *ipiv = imax;
            *jpiv = jmax;
        }

        template <typename data_t>
        void geluf(const char *piv, const ptrdiff_t n, const ptrdiff_t m, RP(data_t) A, const ptrdiff_t ldA, int *ipiv, int *jpiv)
        {
            ptrdiff_t minnm, i, j, k, jmax, imax;
            data_t aii, aik;
            const bool use_complete_pivoting = *piv == 'C';

            minnm = std::min(n, m);

            for (i = 0; i < minnm; i++) {
                if (use_complete_pivoting) {
                    // complete pivoting
                    lacomp(n - i, m - i, &A[i * (ldA + 1)], ldA, &imax, &jmax);
                    imax += i;
                    jmax += i;
                }
                else {
                    larook(n - i, m - i, &A[i * (ldA + 1)], ldA, &imax, &jmax);
                    imax += i;
                    jmax += i;
                }
                assert(imax < n);
                assert(jmax < m);
                ipiv[i] = imax;
                jpiv[i] = jmax;
                if (imax != i) {
                    for (j = 0; j < m; j++) {
                        std::swap(A[j * ldA + i], A[j * ldA + imax]);
                    }
                }
                if (jmax != i) {
                    for (j = 0; j < n; j++) {
                        std::swap(A[i * ldA + j], A[jmax * ldA + j]);
                    }
                }

                aii = A[i * (ldA + 1)];
                if (aii == 0.0) {
                    continue;
                }

                for (j = i + 1; j < n; j++) {
                    A[i * ldA + j] /= aii;
                }
                if (i < (minnm - 1)) {
                    for (k = i + 1; k < m; k++) {
                        aik = A[k * ldA + i];
                        for (j = i + 1; j < n; j++) {
                            A[k * ldA + j] -= A[i * ldA + j] * aik;
                        }
                    }
                }
            }
        }

        template <typename data_t, const ptrdiff_t block_size = 32>
        void getrp3(const ptrdiff_t n, const ptrdiff_t m, RP(data_t) A, const ptrdiff_t ldA, int *ipiv, int *jpiv)
        {
            ptrdiff_t minnm, i, j, l, jmax, imax, ncols;
            data_t aii;

            minnm = std::min(n, m);

            for (l = 0; l < minnm; l += block_size) {
                ncols = std::min(block_size, m - l);

                for (i = l; i < l + ncols; i++) {
                    larook(n - i, l + ncols - i, &A[i * (ldA + 1)], ldA, &imax, &jmax);
                    imax += i;
                    jmax += i;

                    assert(imax < n);
                    assert(jmax < m);
                    ipiv[i] = imax;
                    jpiv[i] = jmax;

                    if (imax != i) {
                        // swap locally and do other swaps later
                        for (j = l; j < l + ncols; j++) {
                            std::swap(A[j * ldA + i], A[j * ldA + imax]);
                        }
                    }
                    if (jmax != i) {
                        for (j = 0; j < n; j++) {
                            std::swap(A[i * ldA + j], A[jmax * ldA + j]);
                        }
                    }

                    aii = A[i * (ldA + 1)];
                    if (aii == 0.0) {
                        continue;
                    }

                    for (j = i + 1; j < n; j++) {
                        A[i * ldA + j] /= aii;
                    }
                    if (i < (l + ncols - 1)) {
                        ger<data_t>(n - i - 1, l + ncols - i - 1, -1.0, &A[i * ldA + i + 1], 1, &A[(i + 1) * ldA + i], ldA, &A[(i + 1) * (ldA + 1)], ldA);
                    }
                }
                // swap rows before window
                laswpr(l, A, ldA, l, l + ncols, ipiv, -1);

                if ((l + ncols) == m) {
                    continue;
                }

                // swap rows after window
                laswpr(m - l - ncols, &A[(l + ncols) * ldA], ldA, l, l + ncols, ipiv, -1);

                // Lower triangular and Schur stuff
                trsm<data_t>("L", "L", "N", "U", ncols, m - ncols - l, 1.0, &A[l * (ldA + 1)], ldA, &A[(l + ncols) * ldA + l], ldA);
                gemm<data_t>("N", "N", n - l - ncols, m - l - ncols, ncols, -1.0, &A[l * ldA + l + ncols], ldA, &A[(l + ncols) * ldA + l], ldA, 1.0, &A[(l + ncols) * (ldA + 1)], ldA);
            }
        }
    } // namespace linalg

    template <typename data_t>
    struct BoundaryConditionsBlocks
    {
        data_t *BC0 = nullptr;
        data_t *BC1 = nullptr;
        data_t *BCp = nullptr;

        BoundaryConditionsBlocks() = default;

        ~BoundaryConditionsBlocks()
        {
            if (BC0) {
                free(BC0);
                BC0 = nullptr;
                BC1 = nullptr;
                BCp = nullptr;
            }
        }

        void makePeriodic(const ptrdiff_t node, const ptrdiff_t nparam)
        {
            ptrdiff_t i, j;
            // realloc to be correct size
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);

            // fill main blocks
            for (i = 0; i < node; i++) {
                for (j = 0; j < node; j++) {
                    BC0[i * node + j] = (i == j) ? +1.0 : 0.0;
                    BC1[i * node + j] = (i == j) ? -1.0 : 0.0;
                }
            }
            // fill parameter blockd
            for (i = 0; i < nparam; i++) {
                for (j = 0; j < node; j++) {
                    BCp[i * node + j] = 0.0;
                }
            }
        }

        /**
         * @brief Populate anti-periodic boundary condition blocks (y(0) + y(1) = 0)
         *        for spatial period-doubling (Floquet multiplier -1) systems.
         */
        void makeAntiPeriodic(const ptrdiff_t node, const ptrdiff_t nparam)
        {
            ptrdiff_t i, j;
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);

            for (i = 0; i < node; i++) {
                for (j = 0; j < node; j++) {
                    BC0[i * node + j] = (i == j) ? +1.0 : 0.0;
                    BC1[i * node + j] = (i == j) ? +1.0 : 0.0;
                }
            }
            for (i = 0; i < nparam; i++) {
                for (j = 0; j < node; j++) {
                    BCp[i * node + j] = 0.0;
                }
            }
        }

        void makePhaseShift(const double gamma, const ptrdiff_t node, const ptrdiff_t nparam, const double *y0)
        {
            static_assert(is_complex<data_t>(), "phase shift boundaries requires complex data");

            if (nparam > 1) {
                throw std::runtime_error("nparam should be 1. Not sure why it wouldn't when only varying gamma");
            }

            const double cs = std::cos(gamma);
            const double sn = std::sin(gamma);
            const data_t val1(cs, sn);
            const data_t val2(-sn, cs);

            ptrdiff_t i, j;
            // realloc to be correct size
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);

            // fill main blocks
            for (i = 0; i < node; i++) {
                for (j = 0; j < node; j++) {
                    BC0[i * node + j] = (i == j) ? val1 : 0.0;
                    BC1[i * node + j] = (i == j) ? -1.0 : 0.0;
                }
            }
            // fill parameter block
            for (i = 0; i < nparam; i++) {
                for (j = 0; j < node; j++) {
                    BCp[i * node + j] = (y0 != nullptr) ? (val2 * y0[j]) : data_t(0.0);
                }
            }
        }

        void makeZero(const ptrdiff_t node, const ptrdiff_t nparam)
        {
            // realloc to be correct size
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);
            memset(BC0, 0, node * (2 * node + nparam) * sizeof(data_t));
        }

        void makeProjection(const ptrdiff_t node, const ptrdiff_t nparam, const ptrdiff_t ns, const data_t *Qs, const data_t *Qu, const data_t *BCp_in)
        {
            const ptrdiff_t nu = node - ns;
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);
            memset(BC0, 0, node * (2 * node + nparam) * sizeof(data_t));

            for (ptrdiff_t c = 0; c < node; c++) {
                for (ptrdiff_t r = 0; r < ns; r++) {
                    BC0[c * node + r] = Qs[r * node + c];
                }
                for (ptrdiff_t r = 0; r < nu; r++) {
                    BC1[c * node + (ns + r)] = Qu[r * node + c];
                }
            }
            if ((nparam > 0) && (BCp_in != nullptr)) {
                memcpy(BCp, BCp_in, node * nparam * sizeof(data_t));
            }
        }

        /**
         * @brief Populate BC blocks for a standing-wave pulse with differential projection BCs
         *        and right-endpoint algebraic constraints g(y_n, p) = 0.
         *
         * Row layout (total node = ns + nu + nalg, where ns + nu = 2 * ndiff):
         *   - Rows [0 .. ns-1]:         BC0 acts on diff_indices via Qs^T; BC1 = 0
         *   - Rows [ns .. ns+nu-1]:     BC0 = 0; BC1 acts on diff_indices via Qu^T
         *   - Rows [ns+nu .. node-1]:   BC0 = 0; BC1 has dg/dy(y_n) rows; BCp has dg/dp(y_n) rows
         */
        void makeStandingProjection(const ptrdiff_t node, const ptrdiff_t nparam, const ptrdiff_t ns, const ptrdiff_t nu, const ptrdiff_t nalg, const int *diff_indices, const int *alg_indices, const data_t *Qs, const data_t *Qu, const data_t *J_yn_rowmajor, const data_t *P_yn_rowmajor, const data_t *BCp_proj)
        {
            const ptrdiff_t sub_dim = ns + nu;
            BC0 = (data_t *)realloc(BC0, node * (2 * node + nparam) * sizeof(data_t));
            BC1 = BC0 + (node * node);
            BCp = BC1 + (node * node);
            memset(BC0, 0, node * (2 * node + nparam) * sizeof(data_t));

            // Top ns rows: Qs^T * (y0_diff - yhat_diff) = 0
            for (ptrdiff_t d = 0; d < sub_dim; d++) {
                const ptrdiff_t col = (ptrdiff_t)diff_indices[d];
                for (ptrdiff_t r = 0; r < ns; r++) {
                    BC0[col * node + r] = Qs[r * sub_dim + d];
                }
                for (ptrdiff_t r = 0; r < nu; r++) {
                    BC1[col * node + (ns + r)] = Qu[r * sub_dim + d];
                }
            }

            // Bottom nalg rows: g_a(y_n, p) = 0
            for (ptrdiff_t a = 0; a < nalg; a++) {
                const ptrdiff_t alg_row = (ptrdiff_t)alg_indices[a];
                const ptrdiff_t dst_row = sub_dim + a;
                for (ptrdiff_t col = 0; col < node; col++) {
                    BC1[col * node + dst_row] = J_yn_rowmajor[alg_row * node + col];
                }
            }

            if (nparam > 0) {
                for (ptrdiff_t q = 0; q < nparam; q++) {
                    if (BCp_proj != nullptr) {
                        for (ptrdiff_t r = 0; r < sub_dim; r++) {
                            BCp[q * node + r] = BCp_proj[q * sub_dim + r];
                        }
                    }
                    if (P_yn_rowmajor != nullptr) {
                        for (ptrdiff_t a = 0; a < nalg; a++) {
                            const ptrdiff_t alg_row = (ptrdiff_t)alg_indices[a];
                            BCp[q * node + (sub_dim + a)] = P_yn_rowmajor[alg_row * nparam + q];
                        }
                    }
                }
            }
        }
    };

    namespace internal
    {
        using namespace TWIST::ColMat::linalg;

        template <typename data_t>
        ptrdiff_t memory_chunk_size(const ptrdiff_t bsize, const ptrdiff_t node, const ptrdiff_t nparam)
        {
            const ptrdiff_t nrows = bsize + nparam;
            const ptrdiff_t ncols = bsize + node + nparam;
            return (nrows * ncols) * sizeof(data_t) + 2 * bsize * sizeof(int);
        }

        template <typename data_t>
        struct TrailingBlock
        {
            data_t *AL;
            data_t *AR;
            data_t *C;
            ptrdiff_t ldA;
        };

        template <typename data_t>
        struct FinalBlock
        {
            ptrdiff_t m_node = 0;
            ptrdiff_t m_nparam = 0;
            data_t *m_final = nullptr;
            int *m_ipiv = nullptr;
            int *m_jpiv = nullptr;

            FinalBlock() = default;

            FinalBlock(const ptrdiff_t node, const ptrdiff_t nparam)
            {
                reserve(node, nparam);
            }

            void reserve(const ptrdiff_t node, const ptrdiff_t nparam)
            {
                const ptrdiff_t N = 2 * node + nparam;
                m_node = node;
                m_nparam = nparam;
                m_ipiv = (int *)realloc(m_ipiv, N * sizeof(int));
                m_jpiv = (int *)realloc(m_jpiv, N * sizeof(int));
                m_final = (data_t *)realloc(m_final, N * N * sizeof(data_t));
            }

            ~FinalBlock()
            {
                m_node = 0;
                m_nparam = 0;
                if (m_ipiv) {
                    free(m_ipiv);
                    m_ipiv = nullptr;
                }
                if (m_jpiv) {
                    free(m_jpiv);
                    m_jpiv = nullptr;
                }
                if (m_final) {
                    free(m_final);
                    m_final = nullptr;
                }
            }

            void update(const ptrdiff_t node, const ptrdiff_t nparam, const data_t *AL, const data_t *AR, const data_t *C, const BoundaryConditionsBlocks<data_t> *bc, const data_t *BL, const data_t *BR, const data_t *D)
            {
                // assuming ldA = 2 * node and ldB/D = nparam
                ptrdiff_t i, j;
                const ptrdiff_t N = 2 * node + nparam;
                const ptrdiff_t ldA = 2 * node;

                if ((m_node != node) || (m_nparam != nparam)) {
                    reserve(node, nparam);
                }

                for (i = 0; i < m_node; i++) {
                    for (j = 0; j < m_node; j++) {
                        // AL and AR
                        m_final[i * N + j] = AL[i * ldA + j];
                        m_final[(i + m_node) * N + j] = AR[i * ldA + j];

                        // BC0 and BC1
                        m_final[i * N + j + m_node] = bc->BC0[i * m_node + j];
                        m_final[(i + m_node) * N + j + m_node] = bc->BC1[i * m_node + j];
                    }
                    // BL and BR
                    for (j = 0; j < m_nparam; j++) {
                        m_final[i * N + j + ldA] = BL[i * m_nparam + j];
                        m_final[(i + m_node) * N + j + ldA] = BR[i * m_nparam + j];
                    }
                }
                // C and BCp
                for (i = 0; i < m_nparam; i++) {
                    for (j = 0; j < m_node; j++) {
                        m_final[(i + ldA) * N + j] = C[i * ldA + j];
                        m_final[(i + ldA) * N + j + m_node] = bc->BCp[i * m_node + j];
                    }
                }
                // D
                for (i = 0; i < m_nparam; i++) {
                    for (j = 0; j < m_nparam; j++) {
                        m_final[(N - m_nparam + i) * N + (N - m_nparam + j)] = D[i * m_nparam + j];
                    }
                }
            }

            void factor()
            {
                const int N = 2 * m_node + m_nparam;
                geluf("C", N, N, m_final, N, m_ipiv, m_jpiv);
            }

            void solve(const data_t *b, data_t *x)
            {
                const ptrdiff_t N = 2 * m_node + m_nparam;

                ptrdiff_t i;

                memcpy(x, b, N * sizeof(data_t));
                // row perm
                laswpr(1, x, N, 0, N, m_ipiv, 1);
                // solve lower
                trsm<data_t>("L", "L", "N", "U", N, 1, 1.0, m_final, N, x, N);
                // solve upper
                trsm<data_t>("L", "U", "N", "N", N, 1, 1.0, m_final, N, x, N);
                // col perm (apply jpiv swaps in reverse in-place)
                for (i = N - 1; i >= 0; i--) {
                    if (m_jpiv[i] != i) {
                        std::swap(x[i], x[m_jpiv[i]]);
                    }
                }
            }

            void solve(const data_t *b, data_t *x, const ptrdiff_t nrhs, const ptrdiff_t ldbx)
            {
                const ptrdiff_t N = 2 * m_node + m_nparam;

                ptrdiff_t i, j;

                lacpy("A", N, nrhs, b, ldbx, x, ldbx);
                // row perm
                laswpr(nrhs, x, N, 0, N, m_ipiv, 1);
                // solve lower
                trsm<data_t>("L", "L", "N", "U", N, nrhs, 1.0, m_final, N, x, ldbx);
                // solve upper
                trsm<data_t>("L", "U", "N", "N", N, nrhs, 1.0, m_final, N, x, ldbx);
                // col perm (apply jpiv swaps in reverse in-place)
                for (j = 0; j < nrhs; j++) {
                    data_t *xj = &x[j * ldbx];
                    for (i = N - 1; i >= 0; i--) {
                        if (m_jpiv[i] != i) {
                            std::swap(xj[i], xj[m_jpiv[i]]);
                        }
                    }
                }
            }

            /**
             * @brief Solve M^T x = b (real) or M^H x = b (complex) using existing complete-pivoted LU factors.
             */
            void solveTranspose(const data_t *b, data_t *x) const
            {
                const ptrdiff_t N = 2 * m_node + m_nparam;
                const char *trans_op = is_complex<data_t>() ? "C" : "T";
                ptrdiff_t i;

                memcpy(x, b, (size_t)N * sizeof(data_t));
                // Forward Q^T swaps (adjoint of reverse jpiv swaps)
                for (i = 0; i < N; i++) {
                    if (m_jpiv[i] != i) {
                        std::swap(x[i], x[m_jpiv[i]]);
                    }
                }
                // Solve U^H
                trsm<data_t>("L", "U", trans_op, "N", (int)N, 1, 1.0, m_final, (int)N, x, (int)N);
                // Solve L^H
                trsm<data_t>("L", "L", trans_op, "U", (int)N, 1, 1.0, m_final, (int)N, x, (int)N);
                // Reverse P^T swaps (adjoint of forward ipiv swaps)
                for (i = N - 1; i >= 0; i--) {
                    if (m_ipiv[i] != i) {
                        std::swap(x[i], x[m_ipiv[i]]);
                    }
                }
            }
        };

        struct Info
        {
            enum Flags
            {
                factored = 0,
                hasTrailing,
                hasChild
            };

            uint64_t m_mask = 0;

            Info() = default;

            void setFactored()
            {
                m_mask |= ((uint64_t)1 << Flags::factored);
            }

            void setHasTrailing()
            {
                m_mask |= ((uint64_t)1 << Flags::hasTrailing);
            }

            void setHasChild()
            {
                m_mask |= ((uint64_t)1 << Flags::hasChild);
            }

            void clearFactored()
            {
                m_mask &= ~((uint64_t)1 << Flags::factored);
            }

            void clearHasTrailing()
            {
                m_mask &= ~((uint64_t)1 << Flags::hasTrailing);
            }

            void clearHasChild()
            {
                m_mask &= ~((uint64_t)1 << Flags::hasChild);
            }

            void clearAll()
            {
                m_mask = 0;
            }

            bool getFactored() const
            {
                return m_mask & ((uint64_t)1 << Flags::factored);
            }

            bool getHasTrailing() const
            {
                return m_mask & ((uint64_t)1 << Flags::hasTrailing);
            }

            bool getHasChild() const
            {
                return m_mask & ((uint64_t)1 << Flags::hasChild);
            }
        };

        template <typename data_t>
        struct Partition
        {
            data_t *A = nullptr;
            data_t *B = nullptr;
            data_t *C = nullptr;
            data_t *D = nullptr;
            int *ipiv = nullptr;
            int *jpiv = nullptr;
            ptrdiff_t bsize = 0;
            ptrdiff_t node = 0;
            ptrdiff_t nparam = 0;

            // constructors and destructor
            Partition() = default;
            Partition(const Partition<data_t> &) = delete;

            ~Partition()
            {
                bsize = 0;
                node = 0;
                nparam = 0;
                if (A != nullptr) {
                    free(A);
                    A = nullptr;
                }
            }

            // move assignment
            Partition<data_t> &operator=(Partition<data_t> &&other)
            {
                A = other.A;
                other.A = nullptr;
                B = other.B;
                other.B = nullptr;
                C = other.C;
                other.C = nullptr;
                D = other.D;
                other.D = nullptr;
                ipiv = other.ipiv;
                other.ipiv = nullptr;
                jpiv = other.jpiv;
                other.jpiv = nullptr;
                bsize = other.bsize;
                node = other.node;
                nparam = other.nparam;

                return *this;
            }

            // [unsafe] copy assignment
            void fill(const Partition<data_t> &other)
            {
                // assumes that other.(node|nparam|bsize) is already the same
                memcpy(A, other.A, memory_chunk_size<data_t>(bsize, node, nparam));
            }

            // update method from collocator
            void update(func_t fjac, pjac_t pjac, const ptrdiff_t node, const ptrdiff_t ncol, const ptrdiff_t nparam, const double h, const double *Y, const double *p, const int *pmask, const data_t *prow, double *work)
            {
                TWIST_CXX_MARK_FUNCTION;
                // NOTE: h NEEDS TO BE PRESCALED BY DEFAULT SPATIAL PERIOD
                ptrdiff_t i, j, k, l, node2, bsize;
                double *jac_i;
                data_t *Aview;
                double scale, delta_ij, delta_kl;

                const _method_t &method = GL_methods[ncol];
                const double *A_rk = std::get<1>(method);
                const double *b_rk = std::get<2>(method);

                node2 = node * node;
                bsize = ldA();

                // set A, B, D to zero
                TWIST_MARK_BEGIN("empty partition");
                emptyPartition(ncol, node, nparam);
                TWIST_MARK_END("empty partition");

                // fill in A
                // step 1: evaluate jacobians and transpose
                TWIST_MARK_BEGIN("compute fjacs");
                for (i = 0; i < ncol; i++) {
                    fjac(&Y[i * node], p, &work[i * node2]);
                    // jacobians are in row major order and all of the
                    // fortran crap is in column major order
                    latrn(node, &work[i * node2], node);
                }
                TWIST_MARK_END("compute fjacs");
                // step 2: top blocks for quadrature conditions

                TWIST_MARK_BEGIN("fill in A");
                for (i = 0; i < ncol; i++) {
                    jac_i = &work[i * node2];
                    Aview = &A[(i + 1) * node * bsize];
                    scale = h * b_rk[i];
                    for (j = 0; j < node; j++) {
                        for (k = 0; k < node; k++) {
                            Aview[j * bsize + k] = scale * jac_i[j * node + k];
                        }
                    }
                }
                // step 3: fill in collocation portion
                for (i = 0; i < ncol; i++) {
                    jac_i = &work[i * node2];
                    for (j = 0; j < ncol; j++) {
                        delta_ij = (i == j) ? 1.0 : 0.0;
                        scale = h * A_rk[j * ncol + i];
                        Aview = &A[((i + 1) * node) * bsize + ((j + 1) * node)];
                        for (k = 0; k < node; k++) {
                            for (l = 0; l < node; l++) {
                                delta_kl = (k == l) ? 1.0 : 0.0;
                                Aview[k * bsize + l] = scale * jac_i[k * node + l] - delta_ij * delta_kl;
                            }
                        }
                    }
                }
                // step 4: fill in I's and -I
                for (i = 0; i < node; i++) {
                    for (j = 0; j < (ncol + 1); j++) {
                        A[i * bsize + (j * node + i)] = 1.0;
                    }
                }
                for (i = 0; i < node; i++) {
                    A[(i + bsize) * bsize + i] = -1.0;
                }
                TWIST_MARK_END("fill in A");

                // fill in C and B only when nparam > 0
                if (nparam > 0) {
                    const ptrdiff_t pjac_stride = node * std::max<ptrdiff_t>(node, nparam);
                    // evaluate parameter jacobians first and transpose them
                    TWIST_MARK_BEGIN("compute pjac");
                    for (i = 0; i < ncol; i++) {
                        pjac(&Y[i * node], p, pmask, nparam, &work[i * pjac_stride]);
                    }
                    TWIST_MARK_END("compute pjac");

                    // dFk/dc = 2T hk sum(c_b[i] fc(yk[i]))
                    TWIST_MARK_BEGIN("fill in C and B");
                    for (i = 0; i < ncol; i++) {
                        scale = h * b_rk[i];
                        jac_i = &work[i * pjac_stride];
                        for (k = 0; k < nparam; k++) {
                            for (l = 0; l < node; l++) {
                                C[k * bsize + l] += scale * jac_i[l * nparam + k];
                            }
                        }
                    }

                    for (j = 0; j < ncol; j++) {
                        Aview = &C[(j + 1) * node];
                        // dHki/dc = 2T hk sum(a_ij fc(yk[j]))
                        for (i = 0; i < ncol; i++) {
                            scale = h * A_rk[j * ncol + i];
                            jac_i = &work[i * pjac_stride];
                            for (k = 0; k < nparam; k++) {
                                for (l = 0; l < node; l++) {
                                    Aview[k * bsize + l] += scale * jac_i[l * nparam + k];
                                }
                            }
                        }
                    }

                    // fill in B
                    if (prow != nullptr) {
                        std::copy(prow, &prow[ncol * nparam * node], &B[node * nparam]);
                    }
                    TWIST_MARK_END("fill in C and B");
                }
            }

            /**
             * @brief Assemble one interval partition for the standing-wave Index-1 DAE.
             *
             * Differential rows (!alg_mask[r]) use standard Gauss-Legendre collocation;
             * algebraic rows (alg_mask[r]) enforce g_r(y_k, p) = 0 in the top row and
             * g_r(Y_{k,i}, p) = 0 in each stage row i.
             */
            void updateStandingWave(const TWIST::StandingWaveContext &sw, const ptrdiff_t ncol, const ptrdiff_t nparam, const double h, const double *y_node, const double *Y_stages, const double *p, const int *pmask, const double *prow, double *work)
            {
                TWIST_CXX_MARK_FUNCTION;
                const ptrdiff_t m = (ptrdiff_t)sw.node;
                const ptrdiff_t node2 = m * m;
                const uint8_t *alg_mask = sw.alg_mask;
                const _method_t &method = GL_methods[ncol];
                const double *A_rk = std::get<1>(method);
                const double *b_rk = std::get<2>(method);

                emptyPartition(ncol, m, nparam);
                const ptrdiff_t ld = ldA();

                // Evaluate stage Jacobians in work[0 .. ncol-1], and node Jacobian in work[ncol]
                for (ptrdiff_t i = 0; i < ncol; i++) {
                    sw.evalFjac(&Y_stages[i * m], p, &work[i * node2]);
                }
                double *jac_node = &work[ncol * node2];
                if (sw.nalg > 0) {
                    sw.evalFjac(y_node, p, jac_node);
                }

                // Fill A (column-major, ld x (ld + m))
                for (ptrdiff_t r = 0; r < m; r++) {
                    if (!alg_mask[r]) {
                        // Differential row r: standard GL collocation
                        for (ptrdiff_t j = 0; j < (ncol + 1); j++) {
                            A[r * ld + (j * m + r)] = 1.0;
                        }
                        A[(r + ld) * ld + r] = -1.0;

                        for (ptrdiff_t i = 0; i < ncol; i++) {
                            const double *jac_i_row = &work[i * node2 + r * m];
                            const double scale_b = h * b_rk[i];
                            for (ptrdiff_t c = 0; c < m; c++) {
                                A[((i + 1) * m + c) * ld + r] = scale_b * jac_i_row[c];
                            }
                            for (ptrdiff_t j = 0; j < ncol; j++) {
                                const double scale_a = h * A_rk[j * ncol + i];
                                const ptrdiff_t row_j = (j + 1) * m + r;
                                for (ptrdiff_t c = 0; c < m; c++) {
                                    const double delta = ((i == j) && (r == c)) ? 1.0 : 0.0;
                                    A[((i + 1) * m + c) * ld + row_j] = scale_a * jac_i_row[c] - delta;
                                }
                            }
                        }
                    }
                    else {
                        // Algebraic row r: F_{k,r} = g_r(y_k, p), H_{k,i,r} = g_r(Y_{k,i}, p)
                        const double *jac_n_row = &jac_node[r * m];
                        for (ptrdiff_t c = 0; c < m; c++) {
                            A[c * ld + r] = jac_n_row[c];
                        }
                        for (ptrdiff_t i = 0; i < ncol; i++) {
                            const double *jac_i_row = &work[i * node2 + r * m];
                            const ptrdiff_t row_i = (i + 1) * m + r;
                            for (ptrdiff_t c = 0; c < m; c++) {
                                A[((i + 1) * m + c) * ld + row_i] = jac_i_row[c];
                            }
                        }
                    }
                }

                // Fill C and B when nparam > 0
                if (nparam > 0) {
                    const ptrdiff_t pjac_stride = m * std::max<ptrdiff_t>(m, nparam);
                    for (ptrdiff_t i = 0; i < ncol; i++) {
                        sw.evalPjac(&Y_stages[i * m], p, pmask, (int)nparam, &work[i * pjac_stride]);
                    }
                    double *pjac_node = &work[ncol * pjac_stride];
                    if (sw.nalg > 0) {
                        sw.evalPjac(y_node, p, pmask, (int)nparam, pjac_node);
                    }

                    for (ptrdiff_t r = 0; r < m; r++) {
                        if (!alg_mask[r]) {
                            for (ptrdiff_t i = 0; i < ncol; i++) {
                                const double *pjac_i_row = &work[i * pjac_stride + r * nparam];
                                const double scale_b = h * b_rk[i];
                                for (ptrdiff_t q = 0; q < nparam; q++) {
                                    C[q * ld + r] += scale_b * pjac_i_row[q];
                                }
                                for (ptrdiff_t j = 0; j < ncol; j++) {
                                    const double scale_a = h * A_rk[j * ncol + i];
                                    const ptrdiff_t row_j = (j + 1) * m + r;
                                    for (ptrdiff_t q = 0; q < nparam; q++) {
                                        C[q * ld + row_j] += scale_a * pjac_i_row[q];
                                    }
                                }
                            }
                        }
                        else {
                            const double *pjac_n_row = &pjac_node[r * nparam];
                            for (ptrdiff_t q = 0; q < nparam; q++) {
                                C[q * ld + r] = pjac_n_row[q];
                            }
                            for (ptrdiff_t i = 0; i < ncol; i++) {
                                const double *pjac_i_row = &work[i * pjac_stride + r * nparam];
                                const ptrdiff_t row_i = (i + 1) * m + r;
                                for (ptrdiff_t q = 0; q < nparam; q++) {
                                    C[q * ld + row_i] = pjac_i_row[q];
                                }
                            }
                        }
                    }

                    std::copy(prow, &prow[ncol * nparam * m], &B[m * nparam]);
                }
            }

            void updateFromFjacs(const double *fjacs_rowmajor, const ptrdiff_t node, const ptrdiff_t ncol, const double h)
            {
                ptrdiff_t i, j, k, l;
                const ptrdiff_t node2 = node * node;
                const _method_t &method = GL_methods[ncol];
                const double *A_rk = std::get<1>(method);
                const double *b_rk = std::get<2>(method);

                emptyPartition(ncol, node, 0);

                for (i = 0; i < ncol; i++) {
                    const double *jac_i = &fjacs_rowmajor[i * node2];
                    data_t *Aview = &A[(i + 1) * node * bsize];
                    const double scale = h * b_rk[i];
                    for (j = 0; j < node; j++) {
                        for (k = 0; k < node; k++) {
                            Aview[j * bsize + k] = scale * jac_i[k * node + j];
                        }
                    }
                }
                for (i = 0; i < ncol; i++) {
                    const double *jac_i = &fjacs_rowmajor[i * node2];
                    for (j = 0; j < ncol; j++) {
                        const double delta_ij = (i == j) ? 1.0 : 0.0;
                        const double scale = h * A_rk[j * ncol + i];
                        data_t *Aview = &A[((i + 1) * node) * bsize + ((j + 1) * node)];
                        for (k = 0; k < node; k++) {
                            for (l = 0; l < node; l++) {
                                const double delta_kl = (k == l) ? 1.0 : 0.0;
                                Aview[k * bsize + l] = scale * jac_i[l * node + k] - delta_ij * delta_kl;
                            }
                        }
                    }
                }
                for (i = 0; i < node; i++) {
                    for (j = 0; j < (ncol + 1); j++) {
                        A[i * bsize + (j * node + i)] = 1.0;
                    }
                }
                for (i = 0; i < node; i++) {
                    A[(i + bsize) * bsize + i] = -1.0;
                }
            }

            // update routines from parents
            void update(const Partition<data_t> *partition1, const Partition<data_t> *partition2, const data_t *prow)
            {
                // zero out A, D, and B
                memset(A, 0, memory_chunk_size<data_t>(bsize, node, nparam));

                // copy first two A's
                lacpy<data_t>("A", node, node, partition1->ALs(), partition1->ldA(), A, ldA());
                lacpy<data_t>("A", node, node, partition1->ARs(), partition1->ldA(), &A[node * ldA()], ldA());

                // copy second two A's
                lacpy<data_t>("A", node, node, partition2->ALs(), partition1->ldA(), &A[node * (ldA() + 1)], ldA());
                lacpy<data_t>("A", node, node, partition2->ARs(), partition1->ldA(), &A[ldA() * ldA() + node], ldA());

                if (nparam > 0) {
                    // copy C's
                    lacpy<data_t>("A", node, nparam, partition1->Cs(), partition1->ldA(), C, ldA());
                    lacpy<data_t>("A", node, nparam, partition2->Cs(), partition1->ldA(), &C[node], ldA());

                    // copy B
                    lacpy<data_t>("A", nparam, node, prow, nparam, &B[node * nparam], nparam);
                }
            }

            void update(const Partition<data_t> *partition1, const TrailingBlock<data_t> *trailing, const data_t *prow)
            {
                // zero out A, D, and B
                memset(A, 0, memory_chunk_size<data_t>(bsize, node, nparam));

                // copy first two A's
                lacpy<data_t>("A", node, node, partition1->ALs(), partition1->ldA(), A, ldA());
                lacpy<data_t>("A", node, node, partition1->ARs(), partition1->ldA(), &A[node * ldA()], ldA());

                // copy second two A's
                lacpy<data_t>("A", node, node, trailing->AL, trailing->ldA, &A[node * (ldA() + 1)], ldA());
                lacpy<data_t>("A", node, node, trailing->AR, trailing->ldA, &A[ldA() * ldA() + node], ldA());

                if (nparam > 0) {
                    // copy C's
                    lacpy<data_t>("A", node, nparam, partition1->Cs(), partition1->ldA(), C, ldA());
                    lacpy<data_t>("A", node, nparam, trailing->C, trailing->ldA, &C[node], ldA());

                    // copy B
                    lacpy<data_t>("A", nparam, node, prow, nparam, &B[node * nparam], nparam);
                }
            }

            // for debugging
            void display() const
            {
                ptrdiff_t i, j;
                std::vector<data_t> tmp;

                for (i = 0; i < bsize; i++) {
                    tmp.clear();
                    for (j = 0; j < (bsize + node); j++) {
                        tmp.emplace_back(A[j * bsize + i]);
                    }
                    fmt::print("[{: .3e}] | ", fmt::join(tmp, " "));
                    tmp.clear();
                    for (j = 0; j < nparam; j++) {
                        tmp.emplace_back(C[j * bsize + i]);
                    }
                    fmt::println("[{: .3e}]", fmt::join(tmp, " "));
                }
                puts("");

                for (i = 0; i < nparam; i++) {
                    tmp.clear();
                    for (j = 0; j < (bsize + node); j++) {
                        tmp.emplace_back(B[j * nparam + i]);
                    }
                    fmt::print("[{: .3e}] | ", fmt::join(tmp, " "));
                    tmp.clear();
                    for (j = 0; j < nparam; j++) {
                        tmp.emplace_back(D[j * nparam + i]);
                    }
                    fmt::println("[{: .3e}]", fmt::join(tmp, " "));
                }
                puts("");
            }

            // realloc and zero
            void emptyPartition(const ptrdiff_t new_ncol, const ptrdiff_t new_node, const ptrdiff_t new_nparam)
            {
                ptrdiff_t total_bytes, bsize_new;
                void *buffer;

                bsize_new = new_node * (new_ncol + 1);
                if ((bsize_new == bsize) && (new_node == node) && (new_nparam == nparam)) {
                    total_bytes = memory_chunk_size<data_t>(bsize, node, nparam);
                    memset(A, 0, total_bytes);
                    return;
                }

                node = new_node;
                nparam = new_nparam;
                bsize = bsize_new;

                total_bytes = memory_chunk_size<data_t>(bsize, node, nparam);
                buffer = realloc(A, total_bytes);
                memset(buffer, 0, total_bytes);

                A = (data_t *)buffer;
                B = &A[bsize * (bsize + node)];
                C = &B[nparam * (bsize + node)];
                D = &C[bsize * nparam];
                ipiv = (int *)(&D[nparam * nparam]);
                jpiv = &ipiv[bsize];
            }

            // factor method(s)
            void condense()
            {
                TWIST_CXX_MARK_FUNCTION;
                assert(bsize != 0);
                // display();
                data_t *LU = &A[bsize * node];

                // factor window pivot window
                TWIST_MARK_BEGIN("condense (LU)");
                // geluf((bsize == (2 * node) ? "C" : "R"), bsize, bsize - node, LU, bsize, ipiv, jpiv);
                if (bsize == (2 * node)) {
                    geluf("C", bsize, bsize - node, LU, bsize, ipiv, jpiv);
                }
                else {
                    getrp3(bsize, bsize - node, LU, bsize, ipiv, jpiv);
                }
                TWIST_MARK_END("condense (LU)");
                // dgeluf("C", bsize, bsize - node, LU, bsize, ipiv, jpiv);

                TWIST_MARK_BEGIN("condense (swaps)");
                // apply permutations
                laswpr(node, A, bsize, 0, bsize - node, ipiv, 1);
                laswpr(node, &A[bsize * bsize], bsize, 0, bsize - node, ipiv, 1);
                if (nparam > 0) {
                    laswpr(nparam, C, bsize, 0, bsize - node, ipiv, 1);
                    laswpc(nparam, &B[node * nparam], nparam, 0, bsize - node, jpiv, 1);
                }
                TWIST_MARK_END("condense (swaps)");

                TWIST_MARK_BEGIN("condense blas ops");
                // apply operations to A (left)
                trsm<data_t>("L", "L", "N", "U", bsize - node, node, 1.0, LU, bsize, A, bsize);
                gemm<data_t>("N", "N", node, node, bsize - node, -1.0, &LU[bsize - node], bsize, A, bsize, 1.0, &A[bsize - node], bsize);
                // apply operations to A (right)
                trsm<data_t>("L", "L", "N", "U", bsize - node, node, 1.0, LU, bsize, &A[bsize * bsize], bsize);
                gemm<data_t>("N", "N", node, node, bsize - node, -1.0, &LU[bsize - node], bsize, &A[bsize * bsize], bsize, 1.0, &A[bsize * bsize + (bsize - node)], bsize);
                if (nparam > 0) {
                    // apply operations to C
                    trsm<data_t>("L", "L", "N", "U", bsize - node, nparam, 1.0, LU, bsize, C, bsize);
                    gemm<data_t>("N", "N", node, nparam, bsize - node, -1.0, &LU[bsize - node], bsize, C, bsize, 1.0, &C[bsize - node], bsize);
                    // factor B
                    trsm<data_t>("R", "U", "N", "N", nparam, bsize - node, 1.0, LU, bsize, &B[node * nparam], nparam);

                    // D, V, and W are shared between partitions
                    // so the condense method assumes it to be zero
                    // so that after condensation is done, the first
                    // subsystem can be formed by adding them all up

                    // factor D
                    gemm<data_t>("N", "N", nparam, nparam, bsize - node, -1.0, &B[node * nparam], nparam, C, bsize, 0.0, D, nparam);
                    // factor left of B (V)
                    gemm<data_t>("N", "N", nparam, node, bsize - node, -1.0, &B[node * nparam], nparam, A, bsize, 0.0, B, nparam);
                    // factor right of B (W)
                    gemm<data_t>("N", "N", nparam, node, bsize - node, -1.0, &B[node * nparam], nparam, &A[bsize * bsize], bsize, 0.0, &B[bsize * nparam], nparam);
                }
                TWIST_MARK_END("condense blas ops");
            }

            // solve method(s)
            void condenseVector(RP(data_t) x, const ptrdiff_t nx, const ptrdiff_t partition_num) const
            {
                const data_t *LU = &A[bsize * node];

                data_t *Fx = &x[partition_num * bsize];
                data_t *Fd = &x[nx - nparam];

                // permute
                laswpr(1, Fx, nx, 0, bsize - node, ipiv, 1);
                // elimitate square
                trsm<data_t>("L", "L", "N", "U", bsize - node, 1, 1.0, LU, bsize, Fx, nx);
                // eliminate remaining block
                gemm<data_t>("N", "N", node, 1, bsize - node, -1.0, &LU[bsize - node], bsize, Fx, nx, 1.0, &Fx[bsize - node], nx);
                if (nparam > 0) {
                    // eliminate last nparam rows
                    gemm<data_t>("N", "N", nparam, 1, bsize - node, -1.0, &B[node * nparam], nparam, Fx, nx, 1.0, Fd, nx);
                }
            }

            void condenseVector(const ptrdiff_t nrhs, RP(data_t) x, const ptrdiff_t nx, const ptrdiff_t partition_num) const
            {
                const data_t *LU = &A[bsize * node];

                data_t *Fx = &x[partition_num * bsize];
                data_t *Fd = &x[nx - nparam];

                // permute
                laswpr(nrhs, Fx, nx, 0, bsize - node, ipiv, 1);
                // elimitate square
                trsm<data_t>("L", "L", "N", "U", bsize - node, nrhs, 1.0, LU, bsize, Fx, nx);
                // eliminate remaining block
                gemm<data_t>("N", "N", node, nrhs, bsize - node, -1.0, &LU[bsize - node], bsize, Fx, nx, 1.0, &Fx[bsize - node], nx);
                if (nparam > 0) {
                    // eliminate last nparam rows
                    gemm<data_t>("N", "N", nparam, nrhs, bsize - node, -1.0, &B[node * nparam], nparam, Fx, nx, 1.0, Fd, nx);
                }
            }

            void backsubstitute(RP(data_t) x, RP(data_t) y, const ptrdiff_t nx, const ptrdiff_t partition_num) const
            {
                ptrdiff_t i;
                const data_t *LU = &A[bsize * node];
                const ptrdiff_t len = bsize - node;

                data_t *R = &y[partition_num * bsize];
                data_t *x_l = &x[partition_num * bsize];
                data_t *x_c = x_l + node;
                data_t *x_r = x_l + bsize;
                data_t *K = &x[nx - nparam];

                gemv<data_t>("N", len, node, -1.0, A, bsize, x_l, 1, 1.0, R, 1);
                gemv<data_t>("N", len, node, -1.0, &A[bsize * bsize], bsize, x_r, 1, 1.0, R, 1);
                if (nparam > 0) {
                    gemv<data_t>("N", len, nparam, -1.0, C, bsize, K, 1, 1.0, R, 1);
                }
                memcpy(x_c, R, len * sizeof(data_t));
                trsm<data_t>("L", "U", "N", "N", len, 1, 1.0, LU, bsize, x_c, nx);

                for (i = len - 1; i >= 0; i--) {
                    if (jpiv[i] != i) {
                        std::swap(x_c[i], x_c[jpiv[i]]);
                    }
                }
            }

            void backsubstitute(const ptrdiff_t nrhs, RP(data_t) x, RP(data_t) y, const ptrdiff_t nx, const ptrdiff_t partition_num) const
            {
                ptrdiff_t i, j;
                const data_t *LU = &A[bsize * node];
                const ptrdiff_t len = bsize - node;

                data_t *R = &y[partition_num * bsize];
                data_t *x_l = &x[partition_num * bsize];
                data_t *x_c = x_l + node;
                data_t *x_r = x_l + bsize;
                data_t *K = &x[nx - nparam];

                TWIST::ColMat::linalg::gemm<data_t>("N", "N", len, nrhs, node, -1.0, A, bsize, x_l, nx, 1.0, R, nx);
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", len, nrhs, node, -1.0, &A[bsize * bsize], bsize, x_r, nx, 1.0, R, nx);
                if (nparam > 0) {
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", len, nrhs, nparam, -1.0, C, bsize, K, nx, 1.0, R, nx);
                }
                lacpy("A", len, nrhs, R, nx, x_c, nx);
                trsm<data_t>("L", "U", "N", "N", len, nrhs, 1.0, LU, bsize, x_c, nx);

                for (j = 0; j < nrhs; j++) {
                    data_t *x_cj = &x_c[j * nx];
                    for (i = len - 1; i >= 0; i--) {
                        if (jpiv[i] != i) {
                            std::swap(x_cj[i], x_cj[jpiv[i]]);
                        }
                    }
                }
            }

            /**
             * @brief Adjoint of backsubstitute (applies U^{-T} / U^{-H} for one partition).
             *
             * Computes z_i = U_11^{-H} Q_i^T b_c, stores z_i into y_adj[partition_num * bsize .. +len],
             * and subtracts A_L^H z_i, A_R^H z_i, and C^H z_i from the reduced RHS v_adj.
             */
            void condenseTranspose(const data_t *b, RP(data_t) y_adj, RP(data_t) v_adj, const ptrdiff_t Ns, const ptrdiff_t partition_num) const
            {
                const data_t *LU = &A[bsize * node];
                const ptrdiff_t len = bsize - node;
                const char *trans_op = is_complex<data_t>() ? "C" : "T";

                const data_t *b_c = &b[partition_num * bsize + node];
                data_t *z_i = &y_adj[partition_num * bsize];
                memcpy(z_i, b_c, (size_t)len * sizeof(data_t));

                // Apply Q_i^T (forward jpiv swaps)
                for (ptrdiff_t k = 0; k < len; k++) {
                    if (jpiv[k] != k) {
                        std::swap(z_i[k], z_i[jpiv[k]]);
                    }
                }
                // Solve U_11^H z_i = Q_i^T b_c
                trsm<data_t>("L", "U", trans_op, "N", (int)len, 1, 1.0, LU, (int)bsize, z_i, (int)len);

                // Accumulate into reduced RHS v_adj
                gemv<data_t>(trans_op, (int)len, (int)node, -1.0, A, (int)bsize, z_i, 1, 1.0, &v_adj[partition_num * node], 1);
                gemv<data_t>(trans_op, (int)len, (int)node, -1.0, &A[bsize * bsize], (int)bsize, z_i, 1, 1.0, &v_adj[(partition_num + 1) * node], 1);
                if (nparam > 0) {
                    gemv<data_t>(trans_op, (int)len, (int)nparam, -1.0, C, (int)bsize, z_i, 1, 1.0, &v_adj[Ns - nparam], 1);
                }
            }

            /**
             * @brief Adjoint of condenseVector (applies L^{-T} / L^{-H} for one partition).
             */
            void backsubstituteTranspose(RP(data_t) x, const data_t *y_adj, const data_t *w_adj, const ptrdiff_t Ns, const ptrdiff_t partition_num) const
            {
                const data_t *LU = &A[bsize * node];
                const ptrdiff_t len = bsize - node;
                const char *trans_op = is_complex<data_t>() ? "C" : "T";

                data_t *Fx = &x[partition_num * bsize];
                data_t *x_bot = &Fx[len];
                memcpy(Fx, &y_adj[partition_num * bsize], (size_t)len * sizeof(data_t));
                memcpy(x_bot, &w_adj[partition_num * node], (size_t)node * sizeof(data_t));

                gemv<data_t>(trans_op, (int)node, (int)len, -1.0, &LU[len], (int)bsize, x_bot, 1, 1.0, Fx, 1);
                if (nparam > 0) {
                    gemv<data_t>(trans_op, (int)nparam, (int)len, -1.0, &B[node * nparam], (int)nparam, &w_adj[Ns - nparam], 1, 1.0, Fx, 1);
                }
                trsm<data_t>("L", "L", trans_op, "U", (int)len, 1, 1.0, LU, (int)bsize, Fx, (int)len);

                // Apply P_i^T (reverse ipiv swaps)
                for (ptrdiff_t k = len - 1; k >= 0; k--) {
                    if (ipiv[k] != k) {
                        std::swap(Fx[k], Fx[ipiv[k]]);
                    }
                }
            }

            // method for views
            ptrdiff_t ldA() const
            {
                return bsize;
            }

            data_t *ALs() const
            {
                return &A[bsize - node];
            }

            data_t *ARs() const
            {
                return &A[bsize * bsize + bsize - node];
            }

            data_t *Cs() const
            {
                return &C[bsize - node];
            }
        };

        template <typename data_t>
        struct CollocationMatrix;

        template <typename data_t>
        struct SubsystemMatrix
        {
            Partition<data_t> *m_partitions = nullptr;
            ptrdiff_t m_nblocks = 0;
            ptrdiff_t m_cap = 0;
            ptrdiff_t m_node = 0;
            ptrdiff_t m_nparam = 0;
            ptrdiff_t m_ngrid = 0;
            BoundaryConditionsBlocks<data_t> *m_bc;
            data_t *m_prows = nullptr;
            data_t *m_D = nullptr;
            data_t *m_work = nullptr;
            ptrdiff_t m_work_cap = 0;
            SubsystemMatrix<data_t> *m_child = nullptr;
            FinalBlock<data_t> *m_final = nullptr;
            TrailingBlock<data_t> *m_trailing = nullptr;
            // bool m_factored = false;
            Info m_info;

            SubsystemMatrix() = default;

            ~SubsystemMatrix()
            {
                if (m_partitions) {
                    for (ptrdiff_t i = 0; i < m_cap; i++) {
                        (m_partitions + i)->~Partition();
                    }
                    free(m_partitions);
                    m_partitions = nullptr;
                }
                if (m_prows) {
                    free(m_prows);
                    m_prows = nullptr;
                }
                if (m_D) {
                    free(m_D);
                    m_D = nullptr;
                }
                if (m_work) {
                    free(m_work);
                    m_work = nullptr;
                    m_work_cap = 0;
                }
                if (m_child) {
                    delete m_child;
                    m_child = nullptr;
                }
                if (m_final) {
                    delete m_final;
                    m_final = nullptr;
                }
                if (m_trailing) {
                    free(m_trailing);
                    m_trailing = nullptr;
                }
                m_nblocks = 0;
                m_cap = 0;
                m_node = 0;
                m_nparam = 0;
                m_ngrid = 0;
                m_info.clearAll();
            }

            // need constructors from parent ColMat and Subsystem types
            void update(const CollocationMatrix<data_t> *parent)
            {
                ptrdiff_t i;
                const data_t *parent_prows = parent->m_prows;
                const ptrdiff_t parent_stride = parent->m_partitions->ldA();

                // make sure memory has been allocated
                reserve(parent);

                // start copying everything
                if (m_nparam > 0) {
                    // copy prows
                    // collocation matrix prows has everything so the
                    // stride will be nparam * node * (ncol + 1)
                    for (i = 0; i < m_ngrid; i++) {
                        memcpy(&m_prows[i * m_node * m_nparam], &parent_prows[i * m_nparam * parent_stride], m_node * m_nparam * sizeof(data_t));
                    }

                    // copy D
                    memcpy(m_D, parent->m_D, (m_nparam * m_nparam) * sizeof(data_t));
                }

                // fill in blocks
                for (i = 0; i < m_nblocks; i++) {
                    Partition<data_t> *b1 = parent->m_partitions + (2 * i + 0);
                    Partition<data_t> *b2 = parent->m_partitions + (2 * i + 1);
                    Partition<data_t> *partition = m_partitions + i;

                    partition->update(b1, b2, m_nparam > 0 ? &m_prows[(2 * i + 1) * m_nparam * m_node] : nullptr);
                }

                m_bc = parent->m_bc;
                m_info.clearFactored();
                // NOTE: trailing already handled in reserve
            }

            void update(const SubsystemMatrix<data_t> *parent)
            {
                ptrdiff_t i, j;
                const data_t *parent_prows = parent->m_prows;

                // make sure memory has been allocated
                reserve(parent);

                // start copying everything
                if (m_nparam > 0) {
                    // copy prows
                    for (j = 0, i = 0; i < parent->m_ngrid; i += 2, j++) {
                        memcpy(&m_prows[j * m_node * m_nparam], &parent_prows[(2 * j + 0) * m_nparam * m_node], m_node * m_nparam * sizeof(data_t));
                    }
                    if ((2 * parent->m_nblocks + parent->hasTrailing()) & 1) {
                        memcpy(&m_prows[(m_ngrid - 1) * m_node * m_nparam], &parent_prows[(parent->m_ngrid - 1) * m_node * m_nparam], m_node * m_nparam * sizeof(data_t));
                    }

                    // copy D
                    memcpy(m_D, parent->m_D, m_nparam * m_nparam * sizeof(data_t));
                }

                // update blocks
                for (i = 0; i < (m_nblocks - (parent->hasTrailing() && !hasTrailing())); i++) {
                    Partition<data_t> *partition = &m_partitions[i];
                    Partition<data_t> *partition1 = &parent->m_partitions[2 * i + 0];
                    Partition<data_t> *partition2 = &parent->m_partitions[2 * i + 1];

                    partition->update(partition1, partition2, m_nparam > 0 ? &m_prows[(2 * i + 1) * m_node * m_nparam] : nullptr);
                }

                if (hasTrailing() && parent->hasTrailing()) {
                    // just copy the reference since trailing blocks don't
                    // allocate or free memory
                    if (m_trailing == nullptr) {
                        m_trailing = (TrailingBlock<data_t> *)malloc(sizeof(TrailingBlock<data_t>));
                    }
                    m_trailing->AL = parent->m_trailing->AL;
                    m_trailing->AR = parent->m_trailing->AR;
                    m_trailing->C = parent->m_trailing->C;
                    m_trailing->ldA = parent->m_trailing->ldA;
                    m_info.setHasTrailing();
                }
                else if (hasTrailing()) {
                    // extract trailing block from last parent block
                    // NOTE: this is already handled in reserve
                    // so do nothing
                }
                else if (parent->hasTrailing()) {
                    // make last block from parents last block and trailing
                    i = m_nblocks - 1;
                    Partition<data_t> *partition = &m_partitions[i];
                    Partition<data_t> *partition1 = &parent->m_partitions[2 * i];
                    partition->update(partition1, parent->m_trailing, &m_prows[(2 * i + 1) * m_node * m_nparam]);
                }
                else {
                    // nothing to do
                }

                m_bc = parent->m_bc;
                m_info.clearFactored();
            }

            // methods for reserving memory so factor/solve methods
            void reserve(const CollocationMatrix<data_t> *parent)
            {
                ptrdiff_t i, ngrid;
                const ptrdiff_t node = parent->m_partitions->node;
                const ptrdiff_t nparam = parent->m_partitions->nparam;

                // determine number of blocks and grid points
                auto [nblocks, has_trailing] = std::div(parent->m_nblocks, (ptrdiff_t)2);
                ngrid = 2 * nblocks + 1 + has_trailing;

                if ((ngrid == m_ngrid) && (nblocks == m_nblocks) && (node == m_node) && (nparam == m_nparam) && (has_trailing == hasTrailing())) {
                    if (has_trailing) {
                        Partition<data_t> *partition = parent->m_partitions + (parent->m_nblocks - 1);
                        if (m_trailing == nullptr) {
                            m_trailing = (TrailingBlock<data_t> *)malloc(sizeof(TrailingBlock<data_t>));
                        }
                        m_trailing->AL = partition->ALs();
                        m_trailing->AR = partition->ARs();
                        m_trailing->C = partition->Cs();
                        m_trailing->ldA = partition->ldA();
                        m_info.setHasTrailing();
                    }
                    else {
                        m_info.clearHasTrailing();
                    }
                    // memory already allocated so we can quick return
                    return;
                }
                // fmt::println("({:3d}, {:1d}) : {:3d}", nblocks, has_trailing, ngrid);

                // allocate number of blocks
                if (m_cap < nblocks) {
                    // if capacity not big enough realloc
                    m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                    for (i = m_cap; i < nblocks; i++) {
                        Partition<data_t> *partition = &m_partitions[i];
                        *partition = std::move(Partition<data_t>());
                    }
                    m_cap = nblocks;
                }
                for (i = 0; i < nblocks; i++) {
                    Partition<data_t> *partition = &m_partitions[i];
                    partition->emptyPartition(1, node, nparam);
                }

                // allocate prows
                m_prows = (data_t *)realloc(m_prows, ngrid * node * nparam * sizeof(data_t));

                // allocate D
                if ((m_D == nullptr) || (m_nparam != nparam)) {
                    m_D = (data_t *)realloc(m_D, nparam * nparam * sizeof(data_t));
                }

                // update constants
                m_nblocks = nblocks;
                m_node = node;
                m_nparam = nparam;
                m_ngrid = ngrid;

                // handle trailing
                if (has_trailing) {
                    Partition<data_t> *partition = parent->m_partitions + (parent->m_nblocks - 1);
                    if (m_trailing == nullptr) {
                        m_trailing = (TrailingBlock<data_t> *)malloc(sizeof(TrailingBlock<data_t>));
                    }
                    m_trailing->AL = partition->ALs();
                    m_trailing->AR = partition->ARs();
                    m_trailing->C = partition->Cs();
                    m_trailing->ldA = partition->ldA();
                    m_info.setHasTrailing();
                }
                else {
                    m_info.clearHasTrailing();
                }

                // update subsystem
                if (ngrid != 3) {
                    // create child
                    if (m_child == nullptr) {
                        m_child = new SubsystemMatrix<data_t>();
                    }
                    m_info.setHasChild();
                    m_child->reserve(this);
                }
                else {
                    // possible create final
                    m_info.clearHasChild();
                    if (m_final == nullptr) {
                        m_final = new FinalBlock<data_t>(m_node, m_nparam);
                    }
                    else {
                        m_final->reserve(m_node, m_nparam);
                    }
                }

                // reallocate work array
                resizeWork();
            }

            void reserve(const SubsystemMatrix<data_t> *parent)
            {
                ptrdiff_t i, ngrid;

                const ptrdiff_t node = parent->m_partitions->node;
                const ptrdiff_t nparam = parent->m_partitions->nparam;

                // determine number of blocks and grid points
                auto [nblocks, has_trailing] = std::div(((parent->m_ngrid - 1) >> 1) + parent->hasTrailing(), (ptrdiff_t)2);
                ngrid = 2 * nblocks + 1 + has_trailing;

                if ((ngrid == m_ngrid) && (nblocks == m_nblocks) && (node == m_node) && (nparam == m_nparam) && (has_trailing == hasTrailing())) {
                    // memory already allocated so we can quick return
                    // handle trailing
                    if (has_trailing) {
                        Partition<data_t> *partition = parent->m_partitions + (parent->m_nblocks - 1);
                        if (m_trailing == nullptr) {
                            m_trailing = (TrailingBlock<data_t> *)malloc(sizeof(TrailingBlock<data_t>));
                        }
                        m_trailing->AL = partition->ALs();
                        m_trailing->AR = partition->ARs();
                        m_trailing->C = partition->Cs();
                        m_trailing->ldA = partition->ldA();
                        m_info.setHasTrailing();
                    }
                    else {
                        m_info.clearHasTrailing();
                    }
                    return;
                }
                // fmt::println("({:3d}, {:1d}) : {:3d}", nblocks, has_trailing, ngrid);

                // allocate number of blocks
                if (m_cap < nblocks) {
                    // if capacity not big enough realloc
                    m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                    for (i = m_cap; i < nblocks; i++) {
                        Partition<data_t> *partition = &m_partitions[i];
                        *partition = std::move(Partition<data_t>());
                    }
                    m_cap = nblocks;
                }
                for (i = 0; i < nblocks; i++) {
                    Partition<data_t> *partition = &m_partitions[i];
                    partition->emptyPartition(1, node, nparam);
                }

                // allocate prows
                m_prows = (data_t *)realloc(m_prows, ngrid * node * nparam * sizeof(data_t));

                // allocate D
                if ((m_D == nullptr) || (m_nparam != nparam)) {
                    m_D = (data_t *)realloc(m_D, nparam * nparam * sizeof(data_t));
                }

                // update constants
                m_nblocks = nblocks;
                m_node = node;
                m_nparam = nparam;
                m_ngrid = ngrid;

                // handle trailing
                if (has_trailing) {
                    Partition<data_t> *partition = parent->m_partitions + (parent->m_nblocks - 1);
                    if (m_trailing == nullptr) {
                        m_trailing = (TrailingBlock<data_t> *)malloc(sizeof(TrailingBlock<data_t>));
                    }
                    m_trailing->AL = partition->ALs();
                    m_trailing->AR = partition->ARs();
                    m_trailing->C = partition->Cs();
                    m_trailing->ldA = partition->ldA();
                    m_info.setHasTrailing();
                }
                else {
                    m_info.clearHasTrailing();
                }

                // update subsystem
                if (ngrid != 3) {
                    // create child
                    if (m_child == nullptr) {
                        m_child = new SubsystemMatrix<data_t>();
                    }
                    m_info.setHasChild();
                    m_child->reserve(this);
                }
                else {
                    // possible create final
                    m_info.clearHasChild();
                    if (m_final == nullptr) {
                        m_final = new FinalBlock<data_t>(m_node, m_nparam);
                    }
                    else {
                        m_final->reserve(m_node, m_nparam);
                    }
                }

                // reallocate work array
                resizeWork();
            }

            void resizeWork(const ptrdiff_t nrhs = 1)
            {
                const ptrdiff_t needed = nrhs * 3 * (m_node * m_ngrid + m_nparam);
                if (needed > m_work_cap) {
                    m_work = (data_t *)realloc(m_work, needed * sizeof(data_t));
                    m_work_cap = needed;
                }
            }

            void updateJustBC(const BoundaryConditionsBlocks<data_t> *bc)
            {
                memcpy(m_bc->BC0, bc->BC0, m_node * (2 * m_node + m_nparam) * sizeof(data_t));

                if (m_ngrid == 3) {
                    m_final->update(m_node, m_nparam, m_partitions->ALs(), m_partitions->ARs(), m_partitions->Cs(), bc, m_prows, &m_prows[2 * m_nparam * m_node], m_D);
                    m_final->factor();
                }
                else {
                    m_child->updateJustBC(bc);
                }
            }

            // factor and solve methods
            void factor()
            {
                Partition<data_t> *block;
                ptrdiff_t i, j, k;
                data_t *prow0, *prow1;

                if (m_info.getFactored()) {
                    return;
                }

                const int nt_fac = choose_omp_threads<data_t>(m_nblocks, 7.7 * (double)m_node * (double)m_node * (double)m_node + 4.0 * (double)m_nparam * (double)m_node * (double)m_node, 8.0e5);
#pragma omp parallel for private(i, block) if (nt_fac > 1) num_threads(nt_fac)
                for (i = 0; i < m_nblocks; i++) {
                    block = &m_partitions[i];
                    block->condense();
                }

                if (m_nparam > 0) {
                    for (i = 0; i < m_nblocks; i++) {
                        block = &m_partitions[i];

                        prow0 = &m_prows[2 * (i + 0) * m_node * m_nparam];
                        prow1 = &m_prows[2 * (i + 1) * m_node * m_nparam];

                        // update parameter rows
                        for (j = 0; j < m_node; j++) {
                            for (k = 0; k < m_nparam; k++) {
                                prow0[j * m_nparam + k] += block->B[(j + 0 * m_node) * m_nparam + k];
                                prow1[j * m_nparam + k] += block->B[(j + 2 * m_node) * m_nparam + k];
                            }
                        }
                        // update D block
                        for (j = 0; j < m_nparam * m_nparam; j++) {
                            m_D[j] += block->D[j];
                        }
                    }
                }

                if (m_ngrid == 3) {
                    // update and factor
                    m_final->update(m_node, m_nparam, m_partitions->ALs(), m_partitions->ARs(), m_partitions->Cs(), m_bc, m_prows, &m_prows[2 * m_nparam * m_node], m_D);
                    m_final->factor();
                }
                else {
                    m_child->update(this);
                    m_child->factor();
                }

                // m_factored = true;
                m_info.setFactored();
            }

            bool hasTrailing() const
            {
                return m_info.getHasTrailing();
            }

            void solve(const data_t *b, data_t *x)
            {
                ptrdiff_t i;
                data_t *y, *v, *w;
                Partition<data_t> *block;
                const ptrdiff_t N = m_node * m_ngrid + m_nparam;
                const ptrdiff_t Ns = m_info.getHasChild() ? (m_node * (m_child->m_ngrid) + m_nparam) : (2 * m_node + m_nparam);

                y = m_work;
                v = y + N;
                w = v + N;

                memcpy(x, b, N * sizeof(data_t));

                factor();

                // condense rhs and form rhs to subsystem
                const int nt_s = choose_omp_threads<data_t>(m_nblocks, 5.0 * (double)m_node * (double)m_node, 4.0e5);
                if (m_nparam == 0 && nt_s > 1) {
#pragma omp parallel for private(i, block) num_threads(nt_s)
                    for (i = 0; i < m_nblocks; i++) {
                        block = &m_partitions[i];
                        block->condenseVector(x, N, i);
                        memcpy(&v[i * m_node], &x[(2 * i + 1) * m_node], m_node * sizeof(data_t));
                    }
                }
                else {
                    for (i = 0; i < m_nblocks; i++) {
                        block = &m_partitions[i];
                        block->condenseVector(x, N, i);
                        memcpy(&v[i * m_node], &x[(2 * i + 1) * m_node], m_node * sizeof(data_t));
                    }
                }
                // handle trailing block
                if (hasTrailing()) {
                    memcpy(&v[m_nblocks * m_node], &x[N - 2 * m_node - m_nparam], (2 * m_node + m_nparam) * sizeof(data_t));
                }
                else {
                    memcpy(&v[m_nblocks * m_node], &x[N - m_node - m_nparam], (m_node + m_nparam) * sizeof(data_t));
                }

                // preserve reduced rhs for backsub later
                memcpy(y, x, N * sizeof(data_t));

                // solve child or final block
                if (m_ngrid != 3) {
                    m_child->solve(v, w);
                }
                else {
                    m_final->solve(v, w);
                }

                // get subsytem solution
                for (i = 0; i < m_nblocks; i++) {
                    memcpy(&x[2 * i * m_node], &w[i * m_node], m_node * sizeof(data_t));
                }
                // get right end point and parameters
                if (!hasTrailing()) {
                    memcpy(&x[N - m_nparam - m_node], &w[Ns - m_node - m_nparam], (m_node + m_nparam) * sizeof(data_t));
                }
                else {
                    // handle for trailing
                    memcpy(&x[N - m_nparam - 2 * m_node], &w[Ns - 2 * m_node - m_nparam], (2 * m_node + m_nparam) * sizeof(data_t));
                }

                // backsub to get remaining solution
#pragma omp parallel for private(i, block) if (nt_s > 1) num_threads(nt_s)
                for (i = 0; i < m_nblocks; i++) {
                    block = &m_partitions[i];
                    block->backsubstitute(x, y, N, i);
                }
            }

            /**
             * @brief Solve S^T x = b (real) or S^H x = b (complex) recursively down the cyclic-reduction tree.
             */
            void solveTranspose(const data_t *b, data_t *x)
            {
                ptrdiff_t i;
                data_t *y_adj, *v_adj, *w_adj;
                const ptrdiff_t N = m_node * m_ngrid + m_nparam;
                const ptrdiff_t Ns = m_info.getHasChild() ? (m_node * (m_child->m_ngrid) + m_nparam) : (2 * m_node + m_nparam);

                y_adj = m_work;
                v_adj = y_adj + N;
                w_adj = v_adj + N;

                factor();

                // Step 1: Adjoint of backsubstitute (U^{-H})
                for (i = 0; i < m_nblocks; i++) {
                    memcpy(&v_adj[i * m_node], &b[2 * i * m_node], (size_t)m_node * sizeof(data_t));
                }
                if (hasTrailing()) {
                    memcpy(&v_adj[Ns - 2 * m_node - m_nparam], &b[N - 2 * m_node - m_nparam], (size_t)(2 * m_node + m_nparam) * sizeof(data_t));
                }
                else {
                    memcpy(&v_adj[Ns - m_node - m_nparam], &b[N - m_node - m_nparam], (size_t)(m_node + m_nparam) * sizeof(data_t));
                }

                for (i = 0; i < m_nblocks; i++) {
                    m_partitions[i].condenseTranspose(b, y_adj, v_adj, Ns, i);
                }

                // Step 2: Solve child or final block adjoint
                if (m_ngrid != 3) {
                    m_child->solveTranspose(v_adj, w_adj);
                }
                else {
                    m_final->solveTranspose(v_adj, w_adj);
                }

                // Step 3: Adjoint of condenseVector (L^{-H})
                if (hasTrailing()) {
                    memcpy(&x[N - 2 * m_node - m_nparam], &w_adj[Ns - 2 * m_node - m_nparam], (size_t)(2 * m_node + m_nparam) * sizeof(data_t));
                }
                else {
                    memcpy(&x[N - m_node - m_nparam], &w_adj[Ns - m_node - m_nparam], (size_t)(m_node + m_nparam) * sizeof(data_t));
                }

                const int nt_s = choose_omp_threads<data_t>(m_nblocks, 5.0 * (double)m_node * (double)m_node, 4.0e5);
#pragma omp parallel for private(i) if (nt_s > 1) num_threads(nt_s)
                for (i = 0; i < m_nblocks; i++) {
                    m_partitions[i].backsubstituteTranspose(x, y_adj, w_adj, Ns, i);
                }
            }

            void solve(const data_t *b, data_t *x, const ptrdiff_t nrhs)
            {
                ptrdiff_t i;
                data_t *y, *v, *w;
                Partition<data_t> *block;
                const ptrdiff_t N = m_node * m_ngrid + m_nparam;
                const ptrdiff_t Ns = m_info.getHasChild() ? (m_node * (m_child->m_ngrid) + m_nparam) : (2 * m_node + m_nparam);

                resizeWork(nrhs); // make sure workspace is large enough for nrhs

                y = m_work;
                v = y + N * nrhs;
                w = v + N * nrhs;

                memcpy(x, b, nrhs * N * sizeof(data_t));

                factor();

                // condense rhs and form rhs to subsystem
                const int nt_sb = choose_omp_threads<data_t>(m_nblocks, 5.0 * (double)nrhs * (double)m_node * (double)m_node, 4.0e5);
                if (m_nparam == 0 && nt_sb > 1) {
#pragma omp parallel for private(i, block) num_threads(nt_sb)
                    for (i = 0; i < m_nblocks; i++) {
                        block = &m_partitions[i];
                        block->condenseVector(nrhs, x, N, i);
                        lacpy("A", m_node, nrhs, &x[(2 * i + 1) * m_node], N, &v[i * m_node], Ns);
                    }
                }
                else {
                    for (i = 0; i < m_nblocks; i++) {
                        block = &m_partitions[i];
                        block->condenseVector(nrhs, x, N, i);
                        lacpy("A", m_node, nrhs, &x[(2 * i + 1) * m_node], N, &v[i * m_node], Ns);
                    }
                }
                // handle trailing block
                if (hasTrailing()) {
                    lacpy("A", 2 * m_node + m_nparam, nrhs, &x[N - 2 * m_node - m_nparam], N, &v[m_nblocks * m_node], Ns);
                }
                else {
                    lacpy("A", m_node + m_nparam, nrhs, &x[N - m_node - m_nparam], N, &v[m_nblocks * m_node], Ns);
                }

                // preserve reduced rhs for backsub later
                memcpy(y, x, nrhs * N * sizeof(data_t));

                // solve child or final block
                if (m_ngrid != 3) {
                    m_child->solve(v, w, nrhs);
                }
                else {
                    m_final->solve(v, w, nrhs, Ns);
                }

                // get subsytem solution
                for (i = 0; i < m_nblocks; i++) {
                    // memcpy(&x[2 * i * m_node], &w[i * m_node], m_node * sizeof(data_t));
                    lacpy("A", m_node, nrhs, &w[i * m_node], Ns, &x[2 * i * m_node], N);
                }
                // get right end point and parameters
                if (!hasTrailing()) {
                    lacpy("A", m_node + m_nparam, nrhs, &w[Ns - m_nparam - m_node], Ns, &x[N - m_nparam - m_node], N);
                }
                else {
                    // handle for trailing
                    lacpy("A", 2 * m_node + m_nparam, nrhs, &w[Ns - m_nparam - 2 * m_node], Ns, &x[N - m_nparam - 2 * m_node], N);
                }

// backsub to get remaining solution
#pragma omp parallel for private(i, block) if (nt_sb > 1) num_threads(nt_sb)
                for (i = 0; i < m_nblocks; i++) {
                    block = &m_partitions[i];
                    block->backsubstitute(nrhs, x, y, N, i);
                }
            }
        };

        template <typename data_t>
        struct CollocationMatrix
        {
            ptrdiff_t m_nblocks = 0;
            ptrdiff_t m_cap = 0;
            ptrdiff_t m_mm_cap = 0;
            Partition<data_t> *m_partitions = nullptr;
            Partition<data_t> *m_partitions_mm = nullptr;
            BoundaryConditionsBlocks<data_t> *m_bc = nullptr;
            SubsystemMatrix<data_t> *m_S = nullptr;
            data_t *m_V_mm = nullptr;
            data_t *m_prows = nullptr;
            data_t *m_D = nullptr;
            data_t *m_work = nullptr;
            ptrdiff_t m_work_cap = 0;
            Info m_info;

            CollocationMatrix() = default;

            ~CollocationMatrix()
            {
                ptrdiff_t i;
                if (m_partitions) {
                    for (i = 0; i < m_cap; i++) {
                        (m_partitions + i)->~Partition();
                    }
                    free(m_partitions);
                    m_partitions = NULL;
                }
                if (m_partitions_mm) {
                    for (i = 0; i < m_mm_cap; i++) {
                        (m_partitions_mm + i)->~Partition();
                    }
                    free(m_partitions_mm);
                    m_partitions_mm = NULL;
                }
                if (m_work) {
                    free(m_work);
                    m_work = nullptr;
                    m_work_cap = 0;
                }
                if (m_prows) {
                    free(m_prows);
                    m_prows = nullptr;
                }
                if (m_D) {
                    free(m_D);
                    m_D = nullptr;
                }
                if (m_S) {
                    delete m_S;
                    m_S = nullptr;
                }
                if (m_V_mm) {
                    free(m_V_mm);
                    m_V_mm = nullptr;
                }
                m_nblocks = 0;
                m_cap = 0;
                m_mm_cap = 0;
                m_info.clearAll();
            }

            void updateJustBC(const BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nparam = m_partitions->nparam;
                memcpy(m_bc->BC0, bc->BC0, node * (2 * node + nparam) * sizeof(data_t));
                m_S->updateJustBC(bc);
            }

            void update(func_t fjac, pjac_t pjac, const ptrdiff_t ngrid, const ptrdiff_t node, const ptrdiff_t ncol, const ptrdiff_t nparam, const double L, const double *h, const double *y, const double *p, const int *pmask, const data_t *V, BoundaryConditionsBlocks<data_t> *bc)
            {
                // throw std::runtime_error("CollocationMatrix::update not implemented");
                ptrdiff_t i, nblocks;
                const double *Yi;
                const data_t *prowi;

                nblocks = ngrid - 1;

                // reallocate memory if needed
                if ((nblocks != m_nblocks) || (node != m_partitions->node) || (ncol != ((m_partitions->bsize / node) - 1)) || (nparam != m_partitions->nparam) || (m_partitions_mm == nullptr)) {
                    // blocks
                    if (m_cap < nblocks) {
                        m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                        for (i = m_cap; i < nblocks; i++) {
                            m_partitions[i] = std::move(Partition<data_t>());
                        }
                        m_cap = nblocks;
                    }
                    if (m_mm_cap < nblocks) {
                        m_partitions_mm = (Partition<data_t> *)realloc(m_partitions_mm, nblocks * sizeof(Partition<data_t>));
                        for (i = m_mm_cap; i < nblocks; i++) {
                            m_partitions_mm[i] = std::move(Partition<data_t>());
                        }
                        m_mm_cap = nblocks;
                    }
                    m_nblocks = nblocks;
                    for (i = 0; i < nblocks; i++) {
                        Partition<data_t> *partition = &m_partitions[i];
                        Partition<data_t> *partition_mm = &m_partitions_mm[i];
                        partition->emptyPartition(ncol, node, nparam);
                        partition_mm->emptyPartition(ncol, node, nparam);
                    }

                    // prows
                    if (nparam > 0) {
                        m_prows = (data_t *)realloc(m_prows, nparam * (nblocks * node * (ncol + 1) + node) * sizeof(data_t));
                        m_D = (data_t *)realloc(m_D, nparam * nparam * sizeof(data_t));
                        m_V_mm = (data_t *)realloc(m_V_mm, nparam * size() * sizeof(data_t));
                    }
                    // work
                    resizeWork();
                }

                m_bc = bc;
                if (nparam != 0) {
                    if (V != nullptr) {
                        std::copy(V, &V[(size() - nparam) * nparam], m_prows);
                        std::copy(&V[(size() - nparam) * nparam], &V[size() * nparam], m_D);
                        std::copy(V, &V[size() * nparam], m_V_mm);
                    }
                    else {
                        memset(m_prows, 0, (size_t)(size() - nparam) * (size_t)nparam * sizeof(data_t));
                        memset(m_D, 0, (size_t)nparam * (size_t)nparam * sizeof(data_t));
                        memset(m_V_mm, 0, (size_t)size() * (size_t)nparam * sizeof(data_t));
                    }
                }

                // go through and update each block
                const ptrdiff_t work_stride = ncol * m_partitions->node * std::max<ptrdiff_t>(m_partitions->node, m_partitions->nparam);
                const int nt_upd = choose_omp_threads<data_t>(m_nblocks, (double)ncol * (8.0 * (double)node * (double)node + 60.0 * (double)node), 2.5e5);
#pragma omp parallel for private(i, Yi, prowi) if (nt_upd > 1) num_threads(nt_upd)
                for (i = 0; i < m_nblocks; i++) {
                    double *local_work = ((double *)m_work) + (omp_get_thread_num() * work_stride);
                    Partition<data_t> *partition = &m_partitions[i];
                    Partition<data_t> *partition_mm = &m_partitions_mm[i];
                    Yi = &y[i * node * (ncol + 1) + node];
                    prowi = (nparam > 0 && V != nullptr) ? &V[i * nparam * (node * (ncol + 1)) + node * nparam] : nullptr;
                    partition->update(fjac, pjac, node, ncol, nparam, L * h[i], Yi, p, pmask, prowi, local_work);
                    partition_mm->fill(*partition);
                }

                // factored = false;
                m_info.clearFactored();
            }

            /**
             * @brief Overwrite border column @p col_idx (0 <= col_idx < nparam) with an arbitrary dense
             *        vector @p u of length N_sys = size() - nparam (collocation rows + BC rows).
             *
             * Used by minimally augmented bifurcation systems to inject bordering vector p_b into the
             * tree solver without breaking O(N_sub) structure. Must be called before factor().
             */
            void setBorderColumn(const ptrdiff_t col_idx, const data_t *u)
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                (void)nparam;
                assert(col_idx >= 0 && col_idx < nparam);

                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const data_t *ui = &u[i * bsize];
                    memcpy(&m_partitions[i].C[col_idx * bsize], ui, (size_t)bsize * sizeof(data_t));
                    memcpy(&m_partitions_mm[i].C[col_idx * bsize], ui, (size_t)bsize * sizeof(data_t));
                }
                if (m_bc != nullptr && m_bc->BCp != nullptr) {
                    const data_t *u_bc = &u[m_nblocks * bsize];
                    memcpy(&m_bc->BCp[col_idx * node], u_bc, (size_t)node * sizeof(data_t));
                }
                m_info.clearFactored();
            }

            /**
             * @brief Set entry (row, col) of the bottom-right (nparam x nparam) border block D.
             *        Must be called before factor().
             */
            void setDEntry(const ptrdiff_t row, const ptrdiff_t col, const data_t val)
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t N = size();
                assert(row >= 0 && row < nparam && col >= 0 && col < nparam);
                m_D[col * nparam + row] = val;
                m_V_mm[(N - nparam + col) * nparam + row] = val;
                m_info.clearFactored();
            }

            /**
             * @brief Assemble all interval partitions for the standing-wave Index-1 DAE.
             */
            void updateStandingWave(const TWIST::StandingWaveContext &sw, const ptrdiff_t ngrid, const ptrdiff_t ncol, const ptrdiff_t nparam, const double L, const double *h, const double *y, const double *p, const int *pmask, const double *V, BoundaryConditionsBlocks<data_t> *bc)
            {
                ptrdiff_t i, nblocks;
                const ptrdiff_t node = (ptrdiff_t)sw.node;
                nblocks = ngrid - 1;

                if ((nblocks != m_nblocks) || (m_partitions == nullptr) || (node != m_partitions->node) || (ncol != ((m_partitions->bsize / node) - 1)) || (nparam != m_partitions->nparam) || (m_partitions_mm == nullptr)) {
                    if (m_cap < nblocks) {
                        m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                        for (i = m_cap; i < nblocks; i++) {
                            m_partitions[i] = std::move(Partition<data_t>());
                        }
                        m_cap = nblocks;
                    }
                    if (m_mm_cap < nblocks) {
                        m_partitions_mm = (Partition<data_t> *)realloc(m_partitions_mm, nblocks * sizeof(Partition<data_t>));
                        for (i = m_mm_cap; i < nblocks; i++) {
                            m_partitions_mm[i] = std::move(Partition<data_t>());
                        }
                        m_mm_cap = nblocks;
                    }
                    m_nblocks = nblocks;
                    for (i = 0; i < nblocks; i++) {
                        m_partitions[i].emptyPartition(ncol, node, nparam);
                        m_partitions_mm[i].emptyPartition(ncol, node, nparam);
                    }
                    if (nparam > 0) {
                        m_prows = (data_t *)realloc(m_prows, nparam * (nblocks * node * (ncol + 1) + node) * sizeof(data_t));
                        m_D = (data_t *)realloc(m_D, nparam * nparam * sizeof(data_t));
                        m_V_mm = (data_t *)realloc(m_V_mm, nparam * size() * sizeof(data_t));
                    }
                    resizeWork();
                }

                m_bc = bc;
                if (nparam != 0) {
                    std::copy(V, &V[(size() - nparam) * nparam], m_prows);
                    std::copy(&V[(size() - nparam) * nparam], &V[size() * nparam], m_D);
                    std::copy(V, &V[size() * nparam], m_V_mm);
                }

                // Per-thread scratch has room for (ncol + 1) blocks (ncol stages + 1 node)
                const ptrdiff_t work_stride = (ncol + 1) * node * std::max<ptrdiff_t>(node, nparam);
                const int nt_upd = choose_omp_threads<data_t>(m_nblocks, (double)(ncol + 1) * (8.0 * (double)node * (double)node + 60.0 * (double)node), 2.5e5);
#pragma omp parallel for private(i) if (nt_upd > 1) num_threads(nt_upd)
                for (i = 0; i < m_nblocks; i++) {
                    double *local_work = ((double *)m_work) + (omp_get_thread_num() * work_stride);
                    Partition<data_t> *partition = &m_partitions[i];
                    Partition<data_t> *partition_mm = &m_partitions_mm[i];
                    const double *y_node = &y[i * node * (ncol + 1)];
                    const double *Yi = y_node + node;
                    const double *prowi = (nparam > 0) ? &V[i * nparam * (node * (ncol + 1)) + node * nparam] : nullptr;
                    partition->updateStandingWave(sw, ncol, nparam, L * h[i], y_node, Yi, p, pmask, prowi, local_work);
                    partition_mm->fill(*partition);
                }

                m_info.clearFactored();
            }

            /**
             * @brief Add diagonal mass entries `scale` on algebraic stage rows/cols of every interval.
             *
             * For standing-wave linearized spectra, algebraic stage equations satisfy
             * g_u * u_tilde + g_w * w_tilde = lambda * w_tilde, corresponding to +1 on B's diagonal.
             */
            void addAlgebraicMassDiagonal(const uint8_t *alg_mask, const data_t scale, const bool update_mm = true)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nstages = (m_partitions->bsize / node) - 1;
                const ptrdiff_t ldblock = m_partitions->ldA();
                const bool do_mm = update_mm && (m_partitions_mm != nullptr);

                for (ptrdiff_t block_idx = 0; block_idx < m_nblocks; block_idx++) {
                    data_t *A_blk = m_partitions[block_idx].A;
                    data_t *Amm_blk = do_mm ? m_partitions_mm[block_idx].A : nullptr;
                    for (ptrdiff_t i = 0; i < nstages; i++) {
                        for (ptrdiff_t l = 0; l < node; l++) {
                            if (alg_mask[l]) {
                                const ptrdiff_t idx = (i + 1) * node + l;
                                A_blk[idx * ldblock + idx] += scale;
                                if (do_mm) {
                                    Amm_blk[idx * ldblock + idx] += scale;
                                }
                            }
                        }
                    }
                }

                m_info.clearFactored();
            }

            void updateFromFjacs(const double *fjacs_rowmajor, const ptrdiff_t ngrid, const ptrdiff_t node, const ptrdiff_t ncol, const double L, const double *h, BoundaryConditionsBlocks<data_t> *bc, bool keep_mm = false)
            {
                ptrdiff_t i;
                const ptrdiff_t nblocks = ngrid - 1;
                const ptrdiff_t block_fjac_stride = ncol * node * node;

                if (!keep_mm && m_partitions_mm != nullptr) {
                    for (i = 0; i < m_mm_cap; i++) {
                        (m_partitions_mm + i)->~Partition();
                    }
                    free(m_partitions_mm);
                    m_partitions_mm = nullptr;
                    m_mm_cap = 0;
                }

                if ((nblocks != m_nblocks) || (m_partitions == nullptr) || (node != m_partitions->node) || (ncol != ((m_partitions->bsize / node) - 1)) || (0 != m_partitions->nparam) || (keep_mm && m_partitions_mm == nullptr)) {
                    if (m_cap < nblocks) {
                        m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                        for (i = m_cap; i < nblocks; i++) {
                            m_partitions[i] = std::move(Partition<data_t>());
                        }
                        m_cap = nblocks;
                    }
                    if (keep_mm && m_mm_cap < nblocks) {
                        m_partitions_mm = (Partition<data_t> *)realloc(m_partitions_mm, nblocks * sizeof(Partition<data_t>));
                        for (i = m_mm_cap; i < nblocks; i++) {
                            m_partitions_mm[i] = std::move(Partition<data_t>());
                        }
                        m_mm_cap = nblocks;
                    }
                    m_nblocks = nblocks;
                    for (i = 0; i < nblocks; i++) {
                        m_partitions[i].emptyPartition(ncol, node, 0);
                        if (keep_mm) {
                            m_partitions_mm[i].emptyPartition(ncol, node, 0);
                        }
                    }
                    resizeWork();
                }

                m_bc = bc;
                const int nt_fj = choose_omp_threads<data_t>(m_nblocks, (double)ncol * 4.0 * (double)node * (double)node, 4.0e5);
#pragma omp parallel for private(i) if (nt_fj > 1) num_threads(nt_fj)
                for (i = 0; i < m_nblocks; i++) {
                    m_partitions[i].updateFromFjacs(&fjacs_rowmajor[i * block_fjac_stride], node, ncol, L * h[i]);
                    if (keep_mm) {
                        m_partitions_mm[i].fill(m_partitions[i]);
                    }
                }
                m_info.clearFactored();
            }

            void copyPartitionsFrom(const CollocationMatrix<double> &src, BoundaryConditionsBlocks<data_t> *bc, bool keep_mm = true)
            {
                ptrdiff_t i;
                const ptrdiff_t nblocks = src.m_nblocks;
                const ptrdiff_t node = src.m_partitions->node;
                const ptrdiff_t ncol = (src.m_partitions->bsize / node) - 1;
                const ptrdiff_t nparam = src.m_partitions->nparam;
                const ptrdiff_t bsize = src.m_partitions->bsize;
                const ptrdiff_t A_len = bsize * (bsize + node);
                const Partition<double> *src_parts = src.m_partitions_mm ? src.m_partitions_mm : src.m_partitions;

                if (!keep_mm && m_partitions_mm != nullptr) {
                    for (i = 0; i < m_mm_cap; i++) {
                        (m_partitions_mm + i)->~Partition();
                    }
                    free(m_partitions_mm);
                    m_partitions_mm = nullptr;
                    m_mm_cap = 0;
                }

                if ((nblocks != m_nblocks) || (m_partitions == nullptr) || (node != m_partitions->node) || (ncol != ((m_partitions->bsize / node) - 1)) || (nparam != m_partitions->nparam) || (keep_mm && m_partitions_mm == nullptr)) {
                    if (m_cap < nblocks) {
                        m_partitions = (Partition<data_t> *)realloc(m_partitions, nblocks * sizeof(Partition<data_t>));
                        for (i = m_cap; i < nblocks; i++) {
                            m_partitions[i] = std::move(Partition<data_t>());
                        }
                        m_cap = nblocks;
                    }
                    if (keep_mm && m_mm_cap < nblocks) {
                        m_partitions_mm = (Partition<data_t> *)realloc(m_partitions_mm, nblocks * sizeof(Partition<data_t>));
                        for (i = m_mm_cap; i < nblocks; i++) {
                            m_partitions_mm[i] = std::move(Partition<data_t>());
                        }
                        m_mm_cap = nblocks;
                    }
                    m_nblocks = nblocks;
                    for (i = 0; i < nblocks; i++) {
                        m_partitions[i].emptyPartition(ncol, node, nparam);
                        if (keep_mm) {
                            m_partitions_mm[i].emptyPartition(ncol, node, nparam);
                        }
                    }
                    if (nparam > 0) {
                        m_prows = (data_t *)realloc(m_prows, nparam * (nblocks * node * (ncol + 1) + node) * sizeof(data_t));
                        m_D = (data_t *)realloc(m_D, nparam * nparam * sizeof(data_t));
                        m_V_mm = (data_t *)realloc(m_V_mm, nparam * size() * sizeof(data_t));
                    }
                    resizeWork();
                }

                m_bc = bc;
                if (nparam != 0) {
                    const ptrdiff_t prow_len = (size() - nparam) * nparam;
                    for (i = 0; i < prow_len; i++) {
                        m_prows[i] = (data_t)src.m_V_mm[i];
                    }
                    for (i = 0; i < nparam * nparam; i++) {
                        m_D[i] = (data_t)src.m_V_mm[prow_len + i];
                    }
                    for (i = 0; i < size() * nparam; i++) {
                        m_V_mm[i] = (data_t)src.m_V_mm[i];
                    }
                }

                const int nt_cp = choose_omp_threads<data_t>(m_nblocks, 2.0 * (double)A_len, 4.0e5);
#pragma omp parallel for private(i) if (nt_cp > 1) num_threads(nt_cp)
                for (i = 0; i < m_nblocks; i++) {
                    if constexpr (std::is_same_v<data_t, double>) {
                        memcpy(m_partitions[i].A, src_parts[i].A, A_len * sizeof(double));
                    }
                    else {
                        const double *srcA = src_parts[i].A;
                        data_t *dstA = m_partitions[i].A;
                        for (ptrdiff_t q = 0; q < A_len; q++) {
                            dstA[q] = data_t(srcA[q], 0.0);
                        }
                    }
                    if (nparam > 0) {
                        // Also copy B and C if nparam > 0
                        const ptrdiff_t b_len = nparam * (bsize + node);
                        const ptrdiff_t c_len = bsize * nparam;
                        for (ptrdiff_t q = 0; q < b_len; q++) {
                            m_partitions[i].B[q] = (data_t)src_parts[i].B[q];
                        }
                        for (ptrdiff_t q = 0; q < c_len; q++) {
                            m_partitions[i].C[q] = (data_t)src_parts[i].C[q];
                        }
                        for (ptrdiff_t q = 0; q < nparam * nparam; q++) {
                            m_partitions[i].D[q] = (data_t)src_parts[i].D[q];
                        }
                    }
                    if (keep_mm) {
                        m_partitions_mm[i].fill(m_partitions[i]);
                    }
                }

                m_info.clearFactored();
            }

            void addMassBlock(const double *M, const double *A_rk, const double *b_rk, const double *h, const data_t scale, bool update_mm = true)
            {
                ptrdiff_t block_idx, i, j, k, l;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nstages = (m_partitions->bsize / node) - 1;
                const ptrdiff_t ldblock = m_partitions->ldA();
                const bool do_mm = update_mm && (m_partitions_mm != nullptr);

                for (block_idx = 0; block_idx < m_nblocks; block_idx++) {
                    const data_t mu = scale * h[block_idx];
                    data_t *A_blk = m_partitions[block_idx].A;
                    data_t *Amm_blk = do_mm ? m_partitions_mm[block_idx].A : nullptr;

                    for (i = 0; i < nstages; i++) {
                        for (j = 0; j < node; j++) {
                            for (k = 0; k < node; k++) {
                                const data_t val = mu * b_rk[i] * M[j * node + k];
                                const ptrdiff_t idx = ((i + 1) * node + j) * ldblock + k;
                                A_blk[idx] += val;
                                if (do_mm) {
                                    Amm_blk[idx] += val;
                                }
                            }
                        }
                    }
                    for (i = 0; i < nstages; i++) {
                        for (j = 0; j < nstages; j++) {
                            const data_t a_ji = mu * A_rk[j * nstages + i];
                            for (k = 0; k < node; k++) {
                                for (l = 0; l < node; l++) {
                                    const data_t val = a_ji * M[k * node + l];
                                    const ptrdiff_t idx = ((i + 1) * node + k) * ldblock + (j + 1) * node + l;
                                    A_blk[idx] += val;
                                    if (do_mm) {
                                        Amm_blk[idx] += val;
                                    }
                                }
                            }
                        }
                    }
                }

                m_info.clearFactored();
            }

            void addMassBlockSparse(size_t nnz, const int *rows, const int *cols, const double *vals, const double *A_rk, const double *b_rk, const double *h, const data_t scale, bool update_mm = true)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nstages = (m_partitions->bsize / node) - 1;
                const ptrdiff_t ldblock = m_partitions->ldA();
                const bool do_mm = update_mm && (m_partitions_mm != nullptr);

                const int nt_mm = choose_omp_threads<data_t>(m_nblocks, 2.0 * (double)nnz * (double)nstages * (double)nstages, 4.0e5);
#pragma omp parallel for if (nt_mm > 1) num_threads(nt_mm)
                for (ptrdiff_t block_idx = 0; block_idx < m_nblocks; block_idx++) {
                    const data_t mu = scale * h[block_idx];
                    data_t *A_blk = m_partitions[block_idx].A;
                    data_t *Amm_blk = do_mm ? m_partitions_mm[block_idx].A : nullptr;

                    for (size_t nz = 0; nz < nnz; nz++) {
                        const ptrdiff_t r = (ptrdiff_t)rows[nz];
                        const ptrdiff_t c = (ptrdiff_t)cols[nz];
                        const data_t mv = mu * vals[nz];
                        for (ptrdiff_t i = 0; i < nstages; i++) {
                            const ptrdiff_t col = (i + 1) * node + c;
                            const ptrdiff_t idx_top = col * ldblock + r;
                            const data_t v_top = mv * b_rk[i];
                            A_blk[idx_top] += v_top;
                            if (do_mm) {
                                Amm_blk[idx_top] += v_top;
                            }
                            for (ptrdiff_t j = 0; j < nstages; j++) {
                                const ptrdiff_t idx = col * ldblock + (j + 1) * node + r;
                                const data_t v_st = mv * A_rk[j * nstages + i];
                                A_blk[idx] += v_st;
                                if (do_mm) {
                                    Amm_blk[idx] += v_st;
                                }
                            }
                        }
                    }
                }

                m_info.clearFactored();
            }

            void factor()
            {
                TWIST_CXX_MARK_FUNCTION;
                ptrdiff_t i, j, k, node, nparam, bsize;
                data_t *prow1, *prow2;
                OpenBLASThreadContext __openblas_context(1);

                if (m_info.getFactored()) {
                    return;
                }

                node = m_partitions->node;
                nparam = m_partitions->nparam;
                bsize = m_partitions->ldA();

                TWIST_MARK_BEGIN("condense");

                const ptrdiff_t kblk = bsize - node;
                const double flops_blk = (double)kblk * ((2.0 / 3.0) * (double)kblk * (double)kblk + 3.0 * (double)node * (double)kblk + 4.0 * (double)node * (double)node + 2.0 * (double)nparam * ((double)node + (double)kblk));
                const int nt_fac = choose_omp_threads<data_t>(m_nblocks, flops_blk, 8.0e5);
#pragma omp parallel for private(i) if (nt_fac > 1) num_threads(nt_fac)
                for (i = 0; i < m_nblocks; i++) {
                    Partition<data_t> *partition = &m_partitions[i];
                    partition->condense();
                    // partition->display();
                }
                TWIST_MARK_END("condense");

                TWIST_MARK_BEGIN("update overlap");
                if (nparam > 0) {
                    // need to benchmark this under openmp critical section
                    for (i = 0; i < m_nblocks; i++) {
                        // update prows and D
                        Partition<data_t> *partition = &m_partitions[i];
                        prow1 = &m_prows[(i + 0) * nparam * bsize];
                        prow2 = &m_prows[(i + 1) * nparam * bsize];
                        for (j = 0; j < node; j++) {
                            for (k = 0; k < nparam; k++) {
                                prow1[j * nparam + k] += partition->B[(j + 0 * bsize) * nparam + k];
                                prow2[j * nparam + k] += partition->B[(j + 1 * bsize) * nparam + k];
                            }
                        }
                        for (j = 0; j < (nparam * nparam); j++) {
                            m_D[j] += partition->D[j];
                        }
                    }
                }
                TWIST_MARK_END("update overlap");

                if (m_S == nullptr) {
                    m_S = new SubsystemMatrix<data_t>();
                }
                TWIST_MARK_BEGIN("main S update");
                m_S->update(this);
                TWIST_MARK_END("main S update");
                TWIST_MARK_BEGIN("main S factor");
                m_S->factor();
                TWIST_MARK_END("main S factor");

                // factored = true;
                m_info.setFactored();
            }

            void resizeWork(const ptrdiff_t nrhs = 1)
            {
                ptrdiff_t lwork = getLWork(nrhs);
                ptrdiff_t update_lwork = omp_get_max_threads() * std::max<ptrdiff_t>(m_partitions->node, m_partitions->nparam) * m_partitions->ldA();
                lwork = std::max(lwork, update_lwork);
                if (lwork > m_work_cap) {
                    m_work = (data_t *)realloc(m_work, lwork * sizeof(data_t));
                    m_work_cap = lwork;
                }
            }

            ptrdiff_t size() const
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;

                return bsize * m_nblocks + node + nparam;
            }

            data_t *dense(const bool forder = false) const
            {
                if ((m_nblocks <= 0) || (m_partitions == nullptr)) {
                    return nullptr;
                }
                const ptrdiff_t N = size();
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t ncolA = bsize + node;
                const ptrdiff_t bc_row = N - node - nparam;
                const ptrdiff_t p_col = N - nparam;
                data_t *M = (data_t *)calloc((size_t)(N * N), sizeof(data_t));
                auto set_entry = [&](const ptrdiff_t r, const ptrdiff_t c, const data_t &val) { M[forder ? (c * N + r) : (r * N + c)] = val; };

                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = (m_partitions_mm != nullptr) ? m_partitions_mm[i] : m_partitions[i];
                    const ptrdiff_t offset = i * bsize;
                    for (ptrdiff_t c = 0; c < ncolA; c++) {
                        for (ptrdiff_t r = 0; r < bsize; r++) {
                            set_entry(offset + r, offset + c, partition.A[c * bsize + r]);
                        }
                    }
                    if (nparam > 0) {
                        for (ptrdiff_t q = 0; q < nparam; q++) {
                            for (ptrdiff_t r = 0; r < bsize; r++) {
                                set_entry(offset + r, p_col + q, partition.C[q * bsize + r]);
                            }
                        }
                    }
                }

                if (m_bc != nullptr) {
                    for (ptrdiff_t c = 0; c < node; c++) {
                        for (ptrdiff_t r = 0; r < node; r++) {
                            set_entry(bc_row + r, c, m_bc->BC0[c * node + r]);
                            set_entry(bc_row + r, bc_row + c, m_bc->BC1[c * node + r]);
                        }
                    }

                    if ((nparam > 0) && (m_bc->BCp != nullptr)) {
                        for (ptrdiff_t q = 0; q < nparam; q++) {
                            for (ptrdiff_t r = 0; r < node; r++) {
                                set_entry(bc_row + r, p_col + q, m_bc->BCp[q * node + r]);
                            }
                        }
                    }
                }

                if ((nparam > 0) && (m_V_mm != nullptr)) {
                    for (ptrdiff_t c = 0; c < N; c++) {
                        for (ptrdiff_t q = 0; q < nparam; q++) {
                            set_entry(p_col + q, c, m_V_mm[c * nparam + q]);
                        }
                    }
                }

                return M;
            }

            void solve(const data_t *b, data_t *x)
            {
                TWIST_CXX_MARK_FUNCTION;
                ptrdiff_t i;
                data_t *v, *w, *y;
                int niters;

                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t N = size();
                const ptrdiff_t Ns = (m_nblocks + 1) * node + nparam;

                OpenBLASThreadContext __openblas_context(1);

                v = m_work;
                w = v + N;
                y = w + N;

                // factor if not already
                factor();

                // copy rhs into x
                memcpy(x, b, N * sizeof(data_t));

                // condense x
                const ptrdiff_t kblk = bsize - node;
                const int nt_s = choose_omp_threads<data_t>(m_nblocks, (double)kblk * ((double)kblk + 4.0 * (double)node), 4.0e5);
                if (nparam == 0 && nt_s > 1) {
#pragma omp parallel for private(i) num_threads(nt_s)
                    for (i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        partition.condenseVector(x, N, i);
                        // copy condensed rhs node section into subsystem RHS
                        memcpy(&v[i * node], &x[(i + 1) * bsize - node], node * sizeof(data_t));
                    }
                }
                else {
                    for (i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        partition.condenseVector(x, N, i);
                        // copy condensed rhs node section into subsystem RHS
                        memcpy(&v[i * node], &x[(i + 1) * bsize - node], node * sizeof(data_t));
                    }
                }
                // don't forget last node and parameter RHS
                memcpy(&v[Ns - node - nparam], &x[N - node - nparam], (node + nparam) * sizeof(data_t));
                // copy current RHS into backup vector y
                memcpy(y, x, N * sizeof(data_t));

                // solve subsystem Sw = v
                m_S->solve(v, w);

                // Iterative refinement is only needed when nparam > 0 (nparam == 0 cyclic reduction is exact)
                if (nparam > 0) {
                    using real_t = typename TypeOfData<data_t>::type;
                    const real_t vnorm = norm2(v, Ns);
                    if (vnorm > (real_t)0) {
                        const real_t eps = std::pow((real_t)0.5, 52);
                        const real_t atol = (real_t)Ns * eps * vnorm;
                        const real_t rhotol = eps * eps * vnorm * vnorm;
                        const real_t omegatol = eps * eps;
                        auto A_Op = [this](const data_t *in, data_t *out, size_t) {
                            sgemv(0.0, out, 1.0, in);
                            return 0;
                        };
                        auto M_Op = [this](const data_t *in, data_t *out, size_t) {
                            m_S->solve(in, out);
                            return 0;
                        };
                        TWIST::Krylov::bicgstab<decltype(A_Op), decltype(M_Op), data_t>(A_Op, M_Op, Ns, w, v, &m_work[3 * N], 10, atol, rhotol, omegatol, &niters, false);
                    }
                }

                // copy results into x
                for (i = 0; i < (m_nblocks + 1); i++) {
                    memcpy(&x[i * bsize], &w[i * node], node * sizeof(data_t));
                }
                if (nparam > 0) {
                    memcpy(&x[N - nparam], &w[Ns - nparam], nparam * sizeof(data_t));
                }

                // back substitution on final blocks and inverse column swaps
#pragma omp parallel for private(i) firstprivate(x, y, N) if (nt_s > 1) num_threads(nt_s)
                for (i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions[i];
                    partition.backsubstitute(x, y, N, i);
                }
            }

            /**
             * @brief Compute y = alpha * M^T x + beta * y (real) or alpha * M^H x + beta * y (complex).
             */
            void gemvTranspose(const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nrowA = m_partitions->bsize;
                const ptrdiff_t ncolA = nrowA + node;
                const ptrdiff_t ncolC = m_partitions->nparam;
                const ptrdiff_t N = size();
                const char *trans_op = is_complex<data_t>() ? "C" : "T";

                if (beta == data_t(0.0)) {
                    memset(y, 0, (size_t)N * sizeof(data_t));
                }
                else if (beta != data_t(1.0)) {
                    for (ptrdiff_t i = 0; i < N; i++) {
                        y[i] *= beta;
                    }
                }

                // Main collocation blocks
                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions_mm[i];
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)nrowA, (int)ncolA, alpha, partition.A, (int)nrowA, &x[i * nrowA], 1, 1.0, &y[i * nrowA], 1);
                    if (ncolC > 0) {
                        TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)nrowA, (int)ncolC, alpha, partition.C, (int)nrowA, &x[i * nrowA], 1, 1.0, &y[N - ncolC], 1);
                    }
                }

                // Boundary condition rows
                const ptrdiff_t bc_row = N - node - ncolC;
                TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)node, alpha, m_bc->BC0, (int)node, &x[bc_row], 1, 1.0, y, 1);
                TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)node, alpha, m_bc->BC1, (int)node, &x[bc_row], 1, 1.0, &y[bc_row], 1);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)ncolC, alpha, m_bc->BCp, (int)node, &x[bc_row], 1, 1.0, &y[N - ncolC], 1);
                    // Border rows
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)ncolC, (int)N, alpha, m_V_mm, (int)ncolC, &x[N - ncolC], 1, 1.0, y, 1);
                }
            }

            /**
             * @brief Solve M^T x = b (real) or M^H x = b (complex) reusing the existing tree LU factorization.
             */
            void solveTranspose(const data_t *b, data_t *x)
            {
                TWIST_CXX_MARK_FUNCTION;
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t N = size();
                const ptrdiff_t Ns = (m_nblocks + 1) * node + nparam;

                OpenBLASThreadContext __openblas_context(1);

                factor();

                auto solve_once = [&](const data_t *rhs_in, data_t *sol_out) {
                    data_t *v_adj = m_work;
                    data_t *w_adj = v_adj + N;
                    data_t *y_adj = w_adj + N;

                    // Step 1: Adjoint of backsubstitute (U^{-H})
                    for (ptrdiff_t i = 0; i < (m_nblocks + 1); i++) {
                        memcpy(&v_adj[i * node], &rhs_in[i * bsize], (size_t)node * sizeof(data_t));
                    }
                    if (nparam > 0) {
                        memcpy(&v_adj[Ns - nparam], &rhs_in[N - nparam], (size_t)nparam * sizeof(data_t));
                    }
                    for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                        m_partitions[i].condenseTranspose(rhs_in, y_adj, v_adj, Ns, i);
                    }

                    // Step 2: Adjoint subsystem solve
                    m_S->solveTranspose(v_adj, w_adj);

                    // Step 3: Adjoint of condenseVector (L^{-H})
                    memcpy(&sol_out[N - node - nparam], &w_adj[Ns - node - nparam], (size_t)(node + nparam) * sizeof(data_t));
                    const ptrdiff_t kblk = bsize - node;
                    const int nt_s = choose_omp_threads<data_t>(m_nblocks, (double)kblk * ((double)kblk + 4.0 * (double)node), 4.0e5);
#pragma omp parallel for if (nt_s > 1) num_threads(nt_s)
                    for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                        m_partitions[i].backsubstituteTranspose(sol_out, y_adj, w_adj, Ns, i);
                    }
                };

                solve_once(b, x);

                // Optional 1-2 steps of iterative refinement when nparam > 0 for machine-precision adjoints
                if (nparam > 0) {
                    using real_t = typename TypeOfData<data_t>::type;
                    const real_t bnorm = norm2(b, (size_t)N);
                    if (bnorm > (real_t)0) {
                        data_t *res = &m_work[3 * N];
                        data_t *dx = res + N;
                        for (int ref = 0; ref < 2; ref++) {
                            memcpy(res, b, (size_t)N * sizeof(data_t));
                            gemvTranspose(1.0, res, -1.0, x);
                            const real_t rnorm = norm2(res, (size_t)N);
                            if (rnorm <= (real_t)1e-13 * bnorm) {
                                break;
                            }
                            solve_once(res, dx);
                            for (ptrdiff_t i = 0; i < N; i++) {
                                x[i] += dx[i];
                            }
                        }
                    }
                }
            }

            ptrdiff_t getLWork(const ptrdiff_t nrhs = 1) const
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t M = size();
                const ptrdiff_t N = (m_nblocks + 1) * node + nparam;
                const ptrdiff_t base = std::max(10 * N + 3 * M, 5 * M);
                if (nrhs > 1 && nparam > 0) {
                    using fake_t = int (*)(const data_t *, data_t *, size_t, size_t);
                    int lwork = -1;
                    TWIST::Krylov::block_bicgstab<fake_t, fake_t, data_t>(NULL, NULL, size(), nrhs, NULL, NULL, NULL, lwork, 0, 0.0, 0.0, NULL, false);
                    return nrhs * base + lwork;
                }
                return nrhs * base;
            }

            void solve(const data_t *b, data_t *x, const ptrdiff_t nrhs)
            {
                ptrdiff_t i;
                data_t *v, *w, *y;
                int niters;

                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t N = size();
                const ptrdiff_t Ns = (m_nblocks + 1) * node + nparam;
                OpenBLASThreadContext __openblas_context(1);

                if (nrhs == 1) {
                    // block bicgstab will probably fail for nrhs = 1
                    return solve(b, x);
                }

                resizeWork(nrhs);

                v = m_work;
                w = v + N * nrhs;
                y = w + N * nrhs;

                // factor if not already
                factor();

                // copy rhs into x
                memcpy(x, b, nrhs * N * sizeof(data_t));

                // condense x
                const ptrdiff_t kblk = bsize - node;
                const int nt_sb = choose_omp_threads<data_t>(m_nblocks, (double)nrhs * (double)kblk * ((double)kblk + 4.0 * (double)node), 4.0e5);
                if (nparam == 0 && nt_sb > 1) {
#pragma omp parallel for private(i) num_threads(nt_sb)
                    for (i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        partition.condenseVector(nrhs, x, N, i);
                        // copy condensed rhs node section into subsystem RHS
                        lacpy("A", node, nrhs, &x[(i + 1) * bsize - node], N, &v[i * node], Ns);
                    }
                }
                else {
                    for (i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        partition.condenseVector(nrhs, x, N, i);
                        // copy condensed rhs node section into subsystem RHS
                        lacpy("A", node, nrhs, &x[(i + 1) * bsize - node], N, &v[i * node], Ns);
                    }
                }
                // don't forget last node and parameter RHS
                lacpy("A", node + nparam, nrhs, &x[N - node - nparam], N, &v[Ns - node - nparam], Ns);
                // copy current RHS into backup vector y
                memcpy(y, x, nrhs * N * sizeof(data_t));

                // solve subsystem Sw = v
                m_S->solve(v, w, nrhs);

                if (nparam > 0) {
                    using real_t = typename TypeOfData<data_t>::type;
                    const real_t eps = std::pow((real_t)0.5, 52);
                    int lwork = (int)(getLWork(nrhs) - 3 * N * nrhs);
                    auto A_Op = [this](const data_t *in, data_t *out, size_t, size_t nrhs) {
                        sgemm(nrhs, 0.0, out, 1.0, in);
                        return 0;
                    };
                    auto M_Op = [this](const data_t *in, data_t *out, size_t, size_t nrhs) {
                        m_S->solve(in, out, nrhs);
                        return 0;
                    };
                    for (i = 0; i < nrhs; i += 32) {
                        const int blk = std::min<int>(32, (int)(nrhs - i));
                        const real_t vnorm = norm2(&v[i * Ns], (size_t)blk * (size_t)Ns);
                        if (vnorm > (real_t)0) {
                            TWIST::Krylov::block_bicgstab<decltype(A_Op), decltype(M_Op), data_t>(A_Op, M_Op, Ns, blk, &w[i * Ns], &v[i * Ns], &m_work[3 * N * nrhs], lwork, 10, (real_t)Ns * eps * vnorm, eps * eps * vnorm * vnorm, &niters, false);
                        }
                    }
                }

                // copy results into x
                for (i = 0; i < (m_nblocks + 1); i++) {
                    lacpy("A", node, nrhs, &w[i * node], Ns, &x[i * bsize], N);
                }
                if (nparam > 0) {
                    lacpy("A", nparam, nrhs, &w[Ns - nparam], Ns, &x[N - nparam], N);
                }

                // back substitution on final blocks and inverse column swaps
#pragma omp parallel for private(i) if (nt_sb > 1) num_threads(nt_sb)
                for (i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions[i];
                    partition.backsubstitute(nrhs, x, y, N, i);
                }
            }

            void gemv(const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                Partition<data_t> *partition;
                int nrowA, ncolA, ncolC, node;
                ptrdiff_t i, N;

                node = m_partitions->node;
                nrowA = m_partitions->bsize;
                ncolA = nrowA + node;
                ncolC = m_partitions->nparam;

                N = size();

                // main blocks
                for (i = 0; i < m_nblocks; i++) {
                    partition = &m_partitions_mm[i];
                    TWIST::ColMat::linalg::gemv<data_t>("N", nrowA, ncolA, alpha, partition->A, nrowA, &x[i * nrowA], 1, beta, &y[i * nrowA], 1);
                    if (ncolC > 0) {
                        TWIST::ColMat::linalg::gemv<data_t>("N", nrowA, ncolC, alpha, partition->C, nrowA, &x[N - ncolC], 1, 1.0, &y[i * nrowA], 1);
                    }
                }

                // boundary conditions
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC0, node, x, 1, beta, &y[N - node - ncolC], 1);
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC1, node, &x[N - node - ncolC], 1, 1.0, &y[N - node - ncolC], 1);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, ncolC, alpha, m_bc->BCp, node, &x[N - ncolC], 1, 1.0, &y[N - node - ncolC], 1);

                    // last rows
                    TWIST::ColMat::linalg::gemv<data_t>("N", ncolC, N, alpha, m_V_mm, ncolC, x, 1, beta, &y[N - ncolC], 1);
                }
            }

            void gemm(const ptrdiff_t nrhs, const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                Partition<data_t> *partition;
                int nrowA, ncolA, ncolC, node;
                ptrdiff_t i, N, bc_idx;

                node = m_partitions->node;
                nrowA = m_partitions->bsize;
                ncolA = nrowA + node;
                ncolC = m_partitions->nparam;

                N = size();
                bc_idx = N - node - ncolC;

                // main blocks
                for (i = 0; i < m_nblocks; i++) {
                    partition = &m_partitions_mm[i];
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", nrowA, nrhs, ncolA, alpha, partition->A, nrowA, &x[i * nrowA], N, beta, &y[i * nrowA], N);
                    if (ncolC > 0) {
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nrowA, nrhs, ncolC, alpha, partition->C, nrowA, &x[N - ncolC], N, 1.0, &y[i * nrowA], N);
                    }
                }

                // boundary conditions
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, m_bc->BC0, node, x, N, beta, &y[bc_idx], N);
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, m_bc->BC1, node, &x[bc_idx], N, 1.0, &y[bc_idx], N);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, ncolC, alpha, m_bc->BCp, node, &x[N - ncolC], N, 1.0, &y[bc_idx], N);

                    // last rows
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", ncolC, nrhs, N, alpha, m_V_mm, ncolC, x, N, beta, &y[N - ncolC], N);
                }
            }

            void sgemv(const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                Partition<data_t> *partition;
                const data_t *x0, *x1, *xp;
                int node, ldX, nparam;
                ptrdiff_t i, N;

                node = m_partitions->node;
                ldX = m_partitions->ldA();
                nparam = m_partitions->nparam;

                N = (m_nblocks + 1) * node + nparam;
                xp = &x[N - nparam];

                // main blocks
                for (i = 0; i < m_nblocks; i++) {
                    partition = &m_partitions[i];
                    x0 = &x[(i + 0) * node];
                    x1 = &x[(i + 1) * node];

                    TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, partition->ALs(), ldX, x0, 1, beta, &y[i * node], 1);
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, partition->ARs(), ldX, x1, 1, 1.0, &y[i * node], 1);
                    if (nparam > 0) {
                        TWIST::ColMat::linalg::gemv<data_t>("N", node, nparam, alpha, partition->Cs(), ldX, xp, 1, 1.0, &y[i * node], 1);
                    }
                }

                // boundary conditions
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC0, node, x, 1, beta, &y[N - node - nparam], 1);
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC1, node, &x[N - node - nparam], 1, 1.0, &y[N - node - nparam], 1);
                if (nparam > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, nparam, alpha, m_bc->BCp, node, &x[N - nparam], 1, 1.0, &y[N - node - nparam], 1);

                    // last rows
                    for (i = 0; i < nparam; i++) {
                        y[N - nparam + i] *= beta;
                    }
                    for (i = 0; i < (m_nblocks + 1); i++) {
                        TWIST::ColMat::linalg::gemv<data_t>("N", nparam, node, alpha, &m_prows[i * ldX * nparam], nparam, &x[i * node], 1, 1.0, &y[N - nparam], 1);
                    }
                    TWIST::ColMat::linalg::gemv<data_t>("N", nparam, nparam, alpha, m_D, nparam, &x[N - nparam], 1, 1.0, &y[N - nparam], 1);
                }
            }

            void sgemm(const ptrdiff_t nrhs, const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                Partition<data_t> *partition;
                const data_t *x0, *x1, *xp;
                int node, ldX, nparam;
                ptrdiff_t i, N;

                node = m_partitions->node;
                ldX = m_partitions->ldA();
                nparam = m_partitions->nparam;

                N = (m_nblocks + 1) * node + nparam;
                xp = &x[N - nparam];

                // main blocks
                for (i = 0; i < m_nblocks; i++) {
                    partition = &m_partitions[i];
                    x0 = &x[(i + 0) * node];
                    x1 = &x[(i + 1) * node];

                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, partition->ALs(), ldX, x0, N, beta, &y[i * node], N);
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, partition->ARs(), ldX, x1, N, 1.0, &y[i * node], N);
                    if (nparam > 0) {
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, nparam, alpha, partition->Cs(), ldX, xp, N, 1.0, &y[i * node], N);
                    }
                }

                // boundary conditions
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, m_bc->BC0, node, x, N, beta, &y[N - node - nparam], N);
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, node, alpha, m_bc->BC1, node, &x[N - node - nparam], N, 1.0, &y[N - node - nparam], N);
                if (nparam > 0) {
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, nrhs, nparam, alpha, m_bc->BCp, node, &x[N - nparam], N, 1.0, &y[N - node - nparam], N);

                    // last rows
                    for (i = 0; i < (m_nblocks + 1); i++) {
                        data_t current_beta = (i == 0) ? beta : 1.0;
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, nrhs, node, alpha, &m_prows[i * ldX * nparam], nparam, &x[i * node], N, current_beta, &y[N - nparam], N);
                    }
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, nrhs, nparam, alpha, m_D, nparam, &x[N - nparam], N, 1.0, &y[N - nparam], N);
                }
            }
        };
    } // namespace internal

    typedef internal::CollocationMatrix<double> Matrix;
    typedef internal::CollocationMatrix<std::complex<double>> ComplexMatrix;

    typedef BoundaryConditionsBlocks<double> BoundaryConditions;
    typedef BoundaryConditionsBlocks<std::complex<double>> ComplexBoundaryConditions;
} // namespace TWIST::ColMat