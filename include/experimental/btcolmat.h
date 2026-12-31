#pragma once

#include "colmat/tcolmat.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <type_traits>
#include <utility>

namespace TWIST::Experimental::BranchColMat
{
    using TWIST::ColMat::BoundaryConditionsBlocks;

    namespace internal
    {
        using namespace TWIST::ColMat::linalg;
        using TWIST::ColMat::internal::FinalBlock;
        using TWIST::ColMat::internal::Partition;

        /**
         * @brief Status bitmask flags for BranchCollocationMatrix state tracking.
         */
        enum BranchMatrixFlags : uint64_t
        {
            FLAG_NONE = 0,
            FLAG_FACTORED = 1ULL << 0,
            FLAG_KEEP_MM = 1ULL << 1
        };

        /**
         * @brief Mode for choosing the number of parallel branches.
         */
        enum BranchCountMode : ptrdiff_t
        {
            BRANCHES_AUTO = 0,
            BRANCH_OVERSUB_FACTOR = 4
        };

        /**
         * @brief Thresholds for dispatching small/skinny BLAS ops to lock-free inline C++ kernels.
         *
         * OpenBLAS acquires an internal global mutex inside blas_memory_alloc() on each call,
         * which severely bottlenecks multi-threaded scaling when many threads call dger_/dtrsm_/
         * dgemm_/dgemv_ on small blocks (e.g. fhn with node=3, bsize=33). Handling small blocks
         * with portable, auto-vectorized C++ loops eliminates lock contention completely while
         * still delegating large BLAS-3 GEMM/TRSM panels to OpenBLAS.
         */
        enum LockFreeBlasThresholds : ptrdiff_t
        {
            LOCKFREE_GEMV_MAX_ELEMS = 4096,
            LOCKFREE_TRSM_MAX_ELEMS = 256,
            LOCKFREE_GEMM_MAX_FLOPS = 4096,
            GETRP3_PANEL_SIZE = 32
        };

        /**
         * @brief Lock-free column-major rank-1 update A += alpha * x * y^T (stride incx = 1).
         */
        template <typename data_t>
        inline void bt_ger(const ptrdiff_t m, const ptrdiff_t n, const data_t alpha, const RP(data_t) x, const RP(data_t) y, const ptrdiff_t incy, RP(data_t) A, const ptrdiff_t ldA)
        {
            for (ptrdiff_t j = 0; j < n; j++) {
                const data_t yj = alpha * y[j * incy];
                if (yj != data_t(0.0)) {
                    RP(data_t) Aj = &A[j * ldA];
                    for (ptrdiff_t i = 0; i < m; i++) {
                        Aj[i] += yj * x[i];
                    }
                }
            }
        }

        /**
         * @brief Lock-free column-major GEMV for small/medium blocks; falls back to BLAS for large blocks.
         */
        template <typename data_t>
        inline void bt_gemv(const char *trans, const ptrdiff_t m, const ptrdiff_t n, const data_t alpha, const RP(data_t) A, const ptrdiff_t ldA, const RP(data_t) x, const data_t beta, RP(data_t) y)
        {
            if (m == 0 || n == 0) {
                return;
            }
            if (m * n <= LOCKFREE_GEMV_MAX_ELEMS) {
                const bool no_trans = (trans[0] == 'N' || trans[0] == 'n');
                if (no_trans) {
                    if (beta == data_t(0.0)) {
                        for (ptrdiff_t i = 0; i < m; i++) {
                            y[i] = data_t(0.0);
                        }
                    }
                    else if (beta != data_t(1.0)) {
                        for (ptrdiff_t i = 0; i < m; i++) {
                            y[i] *= beta;
                        }
                    }
                    for (ptrdiff_t j = 0; j < n; j++) {
                        const data_t xj = alpha * x[j];
                        if (xj != data_t(0.0)) {
                            const data_t *Aj = &A[j * ldA];
                            for (ptrdiff_t i = 0; i < m; i++) {
                                y[i] += xj * Aj[i];
                            }
                        }
                    }
                }
                else {
                    const bool conj_op = (trans[0] == 'C' || trans[0] == 'c');
                    for (ptrdiff_t j = 0; j < n; j++) {
                        const data_t *Aj = &A[j * ldA];
                        data_t sum = data_t(0.0);
                        if constexpr (is_complex<data_t>()) {
                            if (conj_op) {
                                for (ptrdiff_t i = 0; i < m; i++) {
                                    sum += std::conj(Aj[i]) * x[i];
                                }
                            }
                            else {
                                for (ptrdiff_t i = 0; i < m; i++) {
                                    sum += Aj[i] * x[i];
                                }
                            }
                        }
                        else {
                            (void)conj_op;
                            for (ptrdiff_t i = 0; i < m; i++) {
                                sum += Aj[i] * x[i];
                            }
                        }
                        y[j] = (beta == data_t(0.0)) ? (alpha * sum) : (beta * y[j] + alpha * sum);
                    }
                }
                return;
            }
            TWIST::ColMat::linalg::gemv<data_t>(trans, (int)m, (int)n, alpha, A, (int)ldA, x, 1, beta, y, 1);
        }

        /**
         * @brief Lock-free column-major TRSM for small/skinny blocks; falls back to BLAS for large panels.
         */
        template <typename data_t>
        inline void bt_trsm(const char *side, const char *uplo, const char *transa, const char *diag, const ptrdiff_t m, const ptrdiff_t n, const data_t alpha, const RP(data_t) A, const ptrdiff_t ldA, RP(data_t) B, const ptrdiff_t ldB)
        {
            if (m == 0 || n == 0) {
                return;
            }
            const bool no_trans = (transa[0] == 'N' || transa[0] == 'n');
            if (no_trans && (n == 1 || (m * n <= LOCKFREE_TRSM_MAX_ELEMS))) {
                const bool left = (side[0] == 'L' || side[0] == 'l');
                const bool lower = (uplo[0] == 'L' || uplo[0] == 'l');
                const bool unit = (diag[0] == 'U' || diag[0] == 'u');
                if (alpha != data_t(1.0)) {
                    for (ptrdiff_t j = 0; j < n; j++) {
                        RP(data_t) Bj = &B[j * ldB];
                        for (ptrdiff_t i = 0; i < m; i++) {
                            Bj[i] *= alpha;
                        }
                    }
                }
                if (left) {
                    if (lower) {
                        for (ptrdiff_t j = 0; j < n; j++) {
                            RP(data_t) Bj = &B[j * ldB];
                            for (ptrdiff_t k = 0; k < m; k++) {
                                const data_t xk = unit ? Bj[k] : (Bj[k] /= A[k * ldA + k]);
                                if (xk != data_t(0.0)) {
                                    const data_t *Ak = &A[k * ldA];
                                    for (ptrdiff_t i = k + 1; i < m; i++) {
                                        Bj[i] -= Ak[i] * xk;
                                    }
                                }
                            }
                        }
                    }
                    else {
                        for (ptrdiff_t j = 0; j < n; j++) {
                            RP(data_t) Bj = &B[j * ldB];
                            for (ptrdiff_t k = m - 1; k >= 0; k--) {
                                const data_t xk = unit ? Bj[k] : (Bj[k] /= A[k * ldA + k]);
                                if (xk != data_t(0.0)) {
                                    const data_t *Ak = &A[k * ldA];
                                    for (ptrdiff_t i = 0; i < k; i++) {
                                        Bj[i] -= Ak[i] * xk;
                                    }
                                }
                            }
                        }
                    }
                }
                else {
                    if (!lower) {
                        for (ptrdiff_t k = 0; k < n; k++) {
                            RP(data_t) Bk = &B[k * ldB];
                            if (!unit) {
                                const data_t inv_akk = data_t(1.0) / A[k * ldA + k];
                                for (ptrdiff_t i = 0; i < m; i++) {
                                    Bk[i] *= inv_akk;
                                }
                            }
                            for (ptrdiff_t j = k + 1; j < n; j++) {
                                const data_t akj = A[j * ldA + k];
                                if (akj != data_t(0.0)) {
                                    RP(data_t) Bj = &B[j * ldB];
                                    for (ptrdiff_t i = 0; i < m; i++) {
                                        Bj[i] -= akj * Bk[i];
                                    }
                                }
                            }
                        }
                    }
                    else {
                        for (ptrdiff_t k = n - 1; k >= 0; k--) {
                            RP(data_t) Bk = &B[k * ldB];
                            if (!unit) {
                                const data_t inv_akk = data_t(1.0) / A[k * ldA + k];
                                for (ptrdiff_t i = 0; i < m; i++) {
                                    Bk[i] *= inv_akk;
                                }
                            }
                            for (ptrdiff_t j = 0; j < k; j++) {
                                const data_t akj = A[j * ldA + k];
                                if (akj != data_t(0.0)) {
                                    RP(data_t) Bj = &B[j * ldB];
                                    for (ptrdiff_t i = 0; i < m; i++) {
                                        Bj[i] -= akj * Bk[i];
                                    }
                                }
                            }
                        }
                    }
                }
                return;
            }
            TWIST::ColMat::linalg::trsm<data_t>(side, uplo, transa, diag, (int)m, (int)n, alpha, A, (int)ldA, B, (int)ldB);
        }

        /**
         * @brief Lock-free column-major GEMM for small/skinny blocks; falls back to BLAS for large blocks.
         */
        template <typename data_t>
        inline void bt_gemm(const char *transa, const char *transb, const ptrdiff_t m, const ptrdiff_t n, const ptrdiff_t k, const data_t alpha, const RP(data_t) A, const ptrdiff_t ldA, const RP(data_t) B, const ptrdiff_t ldB, const data_t beta, RP(data_t) C, const ptrdiff_t ldC)
        {
            if (m == 0 || n == 0) {
                return;
            }
            const bool ta_n = (transa[0] == 'N' || transa[0] == 'n');
            const bool tb_n = (transb[0] == 'N' || transb[0] == 'n');
            if (n == 1 && tb_n) {
                const ptrdiff_t m_mat = ta_n ? m : k;
                const ptrdiff_t n_mat = ta_n ? k : m;
                bt_gemv<data_t>(transa, m_mat, n_mat, alpha, A, ldA, B, beta, C);
                return;
            }
            if (ta_n && tb_n && (m * n * k <= LOCKFREE_GEMM_MAX_FLOPS)) {
                for (ptrdiff_t j = 0; j < n; j++) {
                    RP(data_t) Cj = &C[j * ldC];
                    if (beta == data_t(0.0)) {
                        for (ptrdiff_t i = 0; i < m; i++) {
                            Cj[i] = data_t(0.0);
                        }
                    }
                    else if (beta != data_t(1.0)) {
                        for (ptrdiff_t i = 0; i < m; i++) {
                            Cj[i] *= beta;
                        }
                    }
                    const data_t *Bj = &B[j * ldB];
                    for (ptrdiff_t l = 0; l < k; l++) {
                        const data_t blj = alpha * Bj[l];
                        if (blj != data_t(0.0)) {
                            const data_t *Al = &A[l * ldA];
                            for (ptrdiff_t i = 0; i < m; i++) {
                                Cj[i] += blj * Al[i];
                            }
                        }
                    }
                }
                return;
            }
            TWIST::ColMat::linalg::gemm<data_t>(transa, transb, (int)m, (int)n, (int)k, alpha, A, (int)ldA, B, (int)ldB, beta, C, (int)ldC);
        }

        /**
         * @brief Lock-free blocked rook-pivoted LU factorization (identical algorithm to getrp3,
         *        using lock-free bt_ger / bt_trsm / bt_gemm to eliminate OpenBLAS mutex contention).
         */
        template <typename data_t, const ptrdiff_t block_size = GETRP3_PANEL_SIZE>
        inline void bt_getrp3(const ptrdiff_t n, const ptrdiff_t m, RP(data_t) A, const ptrdiff_t ldA, int *ipiv, int *jpiv)
        {
            const ptrdiff_t minnm = std::min(n, m);

            for (ptrdiff_t l = 0; l < minnm; l += block_size) {
                const ptrdiff_t ncols = std::min(block_size, m - l);

                for (ptrdiff_t i = l; i < l + ncols; i++) {
                    ptrdiff_t imax = 0, jmax = 0;
                    larook(n - i, l + ncols - i, &A[i * (ldA + 1)], ldA, &imax, &jmax);
                    imax += i;
                    jmax += i;

                    assert(imax < n);
                    assert(jmax < m);
                    ipiv[i] = (int)imax;
                    jpiv[i] = (int)jmax;

                    if (imax != i) {
                        for (ptrdiff_t j = l; j < l + ncols; j++) {
                            std::swap(A[j * ldA + i], A[j * ldA + imax]);
                        }
                    }
                    if (jmax != i) {
                        for (ptrdiff_t j = 0; j < n; j++) {
                            std::swap(A[i * ldA + j], A[jmax * ldA + j]);
                        }
                    }

                    const data_t aii = A[i * (ldA + 1)];
                    if (aii == data_t(0.0)) {
                        continue;
                    }

                    const data_t inv_aii = data_t(1.0) / aii;
                    for (ptrdiff_t j = i + 1; j < n; j++) {
                        A[i * ldA + j] *= inv_aii;
                    }
                    if (i < (l + ncols - 1)) {
                        bt_ger<data_t>(n - i - 1, l + ncols - i - 1, data_t(-1.0), &A[i * ldA + i + 1], &A[(i + 1) * ldA + i], ldA, &A[(i + 1) * (ldA + 1)], ldA);
                    }
                }

                // Swap rows before window
                laswpr((int)l, A, (int)ldA, (int)l, (int)(l + ncols), ipiv, -1);

                if ((l + ncols) == m) {
                    continue;
                }

                // Swap rows after window
                laswpr((int)(m - l - ncols), &A[(l + ncols) * ldA], (int)ldA, (int)l, (int)(l + ncols), ipiv, -1);

                // Trailing panel TRSM and Schur GEMM
                bt_trsm<data_t>("L", "L", "N", "U", ncols, m - ncols - l, data_t(1.0), &A[l * (ldA + 1)], ldA, &A[(l + ncols) * ldA + l], ldA);
                bt_gemm<data_t>("N", "N", n - l - ncols, m - l - ncols, ncols, data_t(-1.0), &A[l * ldA + l + ncols], ldA, &A[(l + ncols) * ldA + l], ldA, data_t(1.0), &A[(l + ncols) * (ldA + 1)], ldA);
            }
        }

        /**
         * @brief Lock-free partition condensation (identical math to Partition::condense,
         *        eliminating OpenBLAS mutex contention on small/medium blocks).
         */
        template <typename data_t>
        inline void bt_condense(Partition<data_t> &part)
        {
            const ptrdiff_t bsize = part.bsize;
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t len = bsize - node;
            data_t *LU = &part.A[bsize * node];

            if (bsize == (2 * node)) {
                geluf("C", bsize, len, LU, bsize, part.ipiv, part.jpiv);
            }
            else {
                bt_getrp3(bsize, len, LU, bsize, part.ipiv, part.jpiv);
            }

            laswpr((int)node, part.A, (int)bsize, 0, (int)len, part.ipiv, 1);
            laswpr((int)node, &part.A[bsize * bsize], (int)bsize, 0, (int)len, part.ipiv, 1);
            if (nparam > 0) {
                laswpr((int)nparam, part.C, (int)bsize, 0, (int)len, part.ipiv, 1);
                laswpc((int)nparam, &part.B[node * nparam], (int)nparam, 0, (int)len, part.jpiv, 1);
            }

            bt_trsm<data_t>("L", "L", "N", "U", len, node, data_t(1.0), LU, bsize, part.A, bsize);
            bt_gemm<data_t>("N", "N", node, node, len, data_t(-1.0), &LU[len], bsize, part.A, bsize, data_t(1.0), &part.A[len], bsize);

            bt_trsm<data_t>("L", "L", "N", "U", len, node, data_t(1.0), LU, bsize, &part.A[bsize * bsize], bsize);
            bt_gemm<data_t>("N", "N", node, node, len, data_t(-1.0), &LU[len], bsize, &part.A[bsize * bsize], bsize, data_t(1.0), &part.A[bsize * bsize + len], bsize);

            if (nparam > 0) {
                bt_trsm<data_t>("L", "L", "N", "U", len, nparam, data_t(1.0), LU, bsize, part.C, bsize);
                bt_gemm<data_t>("N", "N", node, nparam, len, data_t(-1.0), &LU[len], bsize, part.C, bsize, data_t(1.0), &part.C[len], bsize);

                bt_trsm<data_t>("R", "U", "N", "N", nparam, len, data_t(1.0), LU, bsize, &part.B[node * nparam], nparam);
                bt_gemm<data_t>("N", "N", nparam, nparam, len, data_t(-1.0), &part.B[node * nparam], nparam, part.C, bsize, data_t(0.0), part.D, nparam);
                bt_gemm<data_t>("N", "N", nparam, node, len, data_t(-1.0), &part.B[node * nparam], nparam, part.A, bsize, data_t(0.0), part.B, nparam);
                bt_gemm<data_t>("N", "N", nparam, node, len, data_t(-1.0), &part.B[node * nparam], nparam, &part.A[bsize * bsize], bsize, data_t(0.0), &part.B[bsize * nparam], nparam);
            }
        }

        /**
         * @brief Descriptor for one internal binary-tree merge node in post-order.
         *
         * A contiguous range of intervals [lo, hi) with (hi - lo) >= 2 is split at
         * mid = lo + (hi - lo) / 2. Child indices follow the convention:
         *   - idx < 0  : leaf interval at local index (-idx - 1)
         *   - idx >= 0 : internal merge node at local index idx
         *
         * Because nodes are emitted in post-order (children always precede parent),
         * factorization and forward sweeps are simple forward loops, and
         * backsubstitution is a simple reverse loop.
         */
        struct MergeNode
        {
            int32_t left;
            int32_t right;
            int32_t lo;
            int32_t mid;
            int32_t hi;
        };

        /**
         * @brief Build a balanced post-order binary merge tree over [lo, hi).
         *
         * @param lo    Inclusive start leaf index.
         * @param hi    Exclusive end leaf index.
         * @param nodes Output array of MergeNode (must have room for hi - lo - 1 entries).
         * @param count Running count of emitted internal nodes (updated in-place).
         * @return Node index: negative (-(leaf + 1)) for a leaf, non-negative for an internal node.
         */
        inline int32_t build_postorder_tree(const int32_t lo, const int32_t hi, MergeNode *nodes, int32_t &count)
        {
            if (hi - lo == 1) {
                return -(lo + 1);
            }
            const int32_t mid = lo + (hi - lo) / 2;
            const int32_t left_idx = build_postorder_tree(lo, mid, nodes, count);
            const int32_t right_idx = build_postorder_tree(mid, hi, nodes, count);
            const int32_t my_idx = count++;
            nodes[my_idx].left = left_idx;
            nodes[my_idx].right = right_idx;
            nodes[my_idx].lo = lo;
            nodes[my_idx].mid = mid;
            nodes[my_idx].hi = hi;
            return my_idx;
        }

        /**
         * @brief Compact, MPI-serializable summary of a reduced subdomain (branch).
         *
         * After a branch (or MPI rank) eliminates all of its interior collocation stages
         * and interior grid nodes, its entire contribution to the global linear system
         * reduces to one flat contiguous buffer containing:
         *   - AL  (node x node)      : coefficient of left interface node y_{start}
         *   - AR  (node x node)      : coefficient of right interface node y_{end}
         *   - C   (node x nparam)    : coefficient of global parameters p
         *   - dBL (nparam x node)    : Schur complement update to parameter rows on y_{start}
         *   - dBR (nparam x node)    : Schur complement update to parameter rows on y_{end}
         *   - dD  (nparam x nparam)  : Schur complement update to parameter rows on p
         *
         * Total payload size is O(node^2 + node * nparam + nparam^2), completely
         * independent of the number of collocation intervals M. In a distributed-memory
         * implementation, this buffer is the single message exchanged per rank during
         * factorization fan-in.
         */
        template <typename data_t>
        struct SubdomainSummary
        {
            data_t *data = nullptr;
            data_t *AL = nullptr;
            data_t *AR = nullptr;
            data_t *C = nullptr;
            data_t *dBL = nullptr;
            data_t *dBR = nullptr;
            data_t *dD = nullptr;
            ptrdiff_t node = 0;
            ptrdiff_t nparam = 0;
            ptrdiff_t cap_elems = 0;

            SubdomainSummary() = default;
            SubdomainSummary(const SubdomainSummary &) = delete;
            SubdomainSummary &operator=(const SubdomainSummary &) = delete;

            ~SubdomainSummary()
            {
                if (data != nullptr) {
                    free(data);
                    data = nullptr;
                }
            }

            /**
             * @brief Total number of scalar elements in the contiguous summary payload.
             */
            static ptrdiff_t payloadElems(const ptrdiff_t n, const ptrdiff_t np)
            {
                return 2 * n * n + 3 * n * np + np * np;
            }

            /**
             * @brief Reserve contiguous storage and set sub-block pointers.
             */
            void reserve(const ptrdiff_t new_node, const ptrdiff_t new_nparam)
            {
                const ptrdiff_t needed = payloadElems(new_node, new_nparam);
                if (needed > cap_elems) {
                    data = (data_t *)realloc(data, (size_t)needed * sizeof(data_t));
                    cap_elems = needed;
                }
                node = new_node;
                nparam = new_nparam;
                AL = data;
                AR = AL + node * node;
                C = AR + node * node;
                dBL = C + node * nparam;
                dBR = dBL + nparam * node;
                dD = dBR + nparam * node;
            }
        };

        /**
         * @brief Lightweight non-owning view of a reduced block (AL, AR, C, dBL, dBR, dD).
         *
         * Allows uniform merging of leaves, internal merge nodes, and SubdomainSummary
         * buffers without intermediate copies.
         */
        template <typename data_t>
        struct ReducedBlockView
        {
            const data_t *AL = nullptr;
            const data_t *AR = nullptr;
            const data_t *C = nullptr;
            const data_t *dBL = nullptr;
            const data_t *dBR = nullptr;
            const data_t *dD = nullptr;
            ptrdiff_t ldA = 0;
        };

        /**
         * @brief Assemble a 2*node merge partition from left and right reduced blocks,
         *        condense it, and accumulate Schur parameter deltas into out_dBL/out_dBR/out_dD.
         *
         * Eliminates the shared middle interface node `mid` between left [lo, mid) and
         * right [mid, hi). When nparam > 0, the middle parameter-row coefficient is:
         *     B_mid = V_node(mid) + left.dBR + right.dBL
         */
        template <typename data_t>
        inline void merge_and_condense(Partition<data_t> &part, const ReducedBlockView<data_t> &left, const ReducedBlockView<data_t> &right, const data_t *V_node_mid, data_t *out_dBL, data_t *out_dBR, data_t *out_dD)
        {
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t ld = part.ldA(); // 2 * node

            memset(part.A, 0, (size_t)TWIST::ColMat::internal::memory_chunk_size<data_t>(ld, node, nparam));

            // Top-left (rows 0..node-1): AL_1 at cols 0..node-1, AR_1 at cols node..2*node-1
            lacpy<data_t>("A", (int)node, (int)node, left.AL, (int)left.ldA, part.A, (int)ld);
            lacpy<data_t>("A", (int)node, (int)node, left.AR, (int)left.ldA, &part.A[node * ld], (int)ld);

            // Bottom-right (rows node..2*node-1): AL_2 at cols node..2*node-1, AR_2 at cols 2*node..3*node-1
            lacpy<data_t>("A", (int)node, (int)node, right.AL, (int)right.ldA, &part.A[node * (ld + 1)], (int)ld);
            lacpy<data_t>("A", (int)node, (int)node, right.AR, (int)right.ldA, &part.A[ld * ld + node], (int)ld);

            if (nparam > 0) {
                lacpy<data_t>("A", (int)node, (int)nparam, left.C, (int)left.ldA, part.C, (int)ld);
                lacpy<data_t>("A", (int)node, (int)nparam, right.C, (int)right.ldA, &part.C[node], (int)ld);

                // Assemble B_mid = V_node_mid + left.dBR + right.dBL into &part.B[node * nparam]
                data_t *B_mid = &part.B[node * nparam];
                const ptrdiff_t bn = node * nparam;
                if (V_node_mid != nullptr) {
                    for (ptrdiff_t q = 0; q < bn; q++) {
                        B_mid[q] = V_node_mid[q] + left.dBR[q] + right.dBL[q];
                    }
                }
                else {
                    for (ptrdiff_t q = 0; q < bn; q++) {
                        B_mid[q] = left.dBR[q] + right.dBL[q];
                    }
                }
            }

            bt_condense(part);

            if (nparam > 0) {
                const ptrdiff_t bn = node * nparam;
                const ptrdiff_t dn = nparam * nparam;
                const data_t *pBL = part.B;
                const data_t *pBR = &part.B[ld * nparam];
                const data_t *pD = part.D;
                for (ptrdiff_t q = 0; q < bn; q++) {
                    out_dBL[q] = left.dBL[q] + pBL[q];
                    out_dBR[q] = right.dBR[q] + pBR[q];
                }
                for (ptrdiff_t q = 0; q < dn; q++) {
                    out_dD[q] = left.dD[q] + right.dD[q] + pD[q];
                }
            }
        }

        /**
         * @brief Apply forward elimination L^{-1} P of one partition to a local RHS block.
         *
         * @param part    Factored Partition (leaf or 2*node merge).
         * @param y_local Input/output RHS block of shape (bsize x nrhs), leading dimension ldy.
         *                On exit, rows [0 .. len-1] hold the reduced top RHS for backsubstitution
         *                and rows [len .. bsize-1] hold the condensed node equation RHS.
         * @param ldy     Leading dimension of y_local.
         * @param dFp     Thread-local parameter RHS accumulator (nparam x nrhs), ld = nparam.
         * @param nrhs    Number of right-hand sides.
         */
        template <typename data_t>
        inline void condense_local_rhs(const Partition<data_t> &part, RP(data_t) y_local, const ptrdiff_t ldy, RP(data_t) dFp, const ptrdiff_t nrhs)
        {
            const ptrdiff_t bsize = part.bsize;
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t len = bsize - node;
            const data_t *LU = &part.A[bsize * node];

            laswpr((int)nrhs, y_local, (int)ldy, 0, (int)len, part.ipiv, 1);
            bt_trsm<data_t>("L", "L", "N", "U", len, nrhs, data_t(1.0), LU, bsize, y_local, ldy);
            bt_gemm<data_t>("N", "N", node, nrhs, len, data_t(-1.0), &LU[len], bsize, y_local, ldy, data_t(1.0), &y_local[len], ldy);
            if (nparam > 0) {
                bt_gemm<data_t>("N", "N", nparam, nrhs, len, data_t(-1.0), &part.B[node * nparam], nparam, y_local, ldy, data_t(1.0), dFp, nparam);
            }
        }

        /**
         * @brief Apply backsubstitution Q U^{-1} of one partition to recover interior unknowns.
         */
        template <typename data_t>
        inline void backsubstitute_local(const Partition<data_t> &part, const data_t *y_local, const ptrdiff_t ldy, const data_t *x_l, const ptrdiff_t ldx_l, const data_t *x_r, const ptrdiff_t ldx_r, const data_t *x_p, const ptrdiff_t ldx_p, RP(data_t) x_c, const ptrdiff_t ldx_c, const ptrdiff_t nrhs)
        {
            const ptrdiff_t bsize = part.bsize;
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t len = bsize - node;
            const data_t *LU = &part.A[bsize * node];

            lacpy<data_t>("A", (int)len, (int)nrhs, y_local, (int)ldy, x_c, (int)ldx_c);
            bt_gemm<data_t>("N", "N", len, nrhs, node, data_t(-1.0), part.A, bsize, x_l, ldx_l, data_t(1.0), x_c, ldx_c);
            bt_gemm<data_t>("N", "N", len, nrhs, node, data_t(-1.0), &part.A[bsize * bsize], bsize, x_r, ldx_r, data_t(1.0), x_c, ldx_c);
            if (nparam > 0) {
                bt_gemm<data_t>("N", "N", len, nrhs, nparam, data_t(-1.0), part.C, bsize, x_p, ldx_p, data_t(1.0), x_c, ldx_c);
            }
            bt_trsm<data_t>("L", "U", "N", "N", len, nrhs, data_t(1.0), LU, bsize, x_c, ldx_c);

            for (ptrdiff_t j = 0; j < nrhs; j++) {
                data_t *xcj = &x_c[j * ldx_c];
                for (ptrdiff_t i = len - 1; i >= 0; i--) {
                    if (part.jpiv[i] != i) {
                        std::swap(xcj[i], xcj[part.jpiv[i]]);
                    }
                }
            }
        }

        /**
         * @brief Adjoint of backsubstitute_local: applies U^{-H} Q^T for one partition (single RHS).
         */
        template <typename data_t>
        inline void condense_local_transpose(const Partition<data_t> &part, const data_t *b_c, RP(data_t) z_out, RP(data_t) v_l, RP(data_t) v_r, RP(data_t) v_p)
        {
            const ptrdiff_t bsize = part.bsize;
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t len = bsize - node;
            const data_t *LU = &part.A[bsize * node];
            const char *trans_op = is_complex<data_t>() ? "C" : "T";

            memcpy(z_out, b_c, (size_t)len * sizeof(data_t));
            for (ptrdiff_t k = 0; k < len; k++) {
                if (part.jpiv[k] != k) {
                    std::swap(z_out[k], z_out[part.jpiv[k]]);
                }
            }
            trsm<data_t>("L", "U", trans_op, "N", (int)len, 1, 1.0, LU, (int)bsize, z_out, (int)len);

            gemv<data_t>(trans_op, (int)len, (int)node, -1.0, part.A, (int)bsize, z_out, 1, 1.0, v_l, 1);
            gemv<data_t>(trans_op, (int)len, (int)node, -1.0, &part.A[bsize * bsize], (int)bsize, z_out, 1, 1.0, v_r, 1);
            if (nparam > 0) {
                gemv<data_t>(trans_op, (int)len, (int)nparam, -1.0, part.C, (int)bsize, z_out, 1, 1.0, v_p, 1);
            }
        }

        /**
         * @brief Adjoint of condense_local_rhs: applies P^T L^{-H} for one partition (single RHS).
         */
        template <typename data_t>
        inline void backsubstitute_local_transpose(const Partition<data_t> &part, const data_t *z_in, const data_t *w_bot, const data_t *w_p, RP(data_t) x_out)
        {
            const ptrdiff_t bsize = part.bsize;
            const ptrdiff_t node = part.node;
            const ptrdiff_t nparam = part.nparam;
            const ptrdiff_t len = bsize - node;
            const data_t *LU = &part.A[bsize * node];
            const char *trans_op = is_complex<data_t>() ? "C" : "T";

            memcpy(x_out, z_in, (size_t)len * sizeof(data_t));
            memcpy(&x_out[len], w_bot, (size_t)node * sizeof(data_t));

            gemv<data_t>(trans_op, (int)node, (int)len, -1.0, &LU[len], (int)bsize, &x_out[len], 1, 1.0, x_out, 1);
            if (nparam > 0) {
                gemv<data_t>(trans_op, (int)nparam, (int)len, -1.0, &part.B[node * nparam], (int)nparam, w_p, 1, 1.0, x_out, 1);
            }
            trsm<data_t>("L", "L", trans_op, "U", (int)len, 1, 1.0, LU, (int)bsize, x_out, (int)len);

            for (ptrdiff_t k = len - 1; k >= 0; k--) {
                if (part.ipiv[k] != k) {
                    std::swap(x_out[k], x_out[part.ipiv[k]]);
                }
            }
        }

        /**
         * @brief Self-contained subdomain branch owning intervals [m_start, m_start + m_count).
         *
         * Aligned to 64 bytes to prevent false sharing between threads.
         *
         * In shared-memory OpenMP, each thread owns one Branch and executes its entire
         * local tree reduction (depth-first post-order) without any synchronization or
         * shared writes. In distributed-memory MPI, each rank instantiates a single
         * Branch for its local interval slice and exchanges only `m_summary` (factor)
         * and `m_rhs_red` / `m_dFp` (solve) with the interface tree.
         */
        template <typename data_t>
        struct alignas(64) Branch
        {
            ptrdiff_t m_start = 0;
            ptrdiff_t m_count = 0;
            ptrdiff_t m_nmerges = 0;
            ptrdiff_t m_merge_cap = 0;
            ptrdiff_t m_node = 0;
            ptrdiff_t m_bsize = 0;
            ptrdiff_t m_nparam = 0;

            MergeNode *m_nodes = nullptr;
            Partition<data_t> *m_merges = nullptr;

            // Per-merge accumulated Schur parameter deltas (only used when nparam > 0)
            // Layout per merge node k: [dBL (node*nparam), dBR (node*nparam), dD (nparam*nparam)]
            data_t *m_delta_buf = nullptr;
            ptrdiff_t m_delta_cap = 0;

            // Reduced summary exported to the interface tree (MPI payload)
            SubdomainSummary<data_t> m_summary;

            // Thread-local solve workspace (reallocated lazily for nrhs)
            data_t *m_solve_work = nullptr;
            ptrdiff_t m_solve_cap = 0;

            // Views into m_solve_work (set by prepareSolveWork)
            data_t *m_y_leaves = nullptr;    // m_count * m_bsize * nrhs
            data_t *m_y_merges = nullptr;    // m_nmerges * (2 * m_node) * nrhs
            data_t *m_x_nodes = nullptr;     // (m_count + 1) * m_node * nrhs
            data_t *m_dFp = nullptr;         // m_nparam * nrhs
            data_t *m_rhs_red = nullptr;     // points to root's condensed node RHS (m_node * nrhs)
            data_t *m_adj_z_leaf = nullptr;  // m_count * (m_bsize - m_node)
            data_t *m_adj_z_merge = nullptr; // m_nmerges * m_node
            data_t *m_adj_v_node = nullptr;  // (m_count + 1) * m_node
            data_t *m_adj_w_leaf = nullptr;  // m_count * m_node
            data_t *m_adj_w_merge = nullptr; // m_nmerges * m_node

            Branch() = default;
            Branch(const Branch &) = delete;
            Branch &operator=(const Branch &) = delete;

            ~Branch()
            {
                if (m_merges != nullptr) {
                    for (ptrdiff_t i = 0; i < m_merge_cap; i++) {
                        (m_merges + i)->~Partition();
                    }
                    free(m_merges);
                    m_merges = nullptr;
                }
                if (m_nodes != nullptr) {
                    free(m_nodes);
                    m_nodes = nullptr;
                }
                if (m_delta_buf != nullptr) {
                    free(m_delta_buf);
                    m_delta_buf = nullptr;
                }
                if (m_solve_work != nullptr) {
                    free(m_solve_work);
                    m_solve_work = nullptr;
                }
            }

            /**
             * @brief Configure this branch for interval slice [start, start + count).
             */
            void configure(const ptrdiff_t start, const ptrdiff_t count, const ptrdiff_t node, const ptrdiff_t bsize, const ptrdiff_t nparam)
            {
                const ptrdiff_t nmerges = (count > 1) ? (count - 1) : 0;
                const bool topo_changed = (count != m_count) || (node != m_node) || (bsize != m_bsize) || (nparam != m_nparam);

                m_start = start;
                if (!topo_changed) {
                    return;
                }

                m_count = count;
                m_nmerges = nmerges;
                m_node = node;
                m_bsize = bsize;
                m_nparam = nparam;

                if (nmerges > m_merge_cap) {
                    m_merges = (Partition<data_t> *)realloc(m_merges, (size_t)nmerges * sizeof(Partition<data_t>));
                    for (ptrdiff_t i = m_merge_cap; i < nmerges; i++) {
                        new (&m_merges[i]) Partition<data_t>();
                    }
                    m_nodes = (MergeNode *)realloc(m_nodes, (size_t)nmerges * sizeof(MergeNode));
                    m_merge_cap = nmerges;
                }

                for (ptrdiff_t i = 0; i < nmerges; i++) {
                    m_merges[i].emptyPartition(1, node, nparam);
                }

                if (nmerges > 0) {
                    int32_t emitted = 0;
                    build_postorder_tree(0, (int32_t)count, m_nodes, emitted);
                    assert(emitted == (int32_t)nmerges);
                }

                if (nparam > 0 && nmerges > 0) {
                    const ptrdiff_t delta_stride = 2 * node * nparam + nparam * nparam;
                    const ptrdiff_t needed = nmerges * delta_stride;
                    if (needed > m_delta_cap) {
                        m_delta_buf = (data_t *)realloc(m_delta_buf, (size_t)needed * sizeof(data_t));
                        m_delta_cap = needed;
                    }
                }

                m_summary.reserve(node, nparam);
            }

            /**
             * @brief Ensure thread-local solve workspace is large enough for @p nrhs.
             */
            void prepareSolveWork(const ptrdiff_t nrhs)
            {
                const ptrdiff_t y_leaf_elems = m_count * m_bsize * nrhs;
                const ptrdiff_t y_merge_elems = m_nmerges * (2 * m_node) * nrhs;
                const ptrdiff_t x_node_elems = (m_count + 1) * m_node * nrhs;
                const ptrdiff_t dfp_elems = m_nparam * nrhs;
                const ptrdiff_t rhs_red_elems = m_node * nrhs;
                const ptrdiff_t fwd_total = y_leaf_elems + y_merge_elems + x_node_elems + dfp_elems + rhs_red_elems;

                // Adjoint (single RHS) workspace overlays the same buffer
                const ptrdiff_t adj_z_leaf_elems = m_count * (m_bsize - m_node);
                const ptrdiff_t adj_z_merge_elems = m_nmerges * m_node;
                const ptrdiff_t adj_v_node_elems = (m_count + 1) * m_node;
                const ptrdiff_t adj_w_leaf_elems = m_count * m_node;
                const ptrdiff_t adj_w_merge_elems = m_nmerges * m_node;
                const ptrdiff_t adj_total = adj_z_leaf_elems + adj_z_merge_elems + adj_v_node_elems + adj_w_leaf_elems + adj_w_merge_elems + m_nparam;

                const ptrdiff_t needed = std::max(fwd_total, adj_total);
                if (needed > m_solve_cap) {
                    m_solve_work = (data_t *)realloc(m_solve_work, (size_t)needed * sizeof(data_t));
                    m_solve_cap = needed;
                }

                m_y_leaves = m_solve_work;
                m_y_merges = m_y_leaves + y_leaf_elems;
                m_x_nodes = m_y_merges + y_merge_elems;
                m_dFp = m_x_nodes + x_node_elems;
                m_rhs_red = m_dFp + dfp_elems;

                m_adj_z_leaf = m_solve_work;
                m_adj_z_merge = m_adj_z_leaf + adj_z_leaf_elems;
                m_adj_v_node = m_adj_z_merge + adj_z_merge_elems;
                m_adj_w_leaf = m_adj_v_node + adj_v_node_elems;
                m_adj_w_merge = m_adj_w_leaf + adj_w_leaf_elems;
            }

            /**
             * @brief Factor this entire branch locally (depth-first post-order) and populate m_summary.
             *
             * Each leaf is condensed right before its parent merge consumes it, keeping the
             * leaf's Schur complement hot in L1/L2 cache.
             *
             * @param local_leaves Pointer to this branch's slice of m_count leaf partitions.
             * @param local_V_nodes Pointer to packed V_node entries starting at local node 0
             *                      (each node occupies node*nparam contiguous scalars), or nullptr.
             */
            void factor(Partition<data_t> *local_leaves, const data_t *local_V_nodes)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t bn = node * nparam;
                const ptrdiff_t dn = nparam * nparam;
                const ptrdiff_t delta_stride = 2 * bn + dn;

                if (m_count == 1) {
                    // Single-interval branch: condense leaf directly into m_summary
                    Partition<data_t> &leaf = local_leaves[0];
                    bt_condense(leaf);
                    lacpy<data_t>("A", (int)node, (int)node, leaf.ALs(), (int)leaf.ldA(), m_summary.AL, (int)node);
                    lacpy<data_t>("A", (int)node, (int)node, leaf.ARs(), (int)leaf.ldA(), m_summary.AR, (int)node);
                    if (nparam > 0) {
                        lacpy<data_t>("A", (int)node, (int)nparam, leaf.Cs(), (int)leaf.ldA(), m_summary.C, (int)node);
                        memcpy(m_summary.dBL, leaf.B, (size_t)bn * sizeof(data_t));
                        memcpy(m_summary.dBR, &leaf.B[leaf.bsize * nparam], (size_t)bn * sizeof(data_t));
                        memcpy(m_summary.dD, leaf.D, (size_t)dn * sizeof(data_t));
                    }
                    return;
                }

                auto get_child_view = [&](const int32_t idx) -> ReducedBlockView<data_t> {
                    ReducedBlockView<data_t> v;
                    if (idx < 0) {
                        const ptrdiff_t leaf_idx = (ptrdiff_t)(-idx - 1);
                        Partition<data_t> &leaf = local_leaves[leaf_idx];
                        // Condense leaf right before parent merge consumes it (L1 cache hot!)
                        bt_condense(leaf);
                        v.AL = leaf.ALs();
                        v.AR = leaf.ARs();
                        v.C = leaf.Cs();
                        v.dBL = leaf.B;
                        v.dBR = &leaf.B[leaf.bsize * nparam];
                        v.dD = leaf.D;
                        v.ldA = leaf.ldA();
                    }
                    else {
                        const Partition<data_t> &m = m_merges[idx];
                        v.AL = m.ALs();
                        v.AR = m.ARs();
                        v.C = m.Cs();
                        v.ldA = m.ldA();
                        if (nparam > 0) {
                            const data_t *db = &m_delta_buf[(ptrdiff_t)idx * delta_stride];
                            v.dBL = db;
                            v.dBR = db + bn;
                            v.dD = db + 2 * bn;
                        }
                    }
                    return v;
                };

                for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                    const MergeNode &mn = m_nodes[k];
                    const ReducedBlockView<data_t> lv = get_child_view(mn.left);
                    const ReducedBlockView<data_t> rv = get_child_view(mn.right);

                    const data_t *V_mid = (nparam > 0 && local_V_nodes != nullptr) ? &local_V_nodes[(ptrdiff_t)mn.mid * bn] : nullptr;
                    data_t *out_dBL = (nparam > 0) ? &m_delta_buf[k * delta_stride] : nullptr;
                    data_t *out_dBR = (nparam > 0) ? (out_dBL + bn) : nullptr;
                    data_t *out_dD = (nparam > 0) ? (out_dBR + bn) : nullptr;

                    merge_and_condense(m_merges[k], lv, rv, V_mid, out_dBL, out_dBR, out_dD);
                }

                // Export root of branch to m_summary
                const ptrdiff_t root = m_nmerges - 1;
                const Partition<data_t> &rm = m_merges[root];
                lacpy<data_t>("A", (int)node, (int)node, rm.ALs(), (int)rm.ldA(), m_summary.AL, (int)node);
                lacpy<data_t>("A", (int)node, (int)node, rm.ARs(), (int)rm.ldA(), m_summary.AR, (int)node);
                if (nparam > 0) {
                    lacpy<data_t>("A", (int)node, (int)nparam, rm.Cs(), (int)rm.ldA(), m_summary.C, (int)node);
                    const data_t *db = &m_delta_buf[root * delta_stride];
                    memcpy(m_summary.dBL, db, (size_t)bn * sizeof(data_t));
                    memcpy(m_summary.dBR, db + bn, (size_t)bn * sizeof(data_t));
                    memcpy(m_summary.dD, db + 2 * bn, (size_t)dn * sizeof(data_t));
                }
            }

            /**
             * @brief Forward condensation of RHS across this branch (100% local, zero contention).
             *
             * Populates m_rhs_red (node x nrhs) and m_dFp (nparam x nrhs).
             */
            void forwardSweep(const Partition<data_t> *local_leaves, const data_t *b_global, const ptrdiff_t N_global, const ptrdiff_t nrhs)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t bsize = m_bsize;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t len_leaf = bsize - node;
                const ptrdiff_t ld_merge = 2 * node;

                if (nparam > 0) {
                    memset(m_dFp, 0, (size_t)(nparam * nrhs) * sizeof(data_t));
                }

                // Condense all leaves in this branch
                for (ptrdiff_t i = 0; i < m_count; i++) {
                    data_t *yl = &m_y_leaves[i * bsize * nrhs];
                    const data_t *bi = &b_global[(m_start + i) * bsize];
                    lacpy<data_t>("A", (int)bsize, (int)nrhs, bi, (int)N_global, yl, (int)bsize);
                    condense_local_rhs(local_leaves[i], yl, bsize, m_dFp, nrhs);
                }

                if (m_count == 1) {
                    lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_leaves[len_leaf], (int)bsize, m_rhs_red, (int)node);
                    return;
                }

                // Forward post-order merge sweep
                for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                    const MergeNode &mn = m_nodes[k];
                    data_t *ym = &m_y_merges[k * ld_merge * nrhs];

                    // Copy left child's reduced RHS into top `node` rows
                    if (mn.left < 0) {
                        const ptrdiff_t li = (ptrdiff_t)(-mn.left - 1);
                        lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_leaves[li * bsize * nrhs + len_leaf], (int)bsize, ym, (int)ld_merge);
                    }
                    else {
                        lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_merges[(ptrdiff_t)mn.left * ld_merge * nrhs + node], (int)ld_merge, ym, (int)ld_merge);
                    }

                    // Copy right child's reduced RHS into bottom `node` rows
                    if (mn.right < 0) {
                        const ptrdiff_t ri = (ptrdiff_t)(-mn.right - 1);
                        lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_leaves[ri * bsize * nrhs + len_leaf], (int)bsize, &ym[node], (int)ld_merge);
                    }
                    else {
                        lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_merges[(ptrdiff_t)mn.right * ld_merge * nrhs + node], (int)ld_merge, &ym[node], (int)ld_merge);
                    }

                    condense_local_rhs(m_merges[k], ym, ld_merge, m_dFp, nrhs);
                }

                // Export root's reduced RHS
                const ptrdiff_t root = m_nmerges - 1;
                lacpy<data_t>("A", (int)node, (int)nrhs, &m_y_merges[root * ld_merge * nrhs + node], (int)ld_merge, m_rhs_red, (int)node);
            }

            /**
             * @brief Backsubstitute all interior nodes and stages in this branch.
             *
             * Given interface endpoint solutions x_left (y_{m_start}), x_right (y_{m_start+m_count}),
             * and x_param (p), writes all owned node and stage solutions into x_global.
             */
            void backsubstitute(const Partition<data_t> *local_leaves, const data_t *x_left, const ptrdiff_t ldx_left, const data_t *x_right, const ptrdiff_t ldx_right, const data_t *x_param, const ptrdiff_t ldx_param, RP(data_t) x_global, const ptrdiff_t N_global, const ptrdiff_t nrhs)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t bsize = m_bsize;
                const ptrdiff_t ld_merge = 2 * node;

                // Place interface endpoint solutions into local node table m_x_nodes
                // m_x_nodes stores (m_count + 1) blocks of shape (node x nrhs), each contiguous
                lacpy<data_t>("A", (int)node, (int)nrhs, x_left, (int)ldx_left, m_x_nodes, (int)node);
                lacpy<data_t>("A", (int)node, (int)nrhs, x_right, (int)ldx_right, &m_x_nodes[m_count * node * nrhs], (int)node);

                // Reverse post-order to recover all interior grid nodes
                for (ptrdiff_t k = m_nmerges - 1; k >= 0; k--) {
                    const MergeNode &mn = m_nodes[k];
                    const data_t *ym = &m_y_merges[k * ld_merge * nrhs];
                    const data_t *xl = &m_x_nodes[(ptrdiff_t)mn.lo * node * nrhs];
                    const data_t *xr = &m_x_nodes[(ptrdiff_t)mn.hi * node * nrhs];
                    data_t *xm = &m_x_nodes[(ptrdiff_t)mn.mid * node * nrhs];
                    backsubstitute_local(m_merges[k], ym, ld_merge, xl, node, xr, node, x_param, ldx_param, xm, node, nrhs);
                }

                // Write nodes and backsubstitute stages for each leaf directly into x_global
                for (ptrdiff_t i = 0; i < m_count; i++) {
                    const data_t *xl = &m_x_nodes[i * node * nrhs];
                    const data_t *xr = &m_x_nodes[(i + 1) * node * nrhs];
                    data_t *xg_node = &x_global[(m_start + i) * bsize];
                    data_t *xg_stage = xg_node + node;
                    lacpy<data_t>("A", (int)node, (int)nrhs, xl, (int)node, xg_node, (int)N_global);
                    backsubstitute_local(local_leaves[i], &m_y_leaves[i * bsize * nrhs], bsize, xl, node, xr, node, x_param, ldx_param, xg_stage, N_global, nrhs);
                }
            }

            /**
             * @brief Adjoint forward sweep (U^{-H}): leaves then internal merges in post-order.
             *
             * Accumulates branch contributions to interface nodes into m_adj_v_node[0] (left),
             * m_adj_v_node[m_count * node] (right), and parameter contribution into dFp_adj.
             */
            void forwardTranspose(const Partition<data_t> *local_leaves, const data_t *b_global, data_t *dFp_adj)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t bsize = m_bsize;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t len_leaf = bsize - node;

                // Zero interface node accumulators (original b at interface nodes is added in InterfaceTree)
                memset(m_adj_v_node, 0, (size_t)node * sizeof(data_t));
                memset(&m_adj_v_node[m_count * node], 0, (size_t)node * sizeof(data_t));
                // Initialize interior grid nodes from b_global
                for (ptrdiff_t i = 1; i < m_count; i++) {
                    memcpy(&m_adj_v_node[i * node], &b_global[(m_start + i) * bsize], (size_t)node * sizeof(data_t));
                }
                if (nparam > 0) {
                    memset(dFp_adj, 0, (size_t)nparam * sizeof(data_t));
                }

                // Step 1: Leaf adjoint U_leaf^{-H}
                for (ptrdiff_t i = 0; i < m_count; i++) {
                    const data_t *bc = &b_global[(m_start + i) * bsize + node];
                    data_t *zi = &m_adj_z_leaf[i * len_leaf];
                    condense_local_transpose(local_leaves[i], bc, zi, &m_adj_v_node[i * node], &m_adj_v_node[(i + 1) * node], dFp_adj);
                }

                // Step 2: Internal merge adjoint U_branch^{-H} in forward post-order
                for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                    const MergeNode &mn = m_nodes[k];
                    const data_t *b_mid = &m_adj_v_node[(ptrdiff_t)mn.mid * node];
                    data_t *zk = &m_adj_z_merge[k * node];
                    condense_local_transpose(m_merges[k], b_mid, zk, &m_adj_v_node[(ptrdiff_t)mn.lo * node], &m_adj_v_node[(ptrdiff_t)mn.hi * node], dFp_adj);
                }
            }

            /**
             * @brief Adjoint backward sweep (L^{-H}): internal merges in reverse post-order, then leaves.
             */
            void backsubstituteTranspose(const Partition<data_t> *local_leaves, const data_t *w_branch_root, const data_t *w_p, RP(data_t) x_global)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t bsize = m_bsize;
                const ptrdiff_t len_leaf = bsize - node;

                if (m_count == 1) {
                    backsubstitute_local_transpose(local_leaves[0], m_adj_z_leaf, w_branch_root, w_p, &x_global[m_start * bsize]);
                    return;
                }

                // Seed root merge's w_bot
                memcpy(&m_adj_w_merge[(m_nmerges - 1) * node], w_branch_root, (size_t)node * sizeof(data_t));

                // Temporary 2*node output buffer for splitting into left/right child w_bot
                data_t *w_pair = m_adj_v_node; // reuse m_adj_v_node (size (m_count+1)*node >= 2*node)

                for (ptrdiff_t k = m_nmerges - 1; k >= 0; k--) {
                    const MergeNode &mn = m_nodes[k];
                    backsubstitute_local_transpose(m_merges[k], &m_adj_z_merge[k * node], &m_adj_w_merge[k * node], w_p, w_pair);

                    if (mn.left < 0) {
                        const ptrdiff_t li = (ptrdiff_t)(-mn.left - 1);
                        memcpy(&m_adj_w_leaf[li * node], w_pair, (size_t)node * sizeof(data_t));
                    }
                    else {
                        memcpy(&m_adj_w_merge[(ptrdiff_t)mn.left * node], w_pair, (size_t)node * sizeof(data_t));
                    }

                    if (mn.right < 0) {
                        const ptrdiff_t ri = (ptrdiff_t)(-mn.right - 1);
                        memcpy(&m_adj_w_leaf[ri * node], &w_pair[node], (size_t)node * sizeof(data_t));
                    }
                    else {
                        memcpy(&m_adj_w_merge[(ptrdiff_t)mn.right * node], &w_pair[node], (size_t)node * sizeof(data_t));
                    }
                }

                // Leaf adjoint L_leaf^{-H}
                for (ptrdiff_t i = 0; i < m_count; i++) {
                    backsubstitute_local_transpose(local_leaves[i], &m_adj_z_leaf[i * len_leaf], &m_adj_w_leaf[i * node], w_p, &x_global[(m_start + i) * bsize]);
                }
            }
        };

        /**
         * @brief Top-level binary tree combining P branch summaries and the boundary conditions.
         *
         * Schematic of the two-phase tree:
         *
         *   Phase 1 (Branch-Parallel, P independent threads / MPI ranks):
         *     [Branch 0]   [Branch 1]   ...   [Branch P-1]
         *         |            |                   |
         *     Summary 0    Summary 1    ...   Summary P-1
         *          \          /                   /
         *   Phase 2 (InterfaceTree, P-1 merges of size 2*node):
         *            +------+--- ... ------------+
         *                       |
         *                   FinalBlock (2*node + nparam)
         *                 (BC0, BC1, BCp, D_final)
         */
        template <typename data_t>
        struct InterfaceTree
        {
            ptrdiff_t m_nbranches = 0;
            ptrdiff_t m_nmerges = 0;
            ptrdiff_t m_merge_cap = 0;
            ptrdiff_t m_node = 0;
            ptrdiff_t m_nparam = 0;

            MergeNode *m_nodes = nullptr;
            Partition<data_t> *m_merges = nullptr;
            data_t *m_delta_buf = nullptr;
            ptrdiff_t m_delta_cap = 0;

            // Saved final endpoint parameter blocks for fast updateJustBC
            data_t *m_final_AL = nullptr;
            data_t *m_final_AR = nullptr;
            data_t *m_final_C = nullptr;
            data_t *m_final_BL = nullptr;
            data_t *m_final_BR = nullptr;
            data_t *m_final_D = nullptr;
            data_t *m_final_cache = nullptr;
            ptrdiff_t m_final_cache_cap = 0;

            FinalBlock<data_t> m_final;

            // Solve workspace for interface tree
            data_t *m_work = nullptr;
            ptrdiff_t m_work_cap = 0;

            InterfaceTree() = default;
            InterfaceTree(const InterfaceTree &) = delete;
            InterfaceTree &operator=(const InterfaceTree &) = delete;

            ~InterfaceTree()
            {
                if (m_merges != nullptr) {
                    for (ptrdiff_t i = 0; i < m_merge_cap; i++) {
                        (m_merges + i)->~Partition();
                    }
                    free(m_merges);
                    m_merges = nullptr;
                }
                if (m_nodes != nullptr) {
                    free(m_nodes);
                    m_nodes = nullptr;
                }
                if (m_delta_buf != nullptr) {
                    free(m_delta_buf);
                    m_delta_buf = nullptr;
                }
                if (m_final_cache != nullptr) {
                    free(m_final_cache);
                    m_final_cache = nullptr;
                }
                if (m_work != nullptr) {
                    free(m_work);
                    m_work = nullptr;
                }
            }

            /**
             * @brief Configure interface tree for @p nbranches branches.
             */
            void configure(const ptrdiff_t nbranches, const ptrdiff_t node, const ptrdiff_t nparam)
            {
                const ptrdiff_t nmerges = (nbranches > 1) ? (nbranches - 1) : 0;
                const bool changed = (nbranches != m_nbranches) || (node != m_node) || (nparam != m_nparam);
                if (!changed) {
                    return;
                }

                m_nbranches = nbranches;
                m_nmerges = nmerges;
                m_node = node;
                m_nparam = nparam;

                if (nmerges > m_merge_cap) {
                    m_merges = (Partition<data_t> *)realloc(m_merges, (size_t)nmerges * sizeof(Partition<data_t>));
                    for (ptrdiff_t i = m_merge_cap; i < nmerges; i++) {
                        new (&m_merges[i]) Partition<data_t>();
                    }
                    m_nodes = (MergeNode *)realloc(m_nodes, (size_t)nmerges * sizeof(MergeNode));
                    m_merge_cap = nmerges;
                }

                for (ptrdiff_t i = 0; i < nmerges; i++) {
                    m_merges[i].emptyPartition(1, node, nparam);
                }

                if (nmerges > 0) {
                    int32_t emitted = 0;
                    build_postorder_tree(0, (int32_t)nbranches, m_nodes, emitted);
                    assert(emitted == (int32_t)nmerges);
                }

                if (nparam > 0 && nmerges > 0) {
                    const ptrdiff_t delta_stride = 2 * node * nparam + nparam * nparam;
                    const ptrdiff_t needed = nmerges * delta_stride;
                    if (needed > m_delta_cap) {
                        m_delta_buf = (data_t *)realloc(m_delta_buf, (size_t)needed * sizeof(data_t));
                        m_delta_cap = needed;
                    }
                }

                // Cache for root reduced block + final BL/BR/D (allows O(node^3) updateJustBC)
                const ptrdiff_t cache_elems = 2 * node * node + 3 * node * nparam + nparam * nparam;
                if (cache_elems > m_final_cache_cap) {
                    m_final_cache = (data_t *)realloc(m_final_cache, (size_t)cache_elems * sizeof(data_t));
                    m_final_cache_cap = cache_elems;
                }
                m_final_AL = m_final_cache;
                m_final_AR = m_final_AL + node * node;
                m_final_C = m_final_AR + node * node;
                m_final_BL = m_final_C + node * nparam;
                m_final_BR = m_final_BL + nparam * node;
                m_final_D = m_final_BR + nparam * node;

                m_final.reserve(node, nparam);
            }

            /**
             * @brief Ensure interface solve workspace is large enough for @p nrhs.
             */
            void prepareWork(const ptrdiff_t nrhs)
            {
                const ptrdiff_t N_final = 2 * m_node + m_nparam;
                const ptrdiff_t y_merge_elems = m_nmerges * (2 * m_node) * nrhs;
                const ptrdiff_t x_iface_elems = (m_nbranches + 1) * m_node * nrhs;
                const ptrdiff_t vw_final_elems = 2 * N_final * nrhs;
                const ptrdiff_t dfp_elems = m_nparam * nrhs;
                const ptrdiff_t fwd_total = y_merge_elems + x_iface_elems + vw_final_elems + dfp_elems;

                const ptrdiff_t adj_total = m_nmerges * m_node + (m_nbranches + 1) * m_node + m_nbranches * m_node + m_nmerges * m_node + 2 * N_final + 2 * m_node + m_nparam;
                const ptrdiff_t needed = std::max(fwd_total, adj_total);
                if (needed > m_work_cap) {
                    m_work = (data_t *)realloc(m_work, (size_t)needed * sizeof(data_t));
                    m_work_cap = needed;
                }
            }

            /**
             * @brief Reduce all P branch summaries into FinalBlock and factor FinalBlock.
             *
             * @param branches   Array of P factored Branches.
             * @param V_nodes    Packed V_node entries for all M+1 grid nodes (stride node*nparam), or nullptr.
             * @param D_orig     Original (nparam x nparam) parameter block D, or nullptr.
             * @param bc         Boundary condition blocks.
             */
            void factor(const Branch<data_t> *branches, const data_t *V_nodes, const data_t *D_orig, const BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t bn = node * nparam;
                const ptrdiff_t dn = nparam * nparam;
                const ptrdiff_t delta_stride = 2 * bn + dn;
                const ptrdiff_t total_intervals = branches[m_nbranches - 1].m_start + branches[m_nbranches - 1].m_count;

                const data_t *root_AL = nullptr;
                const data_t *root_AR = nullptr;
                const data_t *root_C = nullptr;
                const data_t *root_dBL = nullptr;
                const data_t *root_dBR = nullptr;
                const data_t *root_dD = nullptr;
                ptrdiff_t root_ldA = node;

                if (m_nbranches == 1) {
                    const SubdomainSummary<data_t> &s = branches[0].m_summary;
                    root_AL = s.AL;
                    root_AR = s.AR;
                    root_C = s.C;
                    root_dBL = s.dBL;
                    root_dBR = s.dBR;
                    root_dD = s.dD;
                    root_ldA = node;
                }
                else {
                    auto get_child_view = [&](const int32_t idx) -> ReducedBlockView<data_t> {
                        ReducedBlockView<data_t> v;
                        if (idx < 0) {
                            const SubdomainSummary<data_t> &s = branches[-idx - 1].m_summary;
                            v.AL = s.AL;
                            v.AR = s.AR;
                            v.C = s.C;
                            v.dBL = s.dBL;
                            v.dBR = s.dBR;
                            v.dD = s.dD;
                            v.ldA = node;
                        }
                        else {
                            const Partition<data_t> &m = m_merges[idx];
                            v.AL = m.ALs();
                            v.AR = m.ARs();
                            v.C = m.Cs();
                            v.ldA = m.ldA();
                            if (nparam > 0) {
                                const data_t *db = &m_delta_buf[(ptrdiff_t)idx * delta_stride];
                                v.dBL = db;
                                v.dBR = db + bn;
                                v.dD = db + 2 * bn;
                            }
                        }
                        return v;
                    };

                    for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                        const MergeNode &mn = m_nodes[k];
                        const ReducedBlockView<data_t> lv = get_child_view(mn.left);
                        const ReducedBlockView<data_t> rv = get_child_view(mn.right);

                        // Global grid index of the interface node between branch (mn.mid - 1) and branch mn.mid
                        const ptrdiff_t global_mid = branches[mn.mid].m_start;
                        const data_t *V_mid = (nparam > 0 && V_nodes != nullptr) ? &V_nodes[global_mid * bn] : nullptr;
                        data_t *out_dBL = (nparam > 0) ? &m_delta_buf[k * delta_stride] : nullptr;
                        data_t *out_dBR = (nparam > 0) ? (out_dBL + bn) : nullptr;
                        data_t *out_dD = (nparam > 0) ? (out_dBR + bn) : nullptr;

                        merge_and_condense(m_merges[k], lv, rv, V_mid, out_dBL, out_dBR, out_dD);
                    }

                    const ptrdiff_t root = m_nmerges - 1;
                    const Partition<data_t> &rm = m_merges[root];
                    root_AL = rm.ALs();
                    root_AR = rm.ARs();
                    root_C = rm.Cs();
                    root_ldA = rm.ldA();
                    if (nparam > 0) {
                        const data_t *db = &m_delta_buf[root * delta_stride];
                        root_dBL = db;
                        root_dBR = db + bn;
                        root_dD = db + 2 * bn;
                    }
                }

                // Cache final root blocks (packed with ld = node for AL/AR/C)
                lacpy<data_t>("A", (int)node, (int)node, root_AL, (int)root_ldA, m_final_AL, (int)node);
                lacpy<data_t>("A", (int)node, (int)node, root_AR, (int)root_ldA, m_final_AR, (int)node);
                if (nparam > 0) {
                    lacpy<data_t>("A", (int)node, (int)nparam, root_C, (int)root_ldA, m_final_C, (int)node);
                    const data_t *V_0 = (V_nodes != nullptr) ? &V_nodes[0] : nullptr;
                    const data_t *V_M = (V_nodes != nullptr) ? &V_nodes[total_intervals * bn] : nullptr;
                    for (ptrdiff_t q = 0; q < bn; q++) {
                        m_final_BL[q] = (V_0 != nullptr ? V_0[q] : data_t(0.0)) + root_dBL[q];
                        m_final_BR[q] = (V_M != nullptr ? V_M[q] : data_t(0.0)) + root_dBR[q];
                    }
                    for (ptrdiff_t q = 0; q < dn; q++) {
                        m_final_D[q] = (D_orig != nullptr ? D_orig[q] : data_t(0.0)) + root_dD[q];
                    }
                }

                assembleAndFactorFinal(bc);
            }

            /**
             * @brief Assemble FinalBlock from cached root blocks + BC and factor it.
             */
            void assembleAndFactorFinal(const BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t N = 2 * node + nparam;

                if ((m_final.m_node != node) || (m_final.m_nparam != nparam)) {
                    m_final.reserve(node, nparam);
                }

                data_t *F = m_final.m_final;
                for (ptrdiff_t i = 0; i < node; i++) {
                    for (ptrdiff_t j = 0; j < node; j++) {
                        // AL and AR (stored with ld = node in m_final_AL / m_final_AR)
                        F[i * N + j] = m_final_AL[i * node + j];
                        F[(i + node) * N + j] = m_final_AR[i * node + j];
                        // BC0 and BC1
                        F[i * N + j + node] = bc->BC0[i * node + j];
                        F[(i + node) * N + j + node] = bc->BC1[i * node + j];
                    }
                    for (ptrdiff_t j = 0; j < nparam; j++) {
                        F[i * N + j + 2 * node] = m_final_BL[i * nparam + j];
                        F[(i + node) * N + j + 2 * node] = m_final_BR[i * nparam + j];
                    }
                }
                for (ptrdiff_t i = 0; i < nparam; i++) {
                    for (ptrdiff_t j = 0; j < node; j++) {
                        F[(i + 2 * node) * N + j] = m_final_C[i * node + j];
                        F[(i + 2 * node) * N + j + node] = bc->BCp[i * node + j];
                    }
                }
                for (ptrdiff_t i = 0; i < nparam; i++) {
                    for (ptrdiff_t j = 0; j < nparam; j++) {
                        F[(N - nparam + i) * N + (N - nparam + j)] = m_final_D[i * nparam + j];
                    }
                }

                m_final.factor();
            }

            /**
             * @brief Solve the interface tree (forward sweep -> FinalBlock -> backsubstitution).
             *
             * Produces all (P + 1) interface node solutions in x_iface_out and parameters in x_param_out.
             *
             * @param branches    Array of P branches after forwardSweep().
             * @param b_bc        Boundary condition RHS (node x nrhs), ld = N_global.
             * @param b_param     Parameter constraint RHS (nparam x nrhs), ld = N_global (or nullptr).
             * @param N_global    Leading dimension of b_bc / b_param.
             * @param nrhs        Number of right-hand sides.
             * @param x_iface_out Output pointer set to internal buffer of (P+1) interface blocks (each node x nrhs).
             * @param x_param_out Output pointer set to internal buffer of parameter solution (nparam x nrhs).
             */
            void solve(const Branch<data_t> *branches, const data_t *b_bc, const data_t *b_param, const ptrdiff_t N_global, const ptrdiff_t nrhs, data_t *&x_iface_out, data_t *&x_param_out)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t ld_merge = 2 * node;
                const ptrdiff_t N_final = 2 * node + nparam;

                data_t *y_merges = m_work;
                data_t *x_iface = y_merges + m_nmerges * ld_merge * nrhs;
                data_t *v_final = x_iface + (m_nbranches + 1) * node * nrhs;
                data_t *w_final = v_final + N_final * nrhs;
                data_t *f_p = w_final + N_final * nrhs;

                // Accumulate parameter RHS from original b_param + all branch dFp
                if (nparam > 0) {
                    lacpy<data_t>("A", (int)nparam, (int)nrhs, b_param, (int)N_global, f_p, (int)nparam);
                    const ptrdiff_t pn = nparam * nrhs;
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const data_t *dfp_r = branches[r].m_dFp;
                        for (ptrdiff_t q = 0; q < pn; q++) {
                            f_p[q] += dfp_r[q];
                        }
                    }
                }

                // Forward sweep over interface merges
                if (m_nbranches == 1) {
                    lacpy<data_t>("A", (int)node, (int)nrhs, branches[0].m_rhs_red, (int)node, v_final, (int)N_final);
                }
                else {
                    for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                        const MergeNode &mn = m_nodes[k];
                        data_t *ym = &y_merges[k * ld_merge * nrhs];

                        if (mn.left < 0) {
                            lacpy<data_t>("A", (int)node, (int)nrhs, branches[-mn.left - 1].m_rhs_red, (int)node, ym, (int)ld_merge);
                        }
                        else {
                            lacpy<data_t>("A", (int)node, (int)nrhs, &y_merges[(ptrdiff_t)mn.left * ld_merge * nrhs + node], (int)ld_merge, ym, (int)ld_merge);
                        }

                        if (mn.right < 0) {
                            lacpy<data_t>("A", (int)node, (int)nrhs, branches[-mn.right - 1].m_rhs_red, (int)node, &ym[node], (int)ld_merge);
                        }
                        else {
                            lacpy<data_t>("A", (int)node, (int)nrhs, &y_merges[(ptrdiff_t)mn.right * ld_merge * nrhs + node], (int)ld_merge, &ym[node], (int)ld_merge);
                        }

                        condense_local_rhs(m_merges[k], ym, ld_merge, f_p, nrhs);
                    }
                    const ptrdiff_t root = m_nmerges - 1;
                    lacpy<data_t>("A", (int)node, (int)nrhs, &y_merges[root * ld_merge * nrhs + node], (int)ld_merge, v_final, (int)N_final);
                }

                // Append BC RHS and parameter RHS to v_final
                lacpy<data_t>("A", (int)node, (int)nrhs, b_bc, (int)N_global, &v_final[node], (int)N_final);
                if (nparam > 0) {
                    lacpy<data_t>("A", (int)nparam, (int)nrhs, f_p, (int)nparam, &v_final[2 * node], (int)N_final);
                }

                // Solve FinalBlock
                if (nrhs == 1) {
                    m_final.solve(v_final, w_final);
                }
                else {
                    m_final.solve(v_final, w_final, nrhs, N_final);
                }

                // Extract endpoint solutions y_0, y_M, and parameters p
                lacpy<data_t>("A", (int)node, (int)nrhs, w_final, (int)N_final, x_iface, (int)node);
                lacpy<data_t>("A", (int)node, (int)nrhs, &w_final[node], (int)N_final, &x_iface[m_nbranches * node * nrhs], (int)node);
                if (nparam > 0) {
                    lacpy<data_t>("A", (int)nparam, (int)nrhs, &w_final[2 * node], (int)N_final, f_p, (int)nparam);
                }

                // Backsubstitute interior interface nodes
                for (ptrdiff_t k = m_nmerges - 1; k >= 0; k--) {
                    const MergeNode &mn = m_nodes[k];
                    const data_t *ym = &y_merges[k * ld_merge * nrhs];
                    const data_t *xl = &x_iface[(ptrdiff_t)mn.lo * node * nrhs];
                    const data_t *xr = &x_iface[(ptrdiff_t)mn.hi * node * nrhs];
                    data_t *xm = &x_iface[(ptrdiff_t)mn.mid * node * nrhs];
                    backsubstitute_local(m_merges[k], ym, ld_merge, xl, node, xr, node, f_p, nparam, xm, node, nrhs);
                }

                x_iface_out = x_iface;
                x_param_out = f_p;
            }

            /**
             * @brief Solve the adjoint interface tree (single RHS).
             *
             * Writes w_branch_roots (m_nbranches * node), w_bc (node), and w_p (nparam).
             */
            void solveTranspose(const Branch<data_t> *branches, const data_t *b_global, const ptrdiff_t bsize, const ptrdiff_t N_global, const data_t *branch_dFp_adj, data_t *&w_branches_out, data_t *&w_bc_out, data_t *&w_p_out)
            {
                const ptrdiff_t node = m_node;
                const ptrdiff_t nparam = m_nparam;
                const ptrdiff_t N_final = 2 * node + nparam;

                data_t *z_merge = m_work;
                data_t *v_iface = z_merge + m_nmerges * node;
                data_t *w_branches = v_iface + (m_nbranches + 1) * node;
                data_t *w_merge = w_branches + m_nbranches * node;
                data_t *v_final = w_merge + m_nmerges * node;
                data_t *w_final = v_final + N_final;
                data_t *w_pair = w_final + N_final;
                data_t *v_p = w_pair + 2 * node;

                // Assemble interface node RHS: original b at each interface node + adjacent branch contributions
                for (ptrdiff_t r = 0; r <= m_nbranches; r++) {
                    const ptrdiff_t gnode = (r < m_nbranches) ? branches[r].m_start : (branches[m_nbranches - 1].m_start + branches[m_nbranches - 1].m_count);
                    memcpy(&v_iface[r * node], &b_global[gnode * bsize], (size_t)node * sizeof(data_t));
                }
                for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                    const data_t *vl = branches[r].m_adj_v_node;
                    const data_t *vr = &branches[r].m_adj_v_node[branches[r].m_count * node];
                    for (ptrdiff_t q = 0; q < node; q++) {
                        v_iface[r * node + q] += vl[q];
                        v_iface[(r + 1) * node + q] += vr[q];
                    }
                }

                if (nparam > 0) {
                    memcpy(v_p, &b_global[N_global - nparam], (size_t)nparam * sizeof(data_t));
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const data_t *dp = &branch_dFp_adj[r * nparam];
                        for (ptrdiff_t q = 0; q < nparam; q++) {
                            v_p[q] += dp[q];
                        }
                    }
                }

                // Adjoint U_iface^{-H} in forward post-order
                for (ptrdiff_t k = 0; k < m_nmerges; k++) {
                    const MergeNode &mn = m_nodes[k];
                    condense_local_transpose(m_merges[k], &v_iface[(ptrdiff_t)mn.mid * node], &z_merge[k * node], &v_iface[(ptrdiff_t)mn.lo * node], &v_iface[(ptrdiff_t)mn.hi * node], v_p);
                }

                // Assemble v_final = [v_iface[0], v_iface[P], v_p]
                memcpy(v_final, v_iface, (size_t)node * sizeof(data_t));
                memcpy(&v_final[node], &v_iface[m_nbranches * node], (size_t)node * sizeof(data_t));
                if (nparam > 0) {
                    memcpy(&v_final[2 * node], v_p, (size_t)nparam * sizeof(data_t));
                }

                m_final.solveTranspose(v_final, w_final);

                // w_final = [w_root_eq, w_bc, w_p]
                w_bc_out = &w_final[node];
                w_p_out = &w_final[2 * node];

                // Adjoint L_iface^{-H} in reverse post-order
                if (m_nbranches == 1) {
                    memcpy(w_branches, w_final, (size_t)node * sizeof(data_t));
                }
                else {
                    memcpy(&w_merge[(m_nmerges - 1) * node], w_final, (size_t)node * sizeof(data_t));
                    for (ptrdiff_t k = m_nmerges - 1; k >= 0; k--) {
                        const MergeNode &mn = m_nodes[k];
                        backsubstitute_local_transpose(m_merges[k], &z_merge[k * node], &w_merge[k * node], w_p_out, w_pair);

                        if (mn.left < 0) {
                            memcpy(&w_branches[(-mn.left - 1) * node], w_pair, (size_t)node * sizeof(data_t));
                        }
                        else {
                            memcpy(&w_merge[(ptrdiff_t)mn.left * node], w_pair, (size_t)node * sizeof(data_t));
                        }

                        if (mn.right < 0) {
                            memcpy(&w_branches[(-mn.right - 1) * node], &w_pair[node], (size_t)node * sizeof(data_t));
                        }
                        else {
                            memcpy(&w_merge[(ptrdiff_t)mn.right * node], &w_pair[node], (size_t)node * sizeof(data_t));
                        }
                    }
                }

                w_branches_out = w_branches;
            }
        };

        /**
         * @brief Branch-parallel cyclic-reduction collocation matrix.
         *
         * Replaces the layer-by-layer OpenMP parallelization of TWIST::ColMat::Matrix
         * with a two-phase domain-decomposition tree:
         *   1. Partition the M collocation intervals into P contiguous branches (1 per thread/rank).
         *   2. Inside a SINGLE OpenMP parallel region, each thread independently factors its
         *      entire branch using a depth-first post-order binary tree (keeping intermediate
         *      Schur complements hot in L1/L2 cache with zero synchronization or shared writes).
         *   3. Combine the P compact SubdomainSummary blocks via InterfaceTree and FinalBlock.
         *
         * Provides full API parity (update, factor, solve, solveTranspose, gemv, gemm,
         * gemvTranspose, sgemv, sgemm, dense, standing-wave & mass-block helpers) with
         * TWIST::ColMat::internal::CollocationMatrix<data_t>.
         */
        template <typename data_t>
        struct BranchCollocationMatrix
        {
            ptrdiff_t m_nblocks = 0;
            ptrdiff_t m_cap = 0;
            ptrdiff_t m_mm_cap = 0;
            ptrdiff_t m_nbranches = 0;
            ptrdiff_t m_nthreads = 1;
            ptrdiff_t m_branch_cap = 0;
            ptrdiff_t m_requested_branches = BRANCHES_AUTO;

            Partition<data_t> *m_partitions = nullptr;
            Partition<data_t> *m_partitions_mm = nullptr;
            BoundaryConditionsBlocks<data_t> *m_bc = nullptr;

            // Packed parameter-row entries at the (m_nblocks + 1) grid nodes (nparam x node each)
            data_t *m_V_nodes = nullptr;
            ptrdiff_t m_V_nodes_cap = 0;
            // Full original V (nparam x N) for gemv / gemm / gemvTranspose / dense
            data_t *m_V_mm = nullptr;
            ptrdiff_t m_V_mm_cap = 0;
            // Original D (nparam x nparam)
            data_t *m_D = nullptr;
            ptrdiff_t m_D_cap = 0;

            // Scratch workspace for update() and iterative refinement
            data_t *m_work = nullptr;
            ptrdiff_t m_work_cap = 0;

            // Branch-parallel tree components
            Branch<data_t> *m_branches = nullptr;
            InterfaceTree<data_t> m_interface;

            // Per-branch adjoint parameter accumulator buffer (m_nbranches * nparam)
            data_t *m_adj_dFp = nullptr;
            ptrdiff_t m_adj_dFp_cap = 0;

            uint64_t m_flags = FLAG_NONE;

            BranchCollocationMatrix() = default;
            BranchCollocationMatrix(const BranchCollocationMatrix &) = delete;
            BranchCollocationMatrix &operator=(const BranchCollocationMatrix &) = delete;

            ~BranchCollocationMatrix()
            {
                if (m_partitions != nullptr) {
                    for (ptrdiff_t i = 0; i < m_cap; i++) {
                        (m_partitions + i)->~Partition();
                    }
                    free(m_partitions);
                    m_partitions = nullptr;
                }
                if (m_partitions_mm != nullptr) {
                    for (ptrdiff_t i = 0; i < m_mm_cap; i++) {
                        (m_partitions_mm + i)->~Partition();
                    }
                    free(m_partitions_mm);
                    m_partitions_mm = nullptr;
                }
                if (m_branches != nullptr) {
                    for (ptrdiff_t i = 0; i < m_branch_cap; i++) {
                        (m_branches + i)->~Branch();
                    }
                    free(m_branches);
                    m_branches = nullptr;
                }
                if (m_V_nodes != nullptr) {
                    free(m_V_nodes);
                    m_V_nodes = nullptr;
                }
                if (m_V_mm != nullptr) {
                    free(m_V_mm);
                    m_V_mm = nullptr;
                }
                if (m_D != nullptr) {
                    free(m_D);
                    m_D = nullptr;
                }
                if (m_work != nullptr) {
                    free(m_work);
                    m_work = nullptr;
                }
                if (m_adj_dFp != nullptr) {
                    free(m_adj_dFp);
                    m_adj_dFp = nullptr;
                }
            }

            /**
             * @brief Set explicit number of branches (0 = BRANCHES_AUTO, matches omp_get_max_threads()).
             */
            void setNumBranches(const ptrdiff_t nbranches)
            {
                m_requested_branches = (nbranches > 0) ? nbranches : BRANCHES_AUTO;
            }

            /**
             * @brief Return the number of active branches configured for the current factorization.
             */
            ptrdiff_t numBranches() const
            {
                return m_nbranches;
            }

            /**
             * @brief Total dimension N of the collocation matrix.
             */
            ptrdiff_t size() const
            {
                if (m_partitions == nullptr || m_nblocks <= 0) {
                    return 0;
                }
                return m_partitions->bsize * m_nblocks + m_partitions->node + m_partitions->nparam;
            }

            /**
             * @brief Determine active thread count and over-decomposed branch count, and configure
             *        all Branch and InterfaceTree structures.
             *
             * Over-decomposing into B = min(m_nblocks, BRANCH_OVERSUB_FACTOR * T) branches
             * when T > 1 allows dynamic work stealing across heterogeneous cores (e.g. Apple
             * Silicon P-cores and E-cores) while keeping each branch a self-contained,
             * cache-hot local binary tree with a tiny SubdomainSummary payload.
             */
            void configureBranches()
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t nparam = m_partitions->nparam;

                ptrdiff_t nt = 1;
                ptrdiff_t target_branches = 1;

                if (omp_in_parallel()) {
                    nt = 1;
                    target_branches = 1;
                }
                else if (m_requested_branches > 0) {
                    target_branches = std::clamp<ptrdiff_t>(m_requested_branches, 1, m_nblocks);
                    nt = std::clamp<ptrdiff_t>((ptrdiff_t)omp_get_max_threads(), 1, target_branches);
                }
                else {
                    const ptrdiff_t max_t = (ptrdiff_t)omp_get_max_threads();
                    if (max_t > 1 && m_nblocks > 1) {
                        // Estimate total factorization flops to avoid overspawning threads on tiny grids
                        const ptrdiff_t kblk = bsize - node;
                        const double flops_leaf = (double)kblk * ((2.0 / 3.0) * (double)kblk * (double)kblk + 3.0 * (double)node * (double)kblk + 4.0 * (double)node * (double)node + 2.0 * (double)nparam * ((double)node + (double)kblk));
                        const double flops_merge = 7.7 * (double)node * (double)node * (double)node + 4.0 * (double)nparam * (double)node * (double)node;
                        const double type_scale = std::is_same_v<data_t, std::complex<double>> ? 4.0 : 1.0;
                        const double total_flops = type_scale * ((double)m_nblocks * flops_leaf + (double)(m_nblocks - 1) * flops_merge);
                        const double min_flops_per_thread = 2.5e5;
                        const ptrdiff_t flop_nt = (ptrdiff_t)(total_flops / min_flops_per_thread);
                        nt = std::clamp<ptrdiff_t>(flop_nt, 1, std::min<ptrdiff_t>(max_t, m_nblocks));
                    }
                    if (nt == 1) {
                        target_branches = 1;
                    }
                    else {
                        // Over-decompose for load balance across heterogeneous cores, keeping >= 2 intervals
                        // per branch where possible so InterfaceTree stays tiny.
                        const ptrdiff_t desired = nt * BRANCH_OVERSUB_FACTOR;
                        const ptrdiff_t max_useful = std::max<ptrdiff_t>(nt, m_nblocks / 2);
                        target_branches = std::clamp<ptrdiff_t>(desired, nt, std::min<ptrdiff_t>(m_nblocks, max_useful));
                    }
                }

                m_nthreads = nt;

                if (target_branches > m_branch_cap) {
                    // Allocate aligned array of Branch objects
                    Branch<data_t> *new_arr = (Branch<data_t> *)aligned_alloc(64, (size_t)target_branches * sizeof(Branch<data_t>));
                    if (new_arr == nullptr) {
                        throw std::bad_alloc();
                    }
                    if (m_branches != nullptr) {
                        for (ptrdiff_t i = 0; i < m_branch_cap; i++) {
                            (m_branches + i)->~Branch();
                        }
                        free(m_branches);
                    }
                    for (ptrdiff_t i = 0; i < target_branches; i++) {
                        new (&new_arr[i]) Branch<data_t>();
                    }
                    m_branches = new_arr;
                    m_branch_cap = target_branches;
                }

                m_nbranches = target_branches;

                const ptrdiff_t base = m_nblocks / m_nbranches;
                const ptrdiff_t rem = m_nblocks % m_nbranches;
                for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                    const ptrdiff_t start = r * base + std::min<ptrdiff_t>(r, rem);
                    const ptrdiff_t count = base + (r < rem ? 1 : 0);
                    m_branches[r].configure(start, count, node, bsize, nparam);
                }

                m_interface.configure(m_nbranches, node, nparam);
            }

            /**
             * @brief Ensure leaf partition arrays and border buffers are sized for (nblocks, node, ncol, nparam).
             */
            void ensureLeafStorage(const ptrdiff_t nblocks, const ptrdiff_t node, const ptrdiff_t ncol, const ptrdiff_t nparam, const bool keep_mm)
            {
                if (!keep_mm && m_partitions_mm != nullptr) {
                    for (ptrdiff_t i = 0; i < m_mm_cap; i++) {
                        (m_partitions_mm + i)->~Partition();
                    }
                    free(m_partitions_mm);
                    m_partitions_mm = nullptr;
                    m_mm_cap = 0;
                }

                const bool need_resize = (nblocks != m_nblocks) || (m_partitions == nullptr) || (node != m_partitions->node) || (ncol != ((m_partitions->bsize / node) - 1)) || (nparam != m_partitions->nparam) || (keep_mm && m_partitions_mm == nullptr);

                if (need_resize) {
                    if (m_cap < nblocks) {
                        m_partitions = (Partition<data_t> *)realloc(m_partitions, (size_t)nblocks * sizeof(Partition<data_t>));
                        for (ptrdiff_t i = m_cap; i < nblocks; i++) {
                            new (&m_partitions[i]) Partition<data_t>();
                        }
                        m_cap = nblocks;
                    }
                    if (keep_mm && m_mm_cap < nblocks) {
                        m_partitions_mm = (Partition<data_t> *)realloc(m_partitions_mm, (size_t)nblocks * sizeof(Partition<data_t>));
                        for (ptrdiff_t i = m_mm_cap; i < nblocks; i++) {
                            new (&m_partitions_mm[i]) Partition<data_t>();
                        }
                        m_mm_cap = nblocks;
                    }
                    m_nblocks = nblocks;
                    for (ptrdiff_t i = 0; i < nblocks; i++) {
                        m_partitions[i].emptyPartition(ncol, node, nparam);
                        if (keep_mm) {
                            m_partitions_mm[i].emptyPartition(ncol, node, nparam);
                        }
                    }

                    if (nparam > 0) {
                        const ptrdiff_t N = size();
                        const ptrdiff_t v_nodes_needed = (nblocks + 1) * node * nparam;
                        if (v_nodes_needed > m_V_nodes_cap) {
                            m_V_nodes = (data_t *)realloc(m_V_nodes, (size_t)v_nodes_needed * sizeof(data_t));
                            m_V_nodes_cap = v_nodes_needed;
                        }
                        const ptrdiff_t v_mm_needed = N * nparam;
                        if (v_mm_needed > m_V_mm_cap) {
                            m_V_mm = (data_t *)realloc(m_V_mm, (size_t)v_mm_needed * sizeof(data_t));
                            m_V_mm_cap = v_mm_needed;
                        }
                        const ptrdiff_t d_needed = nparam * nparam;
                        if (d_needed > m_D_cap) {
                            m_D = (data_t *)realloc(m_D, (size_t)d_needed * sizeof(data_t));
                            m_D_cap = d_needed;
                        }
                    }
                }

                if (keep_mm) {
                    m_flags |= FLAG_KEEP_MM;
                }
                else {
                    m_flags &= ~FLAG_KEEP_MM;
                }
            }

            /**
             * @brief Ensure m_work has at least @p elems elements.
             */
            void ensureWork(const ptrdiff_t elems)
            {
                if (elems > m_work_cap) {
                    m_work = (data_t *)realloc(m_work, (size_t)elems * sizeof(data_t));
                    m_work_cap = elems;
                }
            }

            /**
             * @brief Copy grid-node columns and D block out of dense border array V.
             */
            void loadBorderV(const data_t *V)
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                if (nparam == 0) {
                    return;
                }
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t N = size();
                const ptrdiff_t bn = node * nparam;

                if (V != nullptr) {
                    for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
                        memcpy(&m_V_nodes[i * bn], &V[i * bsize * nparam], (size_t)bn * sizeof(data_t));
                    }
                    memcpy(m_D, &V[(N - nparam) * nparam], (size_t)(nparam * nparam) * sizeof(data_t));
                    memcpy(m_V_mm, V, (size_t)(N * nparam) * sizeof(data_t));
                }
                else {
                    memset(m_V_nodes, 0, (size_t)((m_nblocks + 1) * bn) * sizeof(data_t));
                    memset(m_D, 0, (size_t)(nparam * nparam) * sizeof(data_t));
                    memset(m_V_mm, 0, (size_t)(N * nparam) * sizeof(data_t));
                }
            }

            /**
             * @brief Assemble all collocation partitions from ODE/parameter Jacobian callbacks.
             */
            void update(func_t fjac, pjac_t pjac, const ptrdiff_t ngrid, const ptrdiff_t node, const ptrdiff_t ncol, const ptrdiff_t nparam, const double L, const double *h, const double *y, const double *p, const int *pmask, const data_t *V, BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t nblocks = ngrid - 1;
                ensureLeafStorage(nblocks, node, ncol, nparam, true);
                configureBranches();

                m_bc = bc;
                loadBorderV(V);

                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t work_stride = ncol * node * std::max<ptrdiff_t>(node, nparam);
                ensureWork((ptrdiff_t)omp_get_max_threads() * work_stride);

                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
                    double *local_work = ((double *)m_work) + ((ptrdiff_t)omp_get_thread_num() * work_stride);
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            const double *Yi = &y[i * bsize + node];
                            const data_t *prowi = (nparam > 0 && V != nullptr) ? &V[i * nparam * bsize + node * nparam] : nullptr;
                            m_partitions[i].update(fjac, pjac, node, ncol, nparam, L * h[i], Yi, p, pmask, prowi, local_work);
                            m_partitions_mm[i].fill(m_partitions[i]);
                        }
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Assemble all interval partitions for the standing-wave Index-1 DAE.
             */
            void updateStandingWave(const TWIST::StandingWaveContext &sw, const ptrdiff_t ngrid, const ptrdiff_t ncol, const ptrdiff_t nparam, const double L, const double *h, const double *y, const double *p, const int *pmask, const double *V, BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t node = (ptrdiff_t)sw.node;
                const ptrdiff_t nblocks = ngrid - 1;
                ensureLeafStorage(nblocks, node, ncol, nparam, true);
                configureBranches();

                m_bc = bc;
                if constexpr (std::is_same_v<data_t, double>) {
                    loadBorderV(V);
                }
                else if (nparam > 0 && V != nullptr) {
                    const ptrdiff_t N = size();
                    const ptrdiff_t bsize = m_partitions->bsize;
                    const ptrdiff_t bn = node * nparam;
                    for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
                        for (ptrdiff_t q = 0; q < bn; q++) {
                            m_V_nodes[i * bn + q] = (data_t)V[i * bsize * nparam + q];
                        }
                    }
                    for (ptrdiff_t q = 0; q < nparam * nparam; q++) {
                        m_D[q] = (data_t)V[(N - nparam) * nparam + q];
                    }
                    for (ptrdiff_t q = 0; q < N * nparam; q++) {
                        m_V_mm[q] = (data_t)V[q];
                    }
                }

                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t work_stride = (ncol + 1) * node * std::max<ptrdiff_t>(node, nparam);
                ensureWork((ptrdiff_t)omp_get_max_threads() * work_stride);

                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
                    double *local_work = ((double *)m_work) + ((ptrdiff_t)omp_get_thread_num() * work_stride);
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            const double *y_node = &y[i * bsize];
                            const double *Yi = y_node + node;
                            const double *prowi = (nparam > 0 && V != nullptr) ? &V[i * nparam * bsize + node * nparam] : nullptr;
                            m_partitions[i].updateStandingWave(sw, ncol, nparam, L * h[i], y_node, Yi, p, pmask, prowi, local_work);
                            m_partitions_mm[i].fill(m_partitions[i]);
                        }
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Assemble all collocation partitions from pre-evaluated row-major Jacobians (nparam = 0).
             */
            void updateFromFjacs(const double *fjacs_rowmajor, const ptrdiff_t ngrid, const ptrdiff_t node, const ptrdiff_t ncol, const double L, const double *h, BoundaryConditionsBlocks<data_t> *bc, const bool keep_mm = false)
            {
                const ptrdiff_t nblocks = ngrid - 1;
                const ptrdiff_t block_fjac_stride = ncol * node * node;
                ensureLeafStorage(nblocks, node, ncol, 0, keep_mm);
                configureBranches();

                m_bc = bc;
                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            m_partitions[i].updateFromFjacs(&fjacs_rowmajor[i * block_fjac_stride], node, ncol, L * h[i]);
                            if (keep_mm) {
                                m_partitions_mm[i].fill(m_partitions[i]);
                            }
                        }
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Copy leaf partitions from a real matrix (either BranchCollocationMatrix<double>
             *        or TWIST::ColMat::internal::CollocationMatrix<double>).
             */
            template <typename SrcMatrix>
            void copyPartitionsFrom(const SrcMatrix &src, BoundaryConditionsBlocks<data_t> *bc, const bool keep_mm = true)
            {
                const ptrdiff_t nblocks = src.m_nblocks;
                const ptrdiff_t node = src.m_partitions->node;
                const ptrdiff_t ncol = (src.m_partitions->bsize / node) - 1;
                const ptrdiff_t nparam = src.m_partitions->nparam;
                const ptrdiff_t bsize = src.m_partitions->bsize;
                const ptrdiff_t A_len = bsize * (bsize + node);
                const Partition<double> *src_parts = src.m_partitions_mm ? src.m_partitions_mm : src.m_partitions;

                ensureLeafStorage(nblocks, node, ncol, nparam, keep_mm);
                configureBranches();

                m_bc = bc;
                if (nparam > 0 && src.m_V_mm != nullptr) {
                    const ptrdiff_t N = size();
                    const ptrdiff_t bn = node * nparam;
                    for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
                        for (ptrdiff_t q = 0; q < bn; q++) {
                            m_V_nodes[i * bn + q] = (data_t)src.m_V_mm[i * bsize * nparam + q];
                        }
                    }
                    for (ptrdiff_t q = 0; q < nparam * nparam; q++) {
                        m_D[q] = (data_t)src.m_V_mm[(N - nparam) * nparam + q];
                    }
                    for (ptrdiff_t q = 0; q < N * nparam; q++) {
                        m_V_mm[q] = (data_t)src.m_V_mm[q];
                    }
                }

                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            if constexpr (std::is_same_v<data_t, double>) {
                                memcpy(m_partitions[i].A, src_parts[i].A, (size_t)A_len * sizeof(double));
                            }
                            else {
                                const double *srcA = src_parts[i].A;
                                data_t *dstA = m_partitions[i].A;
                                for (ptrdiff_t q = 0; q < A_len; q++) {
                                    dstA[q] = data_t(srcA[q], 0.0);
                                }
                            }
                            if (nparam > 0) {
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
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Update only the boundary conditions and re-factor FinalBlock in O(node^3).
             */
            void updateJustBC(const BoundaryConditionsBlocks<data_t> *bc)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nparam = m_partitions->nparam;
                memcpy(m_bc->BC0, bc->BC0, (size_t)(node * (2 * node + nparam)) * sizeof(data_t));
                if (m_flags & FLAG_FACTORED) {
                    m_interface.assembleAndFactorFinal(bc);
                }
            }

            /**
             * @brief Overwrite border column @p col_idx with dense vector @p u of length size() - nparam.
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
                    if (m_partitions_mm != nullptr) {
                        memcpy(&m_partitions_mm[i].C[col_idx * bsize], ui, (size_t)bsize * sizeof(data_t));
                    }
                }
                if (m_bc != nullptr && m_bc->BCp != nullptr) {
                    const data_t *u_bc = &u[m_nblocks * bsize];
                    memcpy(&m_bc->BCp[col_idx * node], u_bc, (size_t)node * sizeof(data_t));
                }
                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Set entry (row, col) of the bottom-right (nparam x nparam) border block D.
             */
            void setDEntry(const ptrdiff_t row, const ptrdiff_t col, const data_t val)
            {
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t N = size();
                assert(row >= 0 && row < nparam && col >= 0 && col < nparam);
                m_D[col * nparam + row] = val;
                m_V_mm[(N - nparam + col) * nparam + row] = val;
                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Add dense mass block scale * h[k] * M to all collocation partitions.
             */
            void addMassBlock(const double *M, const double *A_rk, const double *b_rk, const double *h, const data_t scale, const bool update_mm = true)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nstages = (m_partitions->bsize / node) - 1;
                const ptrdiff_t ldblock = m_partitions->ldA();
                const bool do_mm = update_mm && (m_partitions_mm != nullptr);

                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t block_idx = start; block_idx < end; block_idx++) {
                            const data_t mu = scale * h[block_idx];
                            data_t *A_blk = m_partitions[block_idx].A;
                            data_t *Amm_blk = do_mm ? m_partitions_mm[block_idx].A : nullptr;

                            for (ptrdiff_t i = 0; i < nstages; i++) {
                                for (ptrdiff_t j = 0; j < node; j++) {
                                    for (ptrdiff_t k = 0; k < node; k++) {
                                        const data_t val = mu * b_rk[i] * M[j * node + k];
                                        const ptrdiff_t idx = ((i + 1) * node + j) * ldblock + k;
                                        A_blk[idx] += val;
                                        if (do_mm) {
                                            Amm_blk[idx] += val;
                                        }
                                    }
                                }
                            }
                            for (ptrdiff_t i = 0; i < nstages; i++) {
                                for (ptrdiff_t j = 0; j < nstages; j++) {
                                    const data_t a_ji = mu * A_rk[j * nstages + i];
                                    for (ptrdiff_t k = 0; k < node; k++) {
                                        for (ptrdiff_t l = 0; l < node; l++) {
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
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Add sparse mass block entries to all collocation partitions.
             */
            void addMassBlockSparse(const size_t nnz, const int *rows, const int *cols, const double *vals, const double *A_rk, const double *b_rk, const double *h, const data_t scale, const bool update_mm = true)
            {
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nstages = (m_partitions->bsize / node) - 1;
                const ptrdiff_t ldblock = m_partitions->ldA();
                const bool do_mm = update_mm && (m_partitions_mm != nullptr);

                const int nt = (int)m_nthreads;
#pragma omp parallel if (nt > 1) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t block_idx = start; block_idx < end; block_idx++) {
                            const data_t mu = scale * h[block_idx];
                            data_t *A_blk = m_partitions[block_idx].A;
                            data_t *Amm_blk = do_mm ? m_partitions_mm[block_idx].A : nullptr;

                            for (size_t nz = 0; nz < nnz; nz++) {
                                const ptrdiff_t row_idx = (ptrdiff_t)rows[nz];
                                const ptrdiff_t col_idx = (ptrdiff_t)cols[nz];
                                const data_t mv = mu * vals[nz];
                                for (ptrdiff_t i = 0; i < nstages; i++) {
                                    const ptrdiff_t col = (i + 1) * node + col_idx;
                                    const ptrdiff_t idx_top = col * ldblock + row_idx;
                                    const data_t v_top = mv * b_rk[i];
                                    A_blk[idx_top] += v_top;
                                    if (do_mm) {
                                        Amm_blk[idx_top] += v_top;
                                    }
                                    for (ptrdiff_t j = 0; j < nstages; j++) {
                                        const ptrdiff_t idx = col * ldblock + (j + 1) * node + row_idx;
                                        const data_t v_st = mv * A_rk[j * nstages + i];
                                        A_blk[idx] += v_st;
                                        if (do_mm) {
                                            Amm_blk[idx] += v_st;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Add diagonal mass entries on algebraic stage rows/cols of every interval.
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

                m_flags &= ~FLAG_FACTORED;
            }

            /**
             * @brief Branch-parallel factorization inside a single OpenMP parallel region.
             *
             * Phase 1: Each thread r in [0, P) factors Branch r completely independently.
             * Barrier: One synchronization point before Phase 2.
             * Phase 2: InterfaceTree reduces the P branch summaries and factors FinalBlock.
             */
            void factor()
            {
                TWIST_CXX_MARK_FUNCTION;
                if (m_flags & FLAG_FACTORED) {
                    return;
                }

                OpenBLASThreadContext __openblas_context(1);

                // Re-check branch count in case omp_set_num_threads() changed since update()
                configureBranches();

                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t bn = node * nparam;
                const int nt = (int)m_nthreads;

#pragma omp parallel if (nt > 1) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        Branch<data_t> &br = m_branches[r];
                        const data_t *local_V = (nparam > 0) ? &m_V_nodes[br.m_start * bn] : nullptr;
                        br.factor(&m_partitions[br.m_start], local_V);
                    }
                    // Implicit barrier at end of omp for

#pragma omp single
                    {
                        m_interface.factor(m_branches, m_V_nodes, m_D, m_bc);
                    }
                }

                m_flags |= FLAG_FACTORED;
            }

            /**
             * @brief Choose optimal thread count for solve / gemv / gemm based on work volume.
             */
            int chooseWorkThreads(const double flops_per_block, const double min_flops_per_thread) const
            {
                if (m_nthreads <= 1 || m_nbranches <= 1 || omp_in_parallel()) {
                    return 1;
                }
                const double type_scale = std::is_same_v<data_t, std::complex<double>> ? 4.0 : 1.0;
                const double total_flops = type_scale * (double)m_nblocks * flops_per_block;
                const ptrdiff_t nt = (ptrdiff_t)(total_flops / min_flops_per_thread);
                return (int)std::clamp<ptrdiff_t>(nt, 1, m_nthreads);
            }

            /**
             * @brief Direct single-pass solve M x = b for @p nrhs right-hand sides inside one parallel region.
             */
            void solveDirect(const data_t *b, data_t *x, const ptrdiff_t nrhs)
            {
                const ptrdiff_t N = size();
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t nparam = m_partitions->nparam;
                const ptrdiff_t kblk = bsize - node;
                const double flops_blk = (double)nrhs * (2.0 * (double)kblk * (double)kblk + 6.0 * (double)kblk * (double)node);
                const int nt = chooseWorkThreads(flops_blk, 3.0e5);

                // Pre-size workspaces before entering parallel region
                for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                    m_branches[r].prepareSolveWork(nrhs);
                }
                m_interface.prepareWork(nrhs);

                data_t *x_iface = nullptr;
                data_t *x_param = nullptr;

#pragma omp parallel if (nt > 1) num_threads(nt)
                {
                    // Phase 1: Branch-parallel forward condensation
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        Branch<data_t> &br = m_branches[r];
                        br.forwardSweep(&m_partitions[br.m_start], b, N, nrhs);
                    }

                    // Phase 2: Interface tree solve + FinalBlock
#pragma omp single
                    {
                        const data_t *b_bc = &b[N - node - nparam];
                        const data_t *b_p = (nparam > 0) ? &b[N - nparam] : nullptr;
                        m_interface.solve(m_branches, b_bc, b_p, N, nrhs, x_iface, x_param);

                        // Write rightmost grid node y_M and parameters p into x
                        lacpy<data_t>("A", (int)node, (int)nrhs, &x_iface[m_nbranches * node * nrhs], (int)node, &x[N - node - nparam], (int)N);
                        if (nparam > 0) {
                            lacpy<data_t>("A", (int)nparam, (int)nrhs, x_param, (int)nparam, &x[N - nparam], (int)N);
                        }
                    }

                    // Phase 3: Branch-parallel backsubstitution
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        Branch<data_t> &br = m_branches[r];
                        const data_t *xl = &x_iface[r * node * nrhs];
                        const data_t *xr = &x_iface[(r + 1) * node * nrhs];
                        br.backsubstitute(&m_partitions[br.m_start], xl, node, xr, node, x_param, nparam, x, N, nrhs);
                    }
                }
            }

            /**
             * @brief Solve M x = b for a single right-hand side.
             */
            void solve(const data_t *b, data_t *x)
            {
                TWIST_CXX_MARK_FUNCTION;
                OpenBLASThreadContext __openblas_context(1);

                factor();
                solveDirect(b, x, 1);
            }

            /**
             * @brief Solve M X = B for @p nrhs right-hand sides (column-major, ld = size()).
             */
            void solve(const data_t *b, data_t *x, const ptrdiff_t nrhs)
            {
                TWIST_CXX_MARK_FUNCTION;
                OpenBLASThreadContext __openblas_context(1);

                factor();
                solveDirect(b, x, nrhs);
            }

            /**
             * @brief Direct single-pass adjoint solve M^T x = b (real) or M^H x = b (complex).
             */
            void solveTransposeDirect(const data_t *b, data_t *x)
            {
                const ptrdiff_t N = size();
                const ptrdiff_t node = m_partitions->node;
                const ptrdiff_t bsize = m_partitions->bsize;
                const ptrdiff_t nparam = m_partitions->nparam;
                const int nt = (int)m_nthreads;

                for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                    m_branches[r].prepareSolveWork(1);
                }
                m_interface.prepareWork(1);

                if (nparam > 0) {
                    const ptrdiff_t needed = m_nbranches * nparam;
                    if (needed > m_adj_dFp_cap) {
                        m_adj_dFp = (data_t *)realloc(m_adj_dFp, (size_t)needed * sizeof(data_t));
                        m_adj_dFp_cap = needed;
                    }
                }

                data_t *w_branches = nullptr;
                data_t *w_bc = nullptr;
                data_t *w_p = nullptr;

#pragma omp parallel if (nt > 1) num_threads(nt)
                {
                    // Phase 1: Branch-parallel adjoint U^{-H}
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        Branch<data_t> &br = m_branches[r];
                        data_t *dfp_r = (nparam > 0) ? &m_adj_dFp[r * nparam] : nullptr;
                        br.forwardTranspose(&m_partitions[br.m_start], b, dfp_r);
                    }

                    // Phase 2: Interface tree adjoint solve
#pragma omp single
                    {
                        m_interface.solveTranspose(m_branches, b, bsize, N, m_adj_dFp, w_branches, w_bc, w_p);
                        memcpy(&x[N - node - nparam], w_bc, (size_t)node * sizeof(data_t));
                        if (nparam > 0) {
                            memcpy(&x[N - nparam], w_p, (size_t)nparam * sizeof(data_t));
                        }
                    }

                    // Phase 3: Branch-parallel adjoint L^{-H}
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        Branch<data_t> &br = m_branches[r];
                        br.backsubstituteTranspose(&m_partitions[br.m_start], &w_branches[r * node], w_p, x);
                    }
                }
            }

            /**
             * @brief Solve M^T x = b (real) or M^H x = b (complex) reusing the branch-parallel LU factors.
             */
            void solveTranspose(const data_t *b, data_t *x)
            {
                TWIST_CXX_MARK_FUNCTION;
                OpenBLASThreadContext __openblas_context(1);

                factor();
                solveTransposeDirect(b, x);

                const ptrdiff_t nparam = m_partitions->nparam;
                if (nparam > 0 && m_partitions_mm != nullptr) {
                    using real_t = typename TypeOfData<data_t>::type;
                    const ptrdiff_t N = size();
                    const real_t bnorm = norm2(b, (size_t)N);
                    if (bnorm > (real_t)0) {
                        ensureWork(2 * N);
                        data_t *res = m_work;
                        data_t *dx = res + N;
                        const real_t tol = (real_t)1e-13 * bnorm;
                        for (int ref = 0; ref < 2; ref++) {
                            memcpy(res, b, (size_t)N * sizeof(data_t));
                            gemvTranspose(1.0, res, -1.0, x);
                            const real_t rnorm = norm2(res, (size_t)N);
                            if (rnorm <= tol) {
                                break;
                            }
                            solveTransposeDirect(res, dx);
                            for (ptrdiff_t i = 0; i < N; i++) {
                                x[i] += dx[i];
                            }
                        }
                    }
                }
            }

            /**
             * @brief Compute y = alpha * M * x + beta * y (branch-parallel over collocation rows).
             */
            void gemv(const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                const int node = (int)m_partitions->node;
                const int nrowA = (int)m_partitions->bsize;
                const int ncolA = nrowA + node;
                const int ncolC = (int)m_partitions->nparam;
                const ptrdiff_t N = size();
                const int nt = chooseWorkThreads(2.0 * (double)nrowA * (double)ncolA, 3.0e5);

#pragma omp parallel if (nt > 1 && !omp_in_parallel()) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            const Partition<data_t> &partition = m_partitions_mm[i];
                            bt_gemv<data_t>("N", nrowA, ncolA, alpha, partition.A, nrowA, &x[i * nrowA], beta, &y[i * nrowA]);
                            if (ncolC > 0) {
                                bt_gemv<data_t>("N", nrowA, ncolC, alpha, partition.C, nrowA, &x[N - ncolC], data_t(1.0), &y[i * nrowA]);
                            }
                        }
                    }
                }

                // Boundary conditions
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC0, node, x, 1, beta, &y[N - node - ncolC], 1);
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC1, node, &x[N - node - ncolC], 1, 1.0, &y[N - node - ncolC], 1);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, ncolC, alpha, m_bc->BCp, node, &x[N - ncolC], 1, 1.0, &y[N - node - ncolC], 1);
                    TWIST::ColMat::linalg::gemv<data_t>("N", ncolC, (int)N, alpha, m_V_mm, ncolC, x, 1, beta, &y[N - ncolC], 1);
                }
            }

            /**
             * @brief Compute Y = alpha * M * X + beta * Y for @p nrhs columns (branch-parallel).
             */
            void gemm(const ptrdiff_t nrhs, const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                const int node = (int)m_partitions->node;
                const int nrowA = (int)m_partitions->bsize;
                const int ncolA = nrowA + node;
                const int ncolC = (int)m_partitions->nparam;
                const ptrdiff_t N = size();
                const ptrdiff_t bc_idx = N - node - ncolC;
                const int nt = chooseWorkThreads(2.0 * (double)nrhs * (double)nrowA * (double)ncolA, 6.0e5);

#pragma omp parallel if (nt > 1 && !omp_in_parallel()) num_threads(nt)
                {
#pragma omp for schedule(dynamic, 1)
                    for (ptrdiff_t r = 0; r < m_nbranches; r++) {
                        const ptrdiff_t start = m_branches[r].m_start;
                        const ptrdiff_t end = start + m_branches[r].m_count;
                        for (ptrdiff_t i = start; i < end; i++) {
                            const Partition<data_t> &partition = m_partitions_mm[i];
                            bt_gemm<data_t>("N", "N", nrowA, nrhs, ncolA, alpha, partition.A, nrowA, &x[i * nrowA], N, beta, &y[i * nrowA], N);
                            if (ncolC > 0) {
                                bt_gemm<data_t>("N", "N", nrowA, nrhs, ncolC, alpha, partition.C, nrowA, &x[N - ncolC], N, data_t(1.0), &y[i * nrowA], N);
                            }
                        }
                    }
                }

                // Boundary conditions
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, m_bc->BC0, node, x, (int)N, beta, &y[bc_idx], (int)N);
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, m_bc->BC1, node, &x[bc_idx], (int)N, 1.0, &y[bc_idx], (int)N);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, ncolC, alpha, m_bc->BCp, node, &x[N - ncolC], (int)N, 1.0, &y[bc_idx], (int)N);
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", ncolC, (int)nrhs, (int)N, alpha, m_V_mm, ncolC, x, (int)N, beta, &y[N - ncolC], (int)N);
                }
            }

            /**
             * @brief Compute y = alpha * M^T * x + beta * y (real) or alpha * M^H * x + beta * y (complex).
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

                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions_mm[i];
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)nrowA, (int)ncolA, alpha, partition.A, (int)nrowA, &x[i * nrowA], 1, 1.0, &y[i * nrowA], 1);
                    if (ncolC > 0) {
                        TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)nrowA, (int)ncolC, alpha, partition.C, (int)nrowA, &x[i * nrowA], 1, 1.0, &y[N - ncolC], 1);
                    }
                }

                const ptrdiff_t bc_row = N - node - ncolC;
                TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)node, alpha, m_bc->BC0, (int)node, &x[bc_row], 1, 1.0, y, 1);
                TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)node, alpha, m_bc->BC1, (int)node, &x[bc_row], 1, 1.0, &y[bc_row], 1);
                if (ncolC > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)node, (int)ncolC, alpha, m_bc->BCp, (int)node, &x[bc_row], 1, 1.0, &y[N - ncolC], 1);
                    TWIST::ColMat::linalg::gemv<data_t>(trans_op, (int)ncolC, (int)N, alpha, m_V_mm, (int)ncolC, &x[N - ncolC], 1, 1.0, y, 1);
                }
            }

            /**
             * @brief Compute y = alpha * S * x + beta * y on the leaf-condensed subsystem S
             *        (dimension (m_nblocks + 1) * node + nparam).
             */
            void sgemv(const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                const int node = (int)m_partitions->node;
                const int ldX = (int)m_partitions->ldA();
                const int nparam = (int)m_partitions->nparam;
                const ptrdiff_t Ns = (m_nblocks + 1) * node + nparam;
                const data_t *xp = &x[Ns - nparam];

                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions[i];
                    const data_t *x0 = &x[i * node];
                    const data_t *x1 = &x[(i + 1) * node];

                    TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, partition.ALs(), ldX, x0, 1, beta, &y[i * node], 1);
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, partition.ARs(), ldX, x1, 1, 1.0, &y[i * node], 1);
                    if (nparam > 0) {
                        TWIST::ColMat::linalg::gemv<data_t>("N", node, nparam, alpha, partition.Cs(), ldX, xp, 1, 1.0, &y[i * node], 1);
                    }
                }

                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC0, node, x, 1, beta, &y[Ns - node - nparam], 1);
                TWIST::ColMat::linalg::gemv<data_t>("N", node, node, alpha, m_bc->BC1, node, &x[Ns - node - nparam], 1, 1.0, &y[Ns - node - nparam], 1);
                if (nparam > 0) {
                    TWIST::ColMat::linalg::gemv<data_t>("N", node, nparam, alpha, m_bc->BCp, node, xp, 1, 1.0, &y[Ns - node - nparam], 1);

                    for (int q = 0; q < nparam; q++) {
                        y[Ns - nparam + q] *= beta;
                    }
                    const ptrdiff_t bn = (ptrdiff_t)node * (ptrdiff_t)nparam;
                    for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
                        TWIST::ColMat::linalg::gemv<data_t>("N", nparam, node, alpha, &m_V_nodes[i * bn], nparam, &x[i * node], 1, 1.0, &y[Ns - nparam], 1);
                    }
                    for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        TWIST::ColMat::linalg::gemv<data_t>("N", nparam, node, alpha, partition.B, nparam, &x[i * node], 1, 1.0, &y[Ns - nparam], 1);
                        TWIST::ColMat::linalg::gemv<data_t>("N", nparam, node, alpha, &partition.B[partition.bsize * nparam], nparam, &x[(i + 1) * node], 1, 1.0, &y[Ns - nparam], 1);
                        TWIST::ColMat::linalg::gemv<data_t>("N", nparam, nparam, alpha, partition.D, nparam, xp, 1, 1.0, &y[Ns - nparam], 1);
                    }
                    TWIST::ColMat::linalg::gemv<data_t>("N", nparam, nparam, alpha, m_D, nparam, xp, 1, 1.0, &y[Ns - nparam], 1);
                }
            }

            /**
             * @brief Compute Y = alpha * S * X + beta * Y on the leaf-condensed subsystem S.
             */
            void sgemm(const ptrdiff_t nrhs, const data_t beta, data_t *y, const data_t alpha, const data_t *x) const
            {
                const int node = (int)m_partitions->node;
                const int ldX = (int)m_partitions->ldA();
                const int nparam = (int)m_partitions->nparam;
                const ptrdiff_t Ns = (m_nblocks + 1) * node + nparam;
                const data_t *xp = &x[Ns - nparam];

                for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                    const Partition<data_t> &partition = m_partitions[i];
                    const data_t *x0 = &x[i * node];
                    const data_t *x1 = &x[(i + 1) * node];

                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, partition.ALs(), ldX, x0, (int)Ns, beta, &y[i * node], (int)Ns);
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, partition.ARs(), ldX, x1, (int)Ns, 1.0, &y[i * node], (int)Ns);
                    if (nparam > 0) {
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, nparam, alpha, partition.Cs(), ldX, xp, (int)Ns, 1.0, &y[i * node], (int)Ns);
                    }
                }

                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, m_bc->BC0, node, x, (int)Ns, beta, &y[Ns - node - nparam], (int)Ns);
                TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, node, alpha, m_bc->BC1, node, &x[Ns - node - nparam], (int)Ns, 1.0, &y[Ns - node - nparam], (int)Ns);
                if (nparam > 0) {
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", node, (int)nrhs, nparam, alpha, m_bc->BCp, node, xp, (int)Ns, 1.0, &y[Ns - node - nparam], (int)Ns);

                    const ptrdiff_t bn = (ptrdiff_t)node * (ptrdiff_t)nparam;
                    for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
                        const data_t current_beta = (i == 0) ? beta : data_t(1.0);
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, (int)nrhs, node, alpha, &m_V_nodes[i * bn], nparam, &x[i * node], (int)Ns, current_beta, &y[Ns - nparam], (int)Ns);
                    }
                    for (ptrdiff_t i = 0; i < m_nblocks; i++) {
                        const Partition<data_t> &partition = m_partitions[i];
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, (int)nrhs, node, alpha, partition.B, nparam, &x[i * node], (int)Ns, 1.0, &y[Ns - nparam], (int)Ns);
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, (int)nrhs, node, alpha, &partition.B[partition.bsize * nparam], nparam, &x[(i + 1) * node], (int)Ns, 1.0, &y[Ns - nparam], (int)Ns);
                        TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, (int)nrhs, nparam, alpha, partition.D, nparam, xp, (int)Ns, 1.0, &y[Ns - nparam], (int)Ns);
                    }
                    TWIST::ColMat::linalg::gemm<data_t>("N", "N", nparam, (int)nrhs, nparam, alpha, m_D, nparam, xp, (int)Ns, 1.0, &y[Ns - nparam], (int)Ns);
                }
            }

            /**
             * @brief Materialize the full dense N x N matrix (caller owns and must free).
             */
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
        };
    } // namespace internal

    typedef internal::BranchCollocationMatrix<double> Matrix;
    typedef internal::BranchCollocationMatrix<std::complex<double>> ComplexMatrix;

    typedef TWIST::ColMat::BoundaryConditions BoundaryConditions;
    typedef TWIST::ColMat::ComplexBoundaryConditions ComplexBoundaryConditions;
} // namespace TWIST::Experimental::BranchColMat
