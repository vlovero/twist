#include "collocator.h"
#include "colmat/tcolmat.h"
#include "linalg.h"
#include "modulating/spatial_slice.h"
#include "suites.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <valarray>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        ptrdiff_t g_nrand = 0;
        std::default_random_engine g_engine(0);
        std::uniform_real_distribution<double> g_dist;

        void func_random(const double *z, const double *, double *out)
        {
            for (ptrdiff_t i = 0; i < g_nrand; i++) {
                uint64_t iz = *(uint64_t *)(z + i);
                g_engine.seed(iz);
                out[i] = g_dist(g_engine);
            }
        }

        void fjac_random(const double *z, const double *, double *out)
        {
            for (ptrdiff_t i = 0; i < g_nrand; i++) {
                uint64_t iz = *(uint64_t *)(z + i);
                for (ptrdiff_t j = 0; j < g_nrand; j++) {
                    g_engine.seed(iz + j);
                    out[i * g_nrand + j] = g_dist(g_engine);
                }
            }
        }

        void pjac_random(const double *z, const double *p, const int *, const int nparam, double *out)
        {
            for (ptrdiff_t i = 0; i < g_nrand; i++) {
                uint64_t iz = *(uint64_t *)(z + i);
                for (ptrdiff_t j = 0; j < nparam; j++) {
                    uint64_t ip = *(uint64_t *)(p + j);
                    g_engine.seed(iz & ip);
                    out[i * nparam + j] = g_dist(g_engine);
                }
            }
        }

        void extract_border_V(double *&V, const TWIST::Sparse::RealCSCMatrix &A, const ptrdiff_t nparam)
        {
            V = (double *)realloc(V, (size_t)A.nrows * sizeof(double));
            memset(V, 0, (size_t)A.nrows * sizeof(double));
            for (int64_t i = 0; i < A.ncols; i++) {
                const int64_t stop = A.Ap[i + 1];
                for (int64_t j = stop - nparam; j < stop; j++) {
                    const int64_t k = A.Ai[j];
                    if (k < (A.nrows - nparam)) {
                        continue;
                    }
                    const int64_t l = k - A.nrows + nparam;
                    V[i * nparam + l] = A.Ax[j];
                }
            }
        }

        // Verify dense LAPACK, UMFPACK, CollocationMatrix, and tree ColMat::Matrix on synthetic collocation system
        void test_solver_comparison_random(TestContext &ctx)
        {
            g_nrand = 3;
            g_engine.seed(0);
            std::valarray<double> t(30), y_init(30 * (size_t)g_nrand), p_init(1);
            std::iota(&t[0], &t[t.size()], 0.0);
            t /= (double)(t.size() - 1);
            std::generate(&y_init[0], &y_init[y_init.size()], []() { return g_dist(g_engine); });
            p_init[0] = 1.0;
            diffusion_t d = { { 0, 1.0 } };

            TWIST::Collocator collocator(10, func_random, fjac_random, pjac_random, (size_t)g_nrand, t.size(), &t[0], &y_init[0], 1, &p_init[0], d, 0.5);
            const ptrdiff_t nparam = 1;
            const ptrdiff_t node = (ptrdiff_t)collocator.getNode();
            const ptrdiff_t ncol = (ptrdiff_t)collocator.getNStages();
            const ptrdiff_t ngrid = (ptrdiff_t)collocator.getNNodes();
            const double L = collocator.spatialPeriod();
            int pmask[2] = { 0, 0 };

            TWIST::Sparse::RealCSCMatrix A = collocator.getBaseJacobian();
            TWIST::Sparse::CollocationMatrix As;
            As.update(&A, ngrid, ncol, node, nparam);

            double *V = nullptr;
            extract_border_V(V, A, nparam);

            TWIST::ColMat::BoundaryConditions bc;
            bc.makePeriodic(node, nparam);
            TWIST::ColMat::Matrix mat;
            mat.update(fjac_random, pjac_random, ngrid, node, ncol, nparam, L, collocator.h(), collocator.y(), collocator.p(), pmask, V, &bc);
            // Second update verifies allocation-free reuse path
            mat.update(fjac_random, pjac_random, ngrid, node, ncol, nparam, L, collocator.h(), collocator.y(), collocator.p(), pmask, V, &bc);

            std::valarray<double> b((size_t)A.nrows), x((size_t)A.nrows), r((size_t)A.nrows);
            x = 1.0;
            A.gemv(0.0, &b[0], 1.0, &x[0]);

            // 1. Dense LAPACK
            {
                double *Ad = A.dense(true);
                std::valarray<int> ipiv(2 * b.size());
                int info = 0;
                x = b;
                dgesv((int)b.size(), 1, Ad, (int)b.size(), &ipiv[0], &x[0], (int)b.size(), &info);
                r = b;
                A.gemv(-1.0, &r[0], 1.0, &x[0]);
                const double fwd = std::abs(x - 1.0).max();
                const double bwd = std::abs(r).max();
                free(Ad);
                fmt::println("dense   fwd={:.3e}, bwd={:.3e}", fwd, bwd);
                TWIST_TEST_EXPECT(ctx, info == 0 && fwd < 1e-10 && bwd < 1e-10, fmt::format("Dense solver accuracy failed (info={}, fwd={:.3e}, bwd={:.3e})", info, fwd, bwd));
            }

            // 2. UMFPACK
            {
                A.Control[UMFPACK_SYM_PIVOT_TOLERANCE] = 1;
                A.Control[UMFPACK_PIVOT_TOLERANCE] = 1;
                A.solve(&b[0], &x[0]);
                r = b;
                A.gemv(-1.0, &r[0], 1.0, &x[0]);
                const double fwd = std::abs(x - 1.0).max();
                const double bwd = std::abs(r).max();
                fmt::println("umfpack fwd={:.3e}, bwd={:.3e}", fwd, bwd);
                TWIST_TEST_EXPECT(ctx, fwd < 1e-10 && bwd < 1e-10, fmt::format("UMFPACK solver accuracy failed (fwd={:.3e}, bwd={:.3e})", fwd, bwd));
            }

            // 3. Mixed CollocationMatrix
            {
                As.solve(&b[0], &x[0]);
                r = b;
                As.m_mat->gemv(-1.0, &r[0], 1.0, &x[0]);
                const double fwd = std::abs(x - 1.0).max();
                const double bwd = std::abs(r).max();
                fmt::println("mixed   fwd={:.3e}, bwd={:.3e}", fwd, bwd);
                TWIST_TEST_EXPECT(ctx, fwd < 1e-10 && bwd < 1e-10, fmt::format("Mixed CollocationMatrix solver accuracy failed (fwd={:.3e}, bwd={:.3e})", fwd, bwd));
            }

            // 4. Tree ColMat::Matrix (with one step of iterative refinement)
            {
                mat.solve(&b[0], &x[0]);
                r = b;
                A.gemv(1.0, &r[0], -1.0, &x[0]);
                mat.solve(&r[0], &r[0]);
                x += r;
                r = b;
                A.gemv(1.0, &r[0], -1.0, &x[0]);
                const double fwd = std::abs(x - 1.0).max();
                const double bwd = std::abs(r).max();
                fmt::println("tree    fwd={:.3e}, bwd={:.3e}", fwd, bwd);
                TWIST_TEST_EXPECT(ctx, fwd < 1e-10 && bwd < 1e-10, fmt::format("Tree ColMat::Matrix solver accuracy failed (fwd={:.3e}, bwd={:.3e})", fwd, bwd));
            }

            free(V);
        }

        // Verify addMassBlock on real ColMat::Matrix and complex ColMat::ComplexMatrix
        void test_add_mass_block(TestContext &)
        {
            const size_t node = 3;
            const size_t nstages = 4;
            const size_t nnodes = 7;
            const double L0 = 1.0;
            const double p[4] = { 1.5, 0.2, 2.0, 1.0 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };

            std::vector<double> t(nnodes);
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
            }

            TWIST::Modulating::SpatialSlice slice;
            slice.init(nstages, node, nnodes, t.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 2.0 * L0);
            slice.updateMassMatrices(p[0], p[3]);

            std::vector<double> Y(slice.n_space, 0.0);
            for (size_t k = 0; k < nnodes - 1; k++) {
                for (size_t s = 0; s <= nstages; s++) {
                    const double xi = (s == 0) ? slice.t[k] : (slice.t[k] + slice.c_c[s - 1] * slice.h[k]);
                    const size_t off = (k * (nstages + 1) + s) * node;
                    Y[off + 0] = 0.5 * std::cos(2.0 * M_PI * xi);
                    Y[off + 1] = -M_PI * std::sin(2.0 * M_PI * xi);
                    Y[off + 2] = 0.3 * std::sin(2.0 * M_PI * xi);
                }
            }
            Y[(nnodes - 1) * (nstages + 1) * node + 0] = 0.5;
            Y[(nnodes - 1) * (nstages + 1) * node + 2] = 0.0;

            // Real ColMat::Matrix solve check
            {
                TWIST::ColMat::Matrix mat;
                TWIST::ColMat::BoundaryConditions bc;
                bc.makePeriodic((ptrdiff_t)node, 0);
                int pmask[2] = { 0, 0 };
                mat.update(Models::mfg_rd_fjac, Models::mfg_rd_pjac, (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)nstages, 0, slice.unscaled_spatial_period, slice.h, Y.data(), p, pmask, nullptr, &bc);
                const double scale = -3.25;
                mat.addMassBlock(slice.M, slice.c_A, slice.c_b, slice.h, scale);

                TWIST::ColMat::Matrix mat_base;
                mat_base.update(Models::mfg_rd_fjac, Models::mfg_rd_pjac, (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)nstages, 0, slice.unscaled_spatial_period, slice.h, Y.data(), p, pmask, nullptr, &bc);
                std::vector<double> x_true(slice.n_space), b(slice.n_space), b_mass(slice.n_space), x_sol(slice.n_space), mwork(node * nstages);
                for (size_t i = 0; i < slice.n_space; i++) {
                    x_true[i] = std::sin(0.37 * (double)(i + 1));
                }
                mat_base.gemv(0.0, b.data(), 1.0, x_true.data());
                slice.applyMass(x_true.data(), b_mass.data(), scale, 0.0, mwork.data());
                for (size_t i = 0; i < slice.n_space; i++) {
                    b[i] += b_mass[i];
                }
                mat.solve(b.data(), x_sol.data());

                double max_err = 0.0;
                for (size_t i = 0; i < slice.n_space; i++) {
                    max_err = std::max(max_err, std::abs(x_sol[i] - x_true[i]));
                }
                fmt::println("real addMassBlock forward error: {:.3e}", max_err);
                TWIST_TEST_CHECK(max_err < 1e-12);
            }

            // Complex ColMat::ComplexMatrix solve check
            {
                TWIST::ColMat::Matrix mat_base;
                TWIST::ColMat::BoundaryConditions bc;
                bc.makePeriodic((ptrdiff_t)node, 0);
                int pmask[2] = { 0, 0 };
                mat_base.update(Models::mfg_rd_fjac, Models::mfg_rd_pjac, (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)nstages, 0, slice.unscaled_spatial_period, slice.h, Y.data(), p, pmask, nullptr, &bc);

                TWIST::ColMat::ComplexMatrix cmat;
                TWIST::ColMat::ComplexBoundaryConditions cbc;
                cbc.makePeriodic((ptrdiff_t)node, 0);
                cmat.copyPartitionsFrom(mat_base, &cbc);
                const std::complex<double> cscale(-2.68, 3.05);
                cmat.addMassBlock(slice.M, slice.c_A, slice.c_b, slice.h, cscale);

                std::vector<std::complex<double>> x_true(slice.n_space), b(slice.n_space), x_sol(slice.n_space);
                std::vector<double> xr(slice.n_space), xi(slice.n_space), br(slice.n_space), bi(slice.n_space), bmr(slice.n_space), bmi(slice.n_space), mwork(node * nstages);
                for (size_t i = 0; i < slice.n_space; i++) {
                    xr[i] = std::cos(0.41 * (double)(i + 1));
                    xi[i] = std::sin(0.29 * (double)(i + 1));
                    x_true[i] = std::complex<double>(xr[i], xi[i]);
                }
                mat_base.gemv(0.0, br.data(), 1.0, xr.data());
                mat_base.gemv(0.0, bi.data(), 1.0, xi.data());
                slice.applyMass(xr.data(), bmr.data(), 1.0, 0.0, mwork.data());
                slice.applyMass(xi.data(), bmi.data(), 1.0, 0.0, mwork.data());
                for (size_t i = 0; i < slice.n_space; i++) {
                    b[i] = std::complex<double>(br[i], bi[i]) + cscale * std::complex<double>(bmr[i], bmi[i]);
                }
                cmat.solve(b.data(), x_sol.data());

                double max_err = 0.0;
                for (size_t i = 0; i < slice.n_space; i++) {
                    max_err = std::max(max_err, std::abs(x_sol[i] - x_true[i]));
                }
                fmt::println("complex addMassBlock forward error: {:.3e}", max_err);
                TWIST_TEST_CHECK(max_err < 1e-12);
            }
        }

        // Verify nparam=0 stiff 9-variable real, complex single-RHS, and complex batch nrhs=64 accuracy
        void test_nparam0_stiff_accuracy(TestContext &)
        {
            const size_t node = 9;
            const size_t ncol = 8;
            const size_t nnodes = 50;
            const double L0 = 2.0;
            const double p[4] = { 0.85, 0.25, 2.0, 0.75 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D }, { 3, 0.01 } };

            std::vector<double> t(nnodes);
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
            }

            auto stiff_fjac = [](const double *z, const double *pp, double *out) {
                const size_t m = 9;
                memset(out, 0, m * m * sizeof(double));
                const double c = pp[0];
                const double sps = pp[3];
                out[0 * m + 1] = sps;
                out[1 * m + 0] = -sps * (0.2 - 3.0 * z[0] * z[0]) / Models::MFG_RD_D;
                out[1 * m + 1] = sps * c / Models::MFG_RD_D;
                out[1 * m + 2] = sps * 1.5 / Models::MFG_RD_D;
                out[2 * m + 0] = sps * 0.5 / c;
                out[2 * m + 2] = sps * (-2.0 - z[2]) / c;
                out[3 * m + 4] = sps;
                out[4 * m + 3] = -sps * 10.0 / 0.01;
                out[4 * m + 4] = sps * c / 0.01;
                for (size_t i = 5; i < m; i++) {
                    out[i * m + 0] = sps * 0.1 / c;
                    out[i * m + i] = -sps * (10.0 * (double)i) / c;
                }
            };
            auto stiff_pjac = [](const double *, const double *, const int *, const int, double *) {};
            auto stiff_func = [](const double *, const double *, double *) {};

            TWIST::Modulating::SpatialSlice slice;
            slice.init(ncol, node, nnodes, t.data(), +stiff_func, +stiff_fjac, +stiff_pjac, diff, 2.0 * L0);
            slice.updateMassMatrices(p[0], p[3]);

            const size_t ns = slice.n_space;
            std::vector<double> Y(ns, 0.0);
            for (size_t i = 0; i < ns; i++) {
                Y[i] = 0.3 * std::sin(0.07 * (double)(i + 1));
            }

            TWIST::ColMat::BoundaryConditions rbc;
            TWIST::ColMat::ComplexBoundaryConditions cbc;
            rbc.makePeriodic((ptrdiff_t)node, 0);
            cbc.makePeriodic((ptrdiff_t)node, 0);
            int pmask[2] = { 0, 0 };

            TWIST::ColMat::Matrix base_mat, real_mat;
            base_mat.update(+stiff_fjac, +stiff_pjac, (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)ncol, 0, slice.unscaled_spatial_period, slice.h, Y.data(), p, pmask, nullptr, &rbc);

            real_mat.copyPartitionsFrom(base_mat, &rbc, false);
            real_mat.addMassBlockSparse(slice.m_nnz, slice.m_rows, slice.m_cols, slice.m_vals, slice.c_A, slice.c_b, slice.h, -3.5, false);
            real_mat.factor();

            TWIST::ColMat::Matrix real_ref;
            real_ref.copyPartitionsFrom(base_mat, &rbc, true);
            real_ref.addMassBlock(slice.M, slice.c_A, slice.c_b, slice.h, -3.5, true);

            std::vector<double> b_r(ns), x_r(ns), r_r(ns);
            for (size_t i = 0; i < ns; i++) {
                b_r[i] = 1e3 * std::cos(0.13 * (double)(i + 1));
            }
            real_mat.solve(b_r.data(), x_r.data());
            real_ref.gemv(0.0, r_r.data(), 1.0, x_r.data());
            double err_r = 0.0, norm_br = 0.0;
            for (size_t i = 0; i < ns; i++) {
                const double d = r_r[i] - b_r[i];
                err_r += d * d;
                norm_br += b_r[i] * b_r[i];
            }
            const double rel_r = std::sqrt(err_r) / std::sqrt(norm_br);
            TWIST_TEST_CHECK(rel_r < 1e-13);

            // Complex single RHS and nrhs=64
            TWIST::ColMat::ComplexMatrix cmat, cref;
            const std::complex<double> cscale(-2.6, 3.05);
            cmat.copyPartitionsFrom(base_mat, &cbc, false);
            cmat.addMassBlockSparse(slice.m_nnz, slice.m_rows, slice.m_cols, slice.m_vals, slice.c_A, slice.c_b, slice.h, cscale, false);
            cmat.factor();

            cref.copyPartitionsFrom(base_mat, &cbc, true);
            cref.addMassBlock(slice.M, slice.c_A, slice.c_b, slice.h, cscale, true);

            constexpr ptrdiff_t K = 64;
            std::vector<std::complex<double>> b_c(ns * (size_t)K), x_c(ns * (size_t)K), r_c(ns * (size_t)K);
            for (ptrdiff_t col = 0; col < K; col++) {
                for (size_t i = 0; i < ns; i++) {
                    b_c[(size_t)col * ns + i] = std::complex<double>(1e3 * std::sin(0.11 * (double)(i + (size_t)col + 1)), -5e2 * std::cos(0.07 * (double)(i + (size_t)col)));
                }
            }
            cmat.solve(b_c.data(), x_c.data());
            cref.gemv(0.0, r_c.data(), 1.0, x_c.data());
            double err_c1 = 0.0, norm_bc1 = 0.0;
            for (size_t i = 0; i < ns; i++) {
                err_c1 += std::norm(r_c[i] - b_c[i]);
                norm_bc1 += std::norm(b_c[i]);
            }
            const double rel_c1 = std::sqrt(err_c1) / std::sqrt(norm_bc1);
            TWIST_TEST_CHECK(rel_c1 < 1e-13);

            cmat.solve(b_c.data(), x_c.data(), K);
            cref.gemm(K, 0.0, r_c.data(), 1.0, x_c.data());
            double err_cb = 0.0, norm_bcb = 0.0;
            for (size_t i = 0; i < ns * (size_t)K; i++) {
                err_cb += std::norm(r_c[i] - b_c[i]);
                norm_bcb += std::norm(b_c[i]);
            }
            const double rel_cb = std::sqrt(err_cb) / std::sqrt(norm_bcb);
            fmt::println("nparam=0 stiff rel_res: real={:.3e}, c1={:.3e}, c64={:.3e}", rel_r, rel_c1, rel_cb);
            TWIST_TEST_CHECK(rel_cb < 1e-13);
        }

        // Verify ColMat::linalg::gemm and trsm inside an OpenMP parallel region with OpenBLASThreadContext(1)
        void test_openmp_blas3_dispatch(TestContext &)
        {
            const int M = 36, N = 18, K = 36;
            std::vector<double> L((size_t)(M * M), 0.0), A((size_t)(M * K), 0.0), B((size_t)(K * N), 0.0);
            for (int j = 0; j < M; j++) {
                L[(size_t)(j * M + j)] = 2.0 + 0.05 * (double)j;
                for (int i = j + 1; i < M; i++) {
                    L[(size_t)(j * M + i)] = 0.02 * std::sin(0.3 * (double)(i + j));
                }
                for (int i = 0; i < K; i++) {
                    A[(size_t)(i * M + j)] = std::cos(0.11 * (double)(j + 3 * i));
                }
            }
            for (int j = 0; j < N; j++) {
                for (int i = 0; i < K; i++) {
                    B[(size_t)(j * K + i)] = std::sin(0.17 * (double)(i + 5 * j));
                }
            }

            std::vector<double> C_seq((size_t)(M * N), 0.1), C_omp((size_t)(M * N), 0.1);
            std::vector<double> X_seq = B, X_omp = B;
            TWIST::ColMat::linalg::gemm<double>("N", "N", M, N, K, -1.0, A.data(), M, B.data(), K, 1.0, C_seq.data(), M);
            TWIST::ColMat::linalg::trsm<double>("L", "L", "N", "U", M, N, 1.0, L.data(), M, X_seq.data(), M);

            {
                OpenBLASThreadContext blas_guard(1);
#pragma omp parallel for schedule(static) num_threads(2)
                for (int tid = 0; tid < 2; tid++) {
                    if (tid == 0) {
                        TWIST::ColMat::linalg::gemm<double>("N", "N", M, N, K, -1.0, A.data(), M, B.data(), K, 1.0, C_omp.data(), M);
                        TWIST::ColMat::linalg::trsm<double>("L", "L", "N", "U", M, N, 1.0, L.data(), M, X_omp.data(), M);
                    }
                }
            }

            double max_gemm_err = 0.0, max_trsm_err = 0.0;
            for (size_t i = 0; i < C_seq.size(); i++) {
                max_gemm_err = std::max(max_gemm_err, std::abs(C_seq[i] - C_omp[i]));
            }
            for (size_t i = 0; i < X_seq.size(); i++) {
                max_trsm_err = std::max(max_trsm_err, std::abs(X_seq[i] - X_omp[i]));
            }
            fmt::println("tcolmat OpenMP BLAS3 dispatch (36x18): gemm_err={:.3e}, trsm_err={:.3e}", max_gemm_err, max_trsm_err);
            TWIST_TEST_CHECK(max_gemm_err < 1e-13);
            TWIST_TEST_CHECK(max_trsm_err < 1e-13);
        }
    } // namespace

    TestSuite make_colmat_suite()
    {
        return TestSuite{
            "colmat",
            "Collocation matrix linear solvers (dense, UMFPACK, mixed, tree, addMassBlock, OpenMP BLAS3)",
            {
            { "solver_comparison_random", test_solver_comparison_random, false },
            { "add_mass_block", test_add_mass_block, false },
            { "nparam0_stiff_accuracy", test_nparam0_stiff_accuracy, false },
            { "openmp_blas3_dispatch", test_openmp_blas3_dispatch, false },
            },
        };
    }
} // namespace TWIST::Tests
