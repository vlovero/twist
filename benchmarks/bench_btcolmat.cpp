#include "bench_load_helper.h"
#include "benchmark/benchmark.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "experimental/btcolmat.h"
#include "fmt/core.h"
#include "libloader.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    /**
     * @brief Cached model data so setup is performed once per model instead of every benchmark case.
     */
    struct ModelFixture
    {
        TWIST::Collocator collocator;
        func_t fjac = nullptr;
        pjac_t pjac = nullptr;
        ptrdiff_t ngrid = 0;
        ptrdiff_t node = 0;
        ptrdiff_t ncol = 0;
        ptrdiff_t nparam = 1;
        double L = 0.0;
        int pmask[2] = { 0, 0 };
        double *V = nullptr;
        TWIST::ColMat::BoundaryConditions bc;

        ModelFixture(const std::string &model_name, const int target_ngrid = -1) : collocator(load_benchmark_collocator(model_name, 0))
        {
            if (target_ngrid > 0 && (int)collocator.getNNodes() != target_ngrid) {
                if (collocator.solveWithAdaptation(1, 1e-12, (size_t)target_ngrid, (size_t)target_ngrid, 0.0, std::pow(0.5, 15), 100, false)) {
                    throw std::runtime_error(fmt::format("Collocator adaptation failed for '{}' with {} grid points", model_name, target_ngrid));
                }
            }
            auto A = collocator.getBaseJacobian();
            ngrid = (ptrdiff_t)collocator.getNNodes();
            node = (ptrdiff_t)collocator.getNode();
            ncol = (ptrdiff_t)collocator.getNStages();
            nparam = 1;
            L = collocator.unscaledSpatialPeriod();
            pmask[0] = 0;
            pmask[1] = (int)collocator.getContinuationParameterIndex();
            const TWIST::LibHandle &handle = collocator.getLibHandle();
            fjac = TWIST::load_symbol<func_t>(handle, "fjac");
            pjac = TWIST::load_symbol<pjac_t>(handle, "pjac");
            bc.makePeriodic(node, nparam);
            make_V(V, A, nparam);
        }

        ModelFixture(const ModelFixture &) = delete;
        ModelFixture &operator=(const ModelFixture &) = delete;

        ~ModelFixture()
        {
            if (V != nullptr) {
                free(V);
                V = nullptr;
            }
        }
    };

    const ModelFixture &get_fixture(const std::string &model_name, const int target_ngrid = -1)
    {
        if (model_name == "fhn" && target_ngrid <= 0) {
            static ModelFixture fx("fhn", -1);
            return fx;
        }
        if (model_name == "fhn" && target_ngrid == 200) {
            static ModelFixture fx("fhn", 200);
            return fx;
        }
        if (model_name == "tp06" && target_ngrid <= 0) {
            static ModelFixture fx("tp06", -1);
            return fx;
        }
        if (model_name == "tnnp_full_m_p" && target_ngrid <= 0) {
            static ModelFixture fx("tnnp_full_m_p", -1);
            return fx;
        }
        throw std::runtime_error(fmt::format("Unsupported fixture ({}, {})", model_name, target_ngrid));
    }

    /**
     * @brief Compute max-abs difference between two vectors of length n.
     */
    template <typename data_t>
    double max_abs_diff(const data_t *a, const data_t *b, const size_t n)
    {
        double err = 0.0;
        for (size_t i = 0; i < n; i++) {
            err = std::max(err, std::abs(a[i] - b[i]));
        }
        return err;
    }

    /**
     * @brief Run comprehensive numerical correctness tests comparing BranchColMat against ColMat.
     *
     * Verifies real (nparam = 0 and nparam = 1) and complex matrices across multiple branch
     * counts (1, 2, 3, 4, 7, 8, 10) for: dense, gemv, gemm, gemvTranspose, solve (1 & multi RHS),
     * solveTranspose, and updateJustBC.
     */
    void verify_correctness()
    {
        const ModelFixture &fx = get_fixture("fhn", -1);
        const int thread_counts[] = { 1, 2, 3, 4, 7, 8, 10 };

        // Reference ColMat::Matrix (nparam = 1)
        TWIST::ColMat::Matrix ref_mat;
        TWIST::ColMat::BoundaryConditions ref_bc;
        ref_bc.makePeriodic(fx.node, fx.nparam);
        ref_mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &ref_bc);

        const ptrdiff_t N = ref_mat.size();
        const ptrdiff_t nrhs = 4;

        std::vector<double> x_true((size_t)N), b((size_t)N), b_ref((size_t)N), b_bt((size_t)N), x_sol((size_t)N);
        std::vector<double> X_true((size_t)(N * nrhs)), B_ref((size_t)(N * nrhs)), B_bt((size_t)(N * nrhs)), X_sol((size_t)(N * nrhs));
        for (ptrdiff_t i = 0; i < N; i++) {
            x_true[(size_t)i] = std::sin(0.37 * (double)(i + 1)) + 0.25 * std::cos(0.13 * (double)i);
        }
        for (ptrdiff_t j = 0; j < nrhs; j++) {
            for (ptrdiff_t i = 0; i < N; i++) {
                X_true[(size_t)(j * N + i)] = std::sin(0.29 * (double)(i + 1) + 0.7 * (double)(j + 1));
            }
        }

        ref_mat.gemv(0.0, b_ref.data(), 1.0, x_true.data());
        ref_mat.gemm(nrhs, 0.0, B_ref.data(), 1.0, X_true.data());

        std::vector<double> bt_rhs_ref((size_t)N), bt_rhs_bt((size_t)N);
        ref_mat.gemvTranspose(0.0, bt_rhs_ref.data(), 1.0, x_true.data());

        double *ref_dense = ref_mat.dense(true);

        for (const int nt : thread_counts) {
            omp_set_num_threads(nt);
            TWIST::Experimental::BranchColMat::Matrix bt_mat;
            TWIST::ColMat::BoundaryConditions bt_bc;
            bt_bc.makePeriodic(fx.node, fx.nparam);
            bt_mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bt_bc);

            // 1. Dense equality (check on nt == 1 and nt == 7)
            if (nt == 1 || nt == 7) {
                double *bt_dense = bt_mat.dense(true);
                const double derr = max_abs_diff(ref_dense, bt_dense, (size_t)(N * N));
                free(bt_dense);
                if (derr > 1e-14) {
                    throw std::runtime_error(fmt::format("dense() mismatch at nt={}: {:.3e}", nt, derr));
                }
            }

            // 2. gemv / gemm / gemvTranspose
            bt_mat.gemv(0.0, b_bt.data(), 1.0, x_true.data());
            bt_mat.gemm(nrhs, 0.0, B_bt.data(), 1.0, X_true.data());
            bt_mat.gemvTranspose(0.0, bt_rhs_bt.data(), 1.0, x_true.data());

            const double gemv_err = max_abs_diff(b_ref.data(), b_bt.data(), (size_t)N);
            const double gemm_err = max_abs_diff(B_ref.data(), B_bt.data(), (size_t)(N * nrhs));
            const double gemvt_err = max_abs_diff(bt_rhs_ref.data(), bt_rhs_bt.data(), (size_t)N);
            if (gemv_err > 1e-12 || gemm_err > 1e-12 || gemvt_err > 1e-12) {
                throw std::runtime_error(fmt::format("matvec mismatch at nt={}: gemv={:.3e} gemm={:.3e} gemvT={:.3e}", nt, gemv_err, gemm_err, gemvt_err));
            }

            // 3. Single-RHS solve (nparam = 1)
            bt_mat.solve(b_ref.data(), x_sol.data());
            const double sol_err = max_abs_diff(x_true.data(), x_sol.data(), (size_t)N);
            if (sol_err > 1e-10) {
                throw std::runtime_error(fmt::format("solve(1) accuracy failed at nt={}: fwd_err={:.3e}", nt, sol_err));
            }

            // 4. Multi-RHS solve (nparam = 1, nrhs = 4)
            bt_mat.solve(B_ref.data(), X_sol.data(), nrhs);
            const double solm_err = max_abs_diff(X_true.data(), X_sol.data(), (size_t)(N * nrhs));
            if (solm_err > 1e-10) {
                throw std::runtime_error(fmt::format("solve({}) accuracy failed at nt={}: fwd_err={:.3e}", nrhs, nt, solm_err));
            }

            // 5. Transpose solve (nparam = 1)
            bt_mat.solveTranspose(bt_rhs_ref.data(), x_sol.data());
            const double solt_err = max_abs_diff(x_true.data(), x_sol.data(), (size_t)N);
            if (solt_err > 1e-10) {
                throw std::runtime_error(fmt::format("solveTranspose() accuracy failed at nt={}: fwd_err={:.3e}", nt, solt_err));
            }

            // 6. updateJustBC (switch to anti-periodic)
            TWIST::ColMat::BoundaryConditions ap_bc;
            ap_bc.makeAntiPeriodic(fx.node, fx.nparam);
            bt_mat.updateJustBC(&ap_bc);
            bt_mat.gemv(0.0, b.data(), 1.0, x_true.data());
            bt_mat.solve(b.data(), x_sol.data());
            const double bc_err = max_abs_diff(x_true.data(), x_sol.data(), (size_t)N);
            if (bc_err > 1e-10) {
                throw std::runtime_error(fmt::format("updateJustBC() solve failed at nt={}: fwd_err={:.3e}", nt, bc_err));
            }

            // 7. nparam = 0 real solve + complex solve with phase shift
            {
                TWIST::Experimental::BranchColMat::Matrix mat0;
                TWIST::ColMat::Matrix ref0;
                TWIST::ColMat::BoundaryConditions bc0, rbc0;
                bc0.makeAntiPeriodic(fx.node, 0);
                rbc0.makeAntiPeriodic(fx.node, 0);
                mat0.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, 0, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, nullptr, &bc0);
                ref0.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, 0, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, nullptr, &rbc0);
                const ptrdiff_t N0 = mat0.size();
                std::vector<double> xt0((size_t)N0), b0((size_t)N0), xs0((size_t)N0), xr0((size_t)N0), res0((size_t)N0);
                for (ptrdiff_t i = 0; i < N0; i++) {
                    xt0[(size_t)i] = std::cos(0.41 * (double)(i + 1));
                }
                mat0.gemv(0.0, b0.data(), 1.0, xt0.data());
                mat0.solve(b0.data(), xs0.data());
                ref0.solve(b0.data(), xr0.data());
                res0 = b0;
                mat0.gemv(1.0, res0.data(), -1.0, xs0.data());
                const double bwd0 = max_abs_diff(res0.data(), std::vector<double>((size_t)N0, 0.0).data(), (size_t)N0);
                const double diff0 = max_abs_diff(xs0.data(), xr0.data(), (size_t)N0);
                const double err0 = max_abs_diff(xt0.data(), xs0.data(), (size_t)N0);
                const double rerr0 = max_abs_diff(xt0.data(), xr0.data(), (size_t)N0);
                if (bwd0 > 1e-11 || err0 > std::max(1e-10, 10.0 * rerr0)) {
                    throw std::runtime_error(fmt::format("nparam=0 solve failed at nt={}: fwd={:.3e} ref_fwd={:.3e} diff={:.3e} bwd={:.3e}", nt, err0, rerr0, diff0, bwd0));
                }

                // Complex matrix with phase-shift BC
                TWIST::Experimental::BranchColMat::ComplexMatrix cmat;
                TWIST::ColMat::ComplexMatrix cref;
                TWIST::ColMat::ComplexBoundaryConditions cbc, rcbc;
                cbc.makePhaseShift(0.75, fx.node, 0, nullptr);
                rcbc.makePhaseShift(0.75, fx.node, 0, nullptr);
                cmat.copyPartitionsFrom(mat0, &cbc, true);
                cref.copyPartitionsFrom(ref0, &rcbc, true);
                std::vector<std::complex<double>> cxt((size_t)N0), cb((size_t)N0), cxs((size_t)N0), cxr((size_t)N0);
                for (ptrdiff_t i = 0; i < N0; i++) {
                    cxt[(size_t)i] = std::complex<double>(std::sin(0.23 * (double)(i + 1)), std::cos(0.19 * (double)(i + 1)));
                }
                cmat.gemv(0.0, cb.data(), 1.0, cxt.data());
                cmat.solve(cb.data(), cxs.data());
                cref.solve(cb.data(), cxr.data());
                const double cerr = max_abs_diff(cxt.data(), cxs.data(), (size_t)N0);
                const double crerr = max_abs_diff(cxt.data(), cxr.data(), (size_t)N0);
                if (cerr > std::max(1e-10, 10.0 * crerr)) {
                    throw std::runtime_error(fmt::format("complex solve failed at nt={}: fwd={:.3e} ref_fwd={:.3e}", nt, cerr, crerr));
                }

                cmat.gemvTranspose(0.0, cb.data(), 1.0, cxt.data());
                cmat.solveTranspose(cb.data(), cxs.data());
                cref.solveTranspose(cb.data(), cxr.data());
                const double cterr = max_abs_diff(cxt.data(), cxs.data(), (size_t)N0);
                const double ctrerr = max_abs_diff(cxt.data(), cxr.data(), (size_t)N0);
                if (cterr > std::max(1e-10, 10.0 * ctrerr)) {
                    throw std::runtime_error(fmt::format("complex solveTranspose failed at nt={}: fwd={:.3e} ref_fwd={:.3e}", nt, cterr, ctrerr));
                }
            }
        }

        free(ref_dense);
        fmt::println("[PASS] All BranchColMat correctness checks passed across 1, 2, 3, 4, 7, 8, 10 threads (real nparam=0/1, multi-RHS, transpose, updateJustBC, complex).");
    }
} // namespace

// ============================================================================
// Pure Factorization Scaling Benchmarks (copyPartitionsFrom excluded from timing)
// ============================================================================

template <StringLiteral name, int TargetNGrid = -1>
static void BM_tcolmat_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::ColMat::Matrix base;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    base.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);

    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc_work;
    bc_work.makePeriodic(fx.node, fx.nparam);
    mat.copyPartitionsFrom(base, &bc_work, false);
    mat.factor(); // warm up allocations

    for (auto _ : state) {
        state.PauseTiming();
        mat.copyPartitionsFrom(base, &bc_work, false);
        state.ResumeTiming();
        mat.factor();
    }
    state.counters["threads"] = nthreads;
    state.counters["ngrid"] = (double)fx.ngrid;
    state.counters["node"] = (double)fx.node;
}

template <StringLiteral name, int TargetNGrid = -1>
static void BM_btcolmat_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::Experimental::BranchColMat::Matrix base;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    base.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);

    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc_work;
    bc_work.makePeriodic(fx.node, fx.nparam);
    mat.copyPartitionsFrom(base, &bc_work, false);
    mat.factor(); // warm up allocations

    for (auto _ : state) {
        state.PauseTiming();
        mat.copyPartitionsFrom(base, &bc_work, false);
        state.ResumeTiming();
        mat.factor();
    }
    state.counters["threads"] = nthreads;
    state.counters["ngrid"] = (double)fx.ngrid;
    state.counters["node"] = (double)fx.node;
}

// ============================================================================
// Combined Update + Factor Scaling Benchmarks (end-to-end Newton step assembly)
// ============================================================================

template <StringLiteral name, int TargetNGrid = -1>
static void BM_tcolmat_update_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
    mat.factor();

    for (auto _ : state) {
        mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
        mat.factor();
    }
    state.counters["threads"] = nthreads;
}

template <StringLiteral name, int TargetNGrid = -1>
static void BM_btcolmat_update_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
    mat.factor();

    for (auto _ : state) {
        mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
        mat.factor();
    }
    state.counters["threads"] = nthreads;
}

// ============================================================================
// Solve Scaling Benchmarks (already factored, single RHS and multi RHS)
// ============================================================================

template <StringLiteral name, int TargetNGrid = -1, int NRHS = 1>
static void BM_tcolmat_solve(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
    mat.factor();

    const ptrdiff_t N = mat.size();
    std::vector<double> x_true((size_t)(N * NRHS), 1.0), b((size_t)(N * NRHS)), x((size_t)(N * NRHS));
    if constexpr (NRHS == 1) {
        mat.gemv(0.0, b.data(), 1.0, x_true.data());
    }
    else {
        mat.gemm(NRHS, 0.0, b.data(), 1.0, x_true.data());
    }

    for (auto _ : state) {
        if constexpr (NRHS == 1) {
            mat.solve(b.data(), x.data());
        }
        else {
            mat.solve(b.data(), x.data(), NRHS);
        }
        benchmark::DoNotOptimize(x.data());
    }
    state.counters["threads"] = nthreads;
}

template <StringLiteral name, int TargetNGrid = -1, int NRHS = 1>
static void BM_btcolmat_solve(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);
    mat.factor();

    const ptrdiff_t N = mat.size();
    std::vector<double> x_true((size_t)(N * NRHS), 1.0), b((size_t)(N * NRHS)), x((size_t)(N * NRHS));
    if constexpr (NRHS == 1) {
        mat.gemv(0.0, b.data(), 1.0, x_true.data());
    }
    else {
        mat.gemm(NRHS, 0.0, b.data(), 1.0, x_true.data());
    }

    for (auto _ : state) {
        if constexpr (NRHS == 1) {
            mat.solve(b.data(), x.data());
        }
        else {
            mat.solve(b.data(), x.data(), NRHS);
        }
        benchmark::DoNotOptimize(x.data());
    }
    state.counters["threads"] = nthreads;
}

// ============================================================================
// GEMM Scaling Benchmarks
// ============================================================================

template <StringLiteral name, int TargetNGrid = -1, int NRHS = 8>
static void BM_tcolmat_gemm(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);

    const ptrdiff_t N = mat.size();
    std::vector<double> x((size_t)(N * NRHS), 1.0), y((size_t)(N * NRHS), 0.0);

    for (auto _ : state) {
        mat.gemm(NRHS, 0.0, y.data(), 1.0, x.data());
        benchmark::DoNotOptimize(y.data());
    }
    state.counters["threads"] = nthreads;
}

template <StringLiteral name, int TargetNGrid = -1, int NRHS = 8>
static void BM_btcolmat_gemm(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const ModelFixture &fx = get_fixture(name.value, TargetNGrid);
    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.collocator.h(), fx.collocator.y(), fx.collocator.p(), fx.pmask, fx.V, &bc);

    const ptrdiff_t N = mat.size();
    std::vector<double> x((size_t)(N * NRHS), 1.0), y((size_t)(N * NRHS), 0.0);

    for (auto _ : state) {
        mat.gemm(NRHS, 0.0, y.data(), 1.0, x.data());
        benchmark::DoNotOptimize(y.data());
    }
    state.counters["threads"] = nthreads;
}

static void apply_thread_scaling(benchmark::internal::Benchmark *b)
{
    const int max_t = omp_get_max_threads();
    const int candidates[] = { 1, 2, 4, 6, 8, 10, 12, 16 };
    for (const int t : candidates) {
        if (t <= max_t) {
            b->Arg(t);
        }
    }
    b->UseRealTime();
    b->Unit(benchmark::kMillisecond);
}

// Factorization scaling: fhn (default), fhn (200 grid), tp06, tnnp_full_m_p
BENCHMARK(BM_tcolmat_factor<"fhn">)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_factor<"fhn">)->Apply(apply_thread_scaling);

BENCHMARK(BM_tcolmat_factor<"fhn", 200>)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_factor<"fhn", 200>)->Apply(apply_thread_scaling);

BENCHMARK(BM_tcolmat_factor<"tp06">)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_factor<"tp06">)->Apply(apply_thread_scaling);

BENCHMARK(BM_tcolmat_factor<"tnnp_full_m_p">)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_factor<"tnnp_full_m_p">)->Apply(apply_thread_scaling);

// End-to-end Update + Factor scaling
BENCHMARK(BM_tcolmat_update_factor<"tp06">)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_update_factor<"tp06">)->Apply(apply_thread_scaling);

// Solve scaling (1 RHS and 8 RHS)
BENCHMARK(BM_tcolmat_solve<"tp06", -1, 1>)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_solve<"tp06", -1, 1>)->Apply(apply_thread_scaling);

BENCHMARK(BM_tcolmat_solve<"tp06", -1, 8>)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_solve<"tp06", -1, 8>)->Apply(apply_thread_scaling);

// GEMM scaling (8 RHS)
BENCHMARK(BM_tcolmat_gemm<"tp06", -1, 8>)->Apply(apply_thread_scaling);
BENCHMARK(BM_btcolmat_gemm<"tp06", -1, 8>)->Apply(apply_thread_scaling);

int main(int argc, char **argv)
{
    verify_correctness();

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
