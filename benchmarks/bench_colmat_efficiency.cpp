#include "GL/gl.h"
#include "bench_load_helper.h"
#include "benchmark/benchmark.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "experimental/btcolmat.h"
#include "fmt/core.h"
#include "libloader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    /**
     * @brief Large-grid periodic traveling wave fixture built by resampling a loaded model
     *        solution onto @p target_ngrid intervals with exact Gauss-Legendre stage abscissae.
     *
     * Resampling along the physical periodic orbit keeps startup under a few milliseconds
     * even for thousands of grid points while evaluating real model Jacobians (`fjac`/`pjac`).
     */
    struct LargeGridFixture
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
        std::vector<double> h;
        std::vector<double> y;
        std::vector<double> V;
        TWIST::ColMat::BoundaryConditions bc;

        LargeGridFixture(const std::string &model_name, const ptrdiff_t target_ngrid) : collocator(load_benchmark_collocator(model_name, 0))
        {
            node = (ptrdiff_t)collocator.getNode();
            ncol = (ptrdiff_t)collocator.getNStages();
            ngrid = target_ngrid;
            nparam = 1;
            L = collocator.unscaledSpatialPeriod();
            pmask[0] = 0;
            pmask[1] = (int)collocator.getContinuationParameterIndex();

            const TWIST::LibHandle &handle = collocator.getLibHandle();
            fjac = TWIST::load_symbol<func_t>(handle, "fjac");
            pjac = TWIST::load_symbol<pjac_t>(handle, "pjac");

            // Resample the source periodic mesh nodes onto target_ngrid uniform intervals
            const ptrdiff_t src_ngrid = (ptrdiff_t)collocator.getNNodes();
            const ptrdiff_t src_bsize = (ncol + 1) * node;
            const double *src_t = collocator.t();
            const double *src_y = collocator.y();

            const ptrdiff_t nblocks = ngrid - 1;
            const ptrdiff_t bsize = (ncol + 1) * node;
            const ptrdiff_t N_state = nblocks * bsize + node;
            const ptrdiff_t N = N_state + nparam;

            h.assign((size_t)nblocks, 1.0 / (double)nblocks);
            y.assign((size_t)N_state, 0.0);

            const double *c_rk = std::get<3>(GL_methods[ncol]);

            auto sample_y = [&](const double xi, double *dst) {
                // Locate interval in src_t via binary search
                const double *it = std::upper_bound(src_t, src_t + src_ngrid, xi);
                ptrdiff_t k = (ptrdiff_t)(it - src_t) - 1;
                k = std::clamp<ptrdiff_t>(k, 0, src_ngrid - 2);
                const double t0 = src_t[k];
                const double t1 = src_t[k + 1];
                const double alpha = (t1 > t0) ? std::clamp((xi - t0) / (t1 - t0), 0.0, 1.0) : 0.0;
                const double *y0 = &src_y[k * src_bsize];
                const double *y1 = &src_y[(k + 1) * src_bsize];
                for (ptrdiff_t d = 0; d < node; d++) {
                    dst[d] = (1.0 - alpha) * y0[d] + alpha * y1[d];
                }
            };

            for (ptrdiff_t i = 0; i < nblocks; i++) {
                const double t_i = (double)i / (double)nblocks;
                sample_y(t_i, &y[(size_t)(i * bsize)]);
                for (ptrdiff_t s = 0; s < ncol; s++) {
                    const double xi = t_i + c_rk[s] * h[(size_t)i];
                    sample_y(xi, &y[(size_t)(i * bsize + (s + 1) * node)]);
                }
            }
            sample_y(1.0, &y[(size_t)(nblocks * bsize)]);

            // Build a well-conditioned smooth border row V (nparam x N) representing a phase condition
            V.assign((size_t)(N * nparam), 0.0);
            const double scale = 1.0 / (double)N_state;
            for (ptrdiff_t c = 0; c < N_state; c++) {
                V[(size_t)(c * nparam)] = scale * std::cos(2.0 * M_PI * (double)c / (double)N_state);
            }
            V[(size_t)((N - 1) * nparam)] = 1.0;

            bc.makePeriodic(node, nparam);
        }

        LargeGridFixture(const LargeGridFixture &) = delete;
        LargeGridFixture &operator=(const LargeGridFixture &) = delete;
    };

    const LargeGridFixture &get_large_fixture(const std::string &model_name, const ptrdiff_t target_ngrid)
    {
        static std::map<std::pair<std::string, ptrdiff_t>, std::unique_ptr<LargeGridFixture>> cache;
        const auto key = std::make_pair(model_name, target_ngrid);
        auto it = cache.find(key);
        if (it == cache.end()) {
            it = cache.emplace(key, std::make_unique<LargeGridFixture>(model_name, target_ngrid)).first;
        }
        return *it->second;
    }

    /**
     * @brief Record or look up the 1-thread baseline real time (seconds/iter) for a benchmark series
     *        so Google Benchmark can report speedup and parallel efficiency directly in UserCounters.
     */
    double record_or_get_t1(const std::string &series_key, const int nthreads, const double sec_per_iter)
    {
        static std::map<std::string, double> t1_map;
        if (nthreads == 1 || t1_map.find(series_key) == t1_map.end()) {
            t1_map[series_key] = sec_per_iter;
        }
        return t1_map[series_key];
    }

    void set_efficiency_counters(benchmark::State &state, const std::string &series_key, const int nthreads, const double sec_per_iter, const ptrdiff_t ngrid, const ptrdiff_t node, const ptrdiff_t N)
    {
        const double t1 = record_or_get_t1(series_key, nthreads, sec_per_iter);
        const double speedup = (sec_per_iter > 0.0) ? (t1 / sec_per_iter) : 0.0;
        const double eff_pct = (nthreads > 0) ? (100.0 * speedup / (double)nthreads) : 0.0;

        state.counters["threads"] = nthreads;
        state.counters["speedup"] = speedup;
        state.counters["eff_%"] = eff_pct;
        state.counters["ngrid"] = (double)ngrid;
        state.counters["node"] = (double)node;
        state.counters["N"] = (double)N;
    }
} // namespace

// ============================================================================
// Pure Factorization Parallel Efficiency (Large Grids)
// ============================================================================

template <StringLiteral name, ptrdiff_t NGrid>
static void BM_eff_tcolmat_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const LargeGridFixture &fx = get_large_fixture(name.value, NGrid);
    TWIST::ColMat::Matrix base;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    base.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.h.data(), fx.y.data(), fx.collocator.p(), fx.pmask, fx.V.data(), &bc);

    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc_work;
    bc_work.makePeriodic(fx.node, fx.nparam);
    mat.copyPartitionsFrom(base, &bc_work, false);
    mat.factor();

    double total_sec = 0.0;
    for (auto _ : state) {
        state.PauseTiming();
        mat.copyPartitionsFrom(base, &bc_work, false);
        state.ResumeTiming();
        const auto t0 = std::chrono::steady_clock::now();
        mat.factor();
        const auto t1 = std::chrono::steady_clock::now();
        total_sec += std::chrono::duration<double>(t1 - t0).count();
    }

    const double sec_per_iter = total_sec / (double)state.iterations();
    set_efficiency_counters(state, fmt::format("tcolmat_factor_{}_{}", name.value, NGrid), nthreads, sec_per_iter, fx.ngrid, fx.node, mat.size());
}

template <StringLiteral name, ptrdiff_t NGrid>
static void BM_eff_btcolmat_factor(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const LargeGridFixture &fx = get_large_fixture(name.value, NGrid);
    TWIST::Experimental::BranchColMat::Matrix base;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    base.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.h.data(), fx.y.data(), fx.collocator.p(), fx.pmask, fx.V.data(), &bc);

    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc_work;
    bc_work.makePeriodic(fx.node, fx.nparam);
    mat.copyPartitionsFrom(base, &bc_work, false);
    mat.factor();

    double total_sec = 0.0;
    for (auto _ : state) {
        state.PauseTiming();
        mat.copyPartitionsFrom(base, &bc_work, false);
        state.ResumeTiming();
        const auto t0 = std::chrono::steady_clock::now();
        mat.factor();
        const auto t1 = std::chrono::steady_clock::now();
        total_sec += std::chrono::duration<double>(t1 - t0).count();
    }

    const double sec_per_iter = total_sec / (double)state.iterations();
    set_efficiency_counters(state, fmt::format("btcolmat_factor_{}_{}", name.value, NGrid), nthreads, sec_per_iter, fx.ngrid, fx.node, mat.size());
}

// ============================================================================
// Solve Parallel Efficiency (Large Grids, Single & Multi RHS)
// ============================================================================

template <StringLiteral name, ptrdiff_t NGrid, ptrdiff_t NRHS>
static void BM_eff_tcolmat_solve(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const LargeGridFixture &fx = get_large_fixture(name.value, NGrid);
    TWIST::ColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.h.data(), fx.y.data(), fx.collocator.p(), fx.pmask, fx.V.data(), &bc);
    mat.factor();

    const ptrdiff_t N = mat.size();
    std::vector<double> x_true((size_t)(N * NRHS), 1.0), b((size_t)(N * NRHS)), x((size_t)(N * NRHS));
    if constexpr (NRHS == 1) {
        mat.gemv(0.0, b.data(), 1.0, x_true.data());
    }
    else {
        mat.gemm(NRHS, 0.0, b.data(), 1.0, x_true.data());
    }

    double total_sec = 0.0;
    for (auto _ : state) {
        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (NRHS == 1) {
            mat.solve(b.data(), x.data());
        }
        else {
            mat.solve(b.data(), x.data(), NRHS);
        }
        const auto t1 = std::chrono::steady_clock::now();
        total_sec += std::chrono::duration<double>(t1 - t0).count();
        benchmark::DoNotOptimize(x.data());
    }

    const double sec_per_iter = total_sec / (double)state.iterations();
    set_efficiency_counters(state, fmt::format("tcolmat_solve_{}_{}_{}", name.value, NGrid, NRHS), nthreads, sec_per_iter, fx.ngrid, fx.node, N);
}

template <StringLiteral name, ptrdiff_t NGrid, ptrdiff_t NRHS>
static void BM_eff_btcolmat_solve(benchmark::State &state)
{
    const int nthreads = (int)state.range(0);
    omp_set_num_threads(nthreads);

    const LargeGridFixture &fx = get_large_fixture(name.value, NGrid);
    TWIST::Experimental::BranchColMat::Matrix mat;
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(fx.node, fx.nparam);
    mat.update(fx.fjac, fx.pjac, fx.ngrid, fx.node, fx.ncol, fx.nparam, fx.L, fx.h.data(), fx.y.data(), fx.collocator.p(), fx.pmask, fx.V.data(), &bc);
    mat.factor();

    const ptrdiff_t N = mat.size();
    std::vector<double> x_true((size_t)(N * NRHS), 1.0), b((size_t)(N * NRHS)), x((size_t)(N * NRHS));
    if constexpr (NRHS == 1) {
        mat.gemv(0.0, b.data(), 1.0, x_true.data());
    }
    else {
        mat.gemm(NRHS, 0.0, b.data(), 1.0, x_true.data());
    }

    double total_sec = 0.0;
    for (auto _ : state) {
        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (NRHS == 1) {
            mat.solve(b.data(), x.data());
        }
        else {
            mat.solve(b.data(), x.data(), NRHS);
        }
        const auto t1 = std::chrono::steady_clock::now();
        total_sec += std::chrono::duration<double>(t1 - t0).count();
        benchmark::DoNotOptimize(x.data());
    }

    const double sec_per_iter = total_sec / (double)state.iterations();
    set_efficiency_counters(state, fmt::format("btcolmat_solve_{}_{}_{}", name.value, NGrid, NRHS), nthreads, sec_per_iter, fx.ngrid, fx.node, N);
}

static void apply_efficiency_sweep(benchmark::internal::Benchmark *b)
{
    const int max_t = omp_get_max_threads();
    const int candidates[] = { 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32 };
    for (const int t : candidates) {
        if (t <= max_t) {
            b->Arg(t);
        }
    }
    b->UseRealTime();
    b->MinTime(0.5);
    b->Unit(benchmark::kMillisecond);
}

// Large-grid factorization parallel efficiency
BENCHMARK(BM_eff_tcolmat_factor<"fhn", 2000>)->Apply(apply_efficiency_sweep);
BENCHMARK(BM_eff_btcolmat_factor<"fhn", 2000>)->Apply(apply_efficiency_sweep);

BENCHMARK(BM_eff_tcolmat_factor<"tp06", 800>)->Apply(apply_efficiency_sweep);
BENCHMARK(BM_eff_btcolmat_factor<"tp06", 800>)->Apply(apply_efficiency_sweep);

BENCHMARK(BM_eff_tcolmat_factor<"tnnp_full_m_p", 400>)->Apply(apply_efficiency_sweep);
BENCHMARK(BM_eff_btcolmat_factor<"tnnp_full_m_p", 400>)->Apply(apply_efficiency_sweep);

// Large-grid solve parallel efficiency (1 RHS and 8 RHS)
BENCHMARK(BM_eff_tcolmat_solve<"tp06", 800, 1>)->Apply(apply_efficiency_sweep);
BENCHMARK(BM_eff_btcolmat_solve<"tp06", 800, 1>)->Apply(apply_efficiency_sweep);

BENCHMARK(BM_eff_tcolmat_solve<"tp06", 800, 8>)->Apply(apply_efficiency_sweep);
BENCHMARK(BM_eff_btcolmat_solve<"tp06", 800, 8>)->Apply(apply_efficiency_sweep);

BENCHMARK_MAIN();
