#include "bench_load_helper.h"
#include "benchmark/benchmark.h"
#include "collocator.h"
#include "libloader.h"
#include <algorithm>

template <StringLiteral name, int N_nodes = -1>
static void BM_umfpack(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator(name.value, 0);
    if (N_nodes > 0) {
        if (collocator.solveWithAdaptation(1, 1e-12, N_nodes, N_nodes, 0.0, pow(0.5, 15), 100, false)) {
            throw std::runtime_error(fmt::format("{} solver failed using {} grid points", __PRETTY_FUNCTION__, N_nodes));
        }
    }

    for (auto _ : state) {
        auto A = collocator.getBaseJacobian();
        A.factor();
    }
}

template <StringLiteral name, int N_nodes = -1>
static void BM_mixed(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator(name.value, 0);
    if (N_nodes > 0) {
        if (collocator.solveWithAdaptation(1, 1e-12, N_nodes, N_nodes, 0.0, pow(0.5, 15), 100, false)) {
            throw std::runtime_error(fmt::format("{} solver failed using {} grid points", __PRETTY_FUNCTION__, N_nodes));
        }
    }
    TWIST::Sparse::CollocationMatrix mat;
    auto A = collocator.getBaseJacobian();
    mat.update(&A, collocator.getNNodes(), collocator.getNStages(), collocator.getNode(), 1);

    for (auto _ : state) {
        A = collocator.getBaseJacobian();
        mat.update(&A, collocator.getNNodes(), collocator.getNStages(), collocator.getNode(), 1);
        mat.factor();
    }
}

template <StringLiteral name, int N_nodes = -1>
static void BM_tree(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator(name.value, 0);
    if (N_nodes > 0) {
        if (collocator.solveWithAdaptation(1, 1e-12, N_nodes, N_nodes, 0.0, pow(0.5, 15), 100, false)) {
            throw std::runtime_error(fmt::format("{} solver failed using {} grid points", __PRETTY_FUNCTION__, N_nodes));
        }
    }
    TWIST::ColMat::Matrix mat;
    auto A = collocator.getBaseJacobian();
    const ptrdiff_t ngrid = collocator.getNNodes();
    const ptrdiff_t node = collocator.getNode();
    const ptrdiff_t ncol = collocator.getNStages();
    const ptrdiff_t nparam = 1;
    const double L = collocator.unscaledSpatialPeriod();
    const double *h = collocator.h();
    const double *y = collocator.y();
    const double *p = collocator.p();
    const int pmask[2] = { 0, (int)collocator.getContinuationParameterIndex() };
    double *V = nullptr;
    const TWIST::LibHandle &handle = collocator.getLibHandle();
    func_t fjac = TWIST::load_symbol<func_t>(handle, "fjac");
    pjac_t pjac = TWIST::load_symbol<pjac_t>(handle, "pjac");
    TWIST::ColMat::BoundaryConditions bc;
    bc.makePeriodic(node, nparam);
    make_V(V, A, nparam);

    for (auto _ : state) {
        mat.update(fjac, pjac, ngrid, node, ncol, nparam, L, h, y, p, pmask, V, &bc);
        mat.factor();
    }

    free(V);
}

static void apply_args(benchmark::internal::Benchmark *b)
{
    b->MinTime(2.0);
    b->Unit(benchmark::kMillisecond);
}

BENCHMARK(BM_umfpack<"fhn">)->Apply(apply_args);
BENCHMARK(BM_mixed<"fhn">)->Apply(apply_args);
BENCHMARK(BM_tree<"fhn">)->Apply(apply_args);


BENCHMARK(BM_umfpack<"tp06">)->Apply(apply_args);
BENCHMARK(BM_mixed<"tp06">)->Apply(apply_args);
BENCHMARK(BM_tree<"tp06">)->Apply(apply_args);

BENCHMARK(BM_umfpack<"tnnp_full_m_p">)->Apply(apply_args);
BENCHMARK(BM_mixed<"tnnp_full_m_p">)->Apply(apply_args);
BENCHMARK(BM_tree<"tnnp_full_m_p">)->Apply(apply_args);

BENCHMARK_MAIN();
