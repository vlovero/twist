#include "bench_load_helper.h"
#include "benchmark/benchmark.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "libloader.h"
#include "linalg.h"
#include <algorithm>

template <StringLiteral name>
static void BM_dense(benchmark::State &state)
{
    const int N_nodes = state.range(0);
    TWIST::Collocator collocator = load_benchmark_collocator(name.value, 0);
    if (N_nodes > 0) {
        if (collocator.solveWithAdaptation(1, 1e-12, N_nodes, N_nodes, 0.0, pow(0.5, 15), 100, false)) {
            throw std::runtime_error(fmt::format("{} solver failed using {} grid points", __PRETTY_FUNCTION__, N_nodes));
        }
    }
    auto mat = collocator.getBaseJacobian();
    const int N = mat.nrows;
    int *ipiv = (int *)malloc(N * sizeof(int));
    int info;
    double *A1 = mat.dense(true);
    double *A2 = mat.dense(true);

    for (auto _ : state) {
        memcpy(A1, A2, N * N * sizeof(double));
        dgetrf(N, N, A1, N, ipiv, &info);
    }

    free(A1);
    free(A2);
    free(ipiv);

    state.SetComplexityN(state.range(0));
}

template <StringLiteral name>
static void BM_umfpack(benchmark::State &state)
{
    const int N_nodes = state.range(0);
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

    state.SetComplexityN(state.range(0));
}

template <StringLiteral name>
static void BM_mixed(benchmark::State &state)
{
    const int N_nodes = state.range(0);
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

    state.SetComplexityN(state.range(0));
}

template <StringLiteral name>
static void BM_tree(benchmark::State &state)
{
    const int N_nodes = state.range(0);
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
    state.SetComplexityN(state.range(0));
}

static void apply_args(benchmark::internal::Benchmark *b)
{
    int i, n;

    for (i = 0; i < 18; i++) {
        n = std::ceil(std::pow(2, 5 + 0.5 * i)) + 1;
        b->Args({ n });
    }
    constexpr int sizes[] = { 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193 };
    for (const auto size : sizes) {
        // b->Args({ size });
    }
    b->MinTime(2.0);
    b->Unit(benchmark::kMicrosecond);
    b->Complexity(benchmark::oAuto);
}

BENCHMARK(BM_umfpack<"fhn">)->Apply(apply_args);
BENCHMARK(BM_mixed<"fhn">)->Apply(apply_args);
BENCHMARK(BM_tree<"fhn">)->Apply(apply_args);

BENCHMARK(BM_umfpack<"br_lca">)->Apply(apply_args);
BENCHMARK(BM_mixed<"br_lca">)->Apply(apply_args);
BENCHMARK(BM_tree<"br_lca">)->Apply(apply_args);

BENCHMARK(BM_umfpack<"tnnp_full_m_p">)->Apply(apply_args);
BENCHMARK(BM_mixed<"tnnp_full_m_p">)->Apply(apply_args);
BENCHMARK(BM_tree<"tnnp_full_m_p">)->Apply(apply_args);


BENCHMARK_MAIN();
