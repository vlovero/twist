#include "bench_load_helper.h"
#include "benchmark/benchmark.h"
#include "collocator.h"
#include "linalg.h"
#include <algorithm>
#include <random>
#include <vector>

void gemv_1(const TWIST::Sparse::RealCSCMatrix &A, const double beta, double *y, const double alpha, const double *x)
{
    const ptrdiff_t ncols = A.ncols;
    const int64_t *Ap = A.Ap;
    const int64_t *Ai = A.Ai;
    const double *Ax = A.Ax;

    ptrdiff_t i, j;

    for (i = 0; i < ncols; i++) {
        y[i] *= beta;
    }
    for (i = 0; i < ncols; i++) {
        for (j = Ap[i]; j < Ap[i + 1]; j++) {
            y[Ai[j]] += alpha * (Ax[j] * x[i]);
        }
    }
}

void gemv_2(const TWIST::Sparse::RealCSCMatrix &A, const double beta, double *y, const double alpha, const double *x)
{
    const ptrdiff_t ncols = A.ncols;
    const int64_t *Ap = A.Ap;
    const int64_t *Ai = A.Ai;
    const double *Ax = A.Ax;

    ptrdiff_t i, j, start, stop1;

    for (i = 0; i < ncols; i++) {
        y[i] *= beta;
    }
#pragma omp parallel for private(i, j, start, stop1)
    for (i = 0; i < ncols; i++) {
        start = Ap[i];
        stop1 = Ap[i + 1];
        double *rwork = (double *)alloca((stop1 - start) * sizeof(double));
        ptrdiff_t *iwork = (ptrdiff_t *)alloca((stop1 - start) * sizeof(ptrdiff_t));
        for (j = start; j < stop1; j++) {
            rwork[j - start] = alpha * (Ax[j] * x[i]);
            iwork[j - start] = Ai[j];
        }
#pragma omp critical
        for (j = 0; j < (stop1 - start); j++) {
            y[iwork[j]] += rwork[j];
        }
    }
}

void gemv_3(const TWIST::Sparse::RealCSCMatrix &A, const double beta, double *y, const double alpha, const double *x)
{
    const ptrdiff_t ncols = A.ncols;
    const int64_t *Ap = A.Ap;
    const int64_t *Ai = A.Ai;
    const double *Ax = A.Ax;

    ptrdiff_t i, j, start, stop1;

    for (i = 0; i < ncols; i++) {
        y[i] *= beta;
    }
    double *rwork = (double *)calloc(omp_get_max_threads() * ncols, sizeof(double));

#pragma omp parallel for private(i, j, start, stop1)
    for (i = 0; i < ncols; i++) {
        start = Ap[i];
        stop1 = Ap[i + 1];
        double *rwork_local = &rwork[omp_get_thread_num() * ncols];
        for (j = start; j < stop1; j++) {
            rwork_local[Ai[j]] += alpha * (Ax[j] * x[i]);
        }
    }

    for (j = 0; j < omp_get_max_threads(); j++) {
        for (i = 0; i < ncols; i++) {
            y[i] += rwork[j * ncols + i];
        }
    }

    free(rwork);
}

static void BM_gemv_1(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator("tp06", 0);
    auto A = collocator.getBaseJacobian();
    std::vector<double> x(A.ncols, 0.1);
    std::vector<double> y(A.ncols);
    for (auto _ : state) {
        gemv_1(A, 0.0, y.data(), 1.0, x.data());
    }
}

static void BM_gemv_2(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator("tp06", 0);
    auto A = collocator.getBaseJacobian();
    std::vector<double> x(A.ncols, 0.1);
    std::vector<double> y(A.ncols);
    for (auto _ : state) {
        gemv_2(A, 0.0, y.data(), 1.0, x.data());
    }
}

static void BM_gemv_3(benchmark::State &state)
{
    TWIST::Collocator collocator = load_benchmark_collocator("tp06", 0);
    auto A = collocator.getBaseJacobian();
    std::vector<double> x(A.ncols, 0.1);
    std::vector<double> y(A.ncols);
    for (auto _ : state) {
        gemv_3(A, 0.0, y.data(), 1.0, x.data());
    }
}


static void apply_args(benchmark::internal::Benchmark *b)
{
    b->MinTime(2.0);
    b->Unit(benchmark::kMillisecond);
}


BENCHMARK(BM_gemv_1)->Apply(apply_args);
BENCHMARK(BM_gemv_2)->Apply(apply_args);
BENCHMARK(BM_gemv_3)->Apply(apply_args);

BENCHMARK_MAIN();
