#pragma once

#include "shared.h"
#include <complex>
#include <cstdlib>

using complex_t = std::complex<double>;
using fftw_complex = complex_t;

// Mirror the FFTW_ESTIMATE flag without including fftw3.h (which conflicts with std::complex).
#ifndef FFTW_MEASURE
#define FFTW_MEASURE (0U)
#define FFTW_DESTROY_INPUT (1U << 0)
#define FFTW_UNALIGNED (1U << 1)
#define FFTW_CONSERVE_MEMORY (1U << 2)
#define FFTW_EXHAUSTIVE (1U << 3)
#define FFTW_PRESERVE_INPUT (1U << 4)
#define FFTW_PATIENT (1U << 5)
#define FFTW_ESTIMATE (1U << 6)
#define FFTW_WISDOM_ONLY (1U << 21)
#endif

extern "C" {
    struct __plan;
    typedef struct __plan *fftw_plan;

    void fftw_destroy_plan(fftw_plan p);
    fftw_plan fftw_plan_many_dft_r2c(int rank, const int *n, int howmany, double *in, const int *inembed, int istride, int idist, fftw_complex *out, const int *onembed, int ostride, int odist, unsigned int flags);
    void fftw_execute_dft_r2c(const fftw_plan p, double *in, fftw_complex *out);
    fftw_plan fftw_plan_many_dft_c2r(int rank, const int *n, int howmany, fftw_complex *in, const int *inembed, int istride, int idist, double *out, const int *onembed, int ostride, int odist, unsigned int flags);
    void fftw_execute_dft_c2r(const fftw_plan p, fftw_complex *in, double *out);
    void *fftw_malloc(size_t n);
    void fftw_free(void *p);
}

/// @brief RAII wrapper for a batched 1D real-to-complex FFTW plan.
struct RFFTContext
{
    fftw_plan m_plan;

    RFFTContext() = delete;
    RFFTContext(const int n_grid, const int n_freq, const diffusion_t &diffusion);
    void run(double *input, fftw_complex *output) const;
    ~RFFTContext();
};

/// @brief RAII wrapper for a batched 1D complex-to-real FFTW plan.
struct IRFFTContext
{
    fftw_plan m_plan;

    IRFFTContext() = delete;
    IRFFTContext(const int n_grid, const int n_freq, const diffusion_t &diffusion);
    void run(fftw_complex *input, double *output) const;
    ~IRFFTContext();
};

/// @brief Scratch buffers for the IIF2 semi-implicit time-stepping solver.
struct IIF2Work
{
    double *m_b;
    double *m_bdiff;
    fftw_complex *m_tmp;
    bool *m_converged;

    IIF2Work() = delete;
    IIF2Work(const int n_x, const int n_y, const int n_diff);
    ~IIF2Work();
};
