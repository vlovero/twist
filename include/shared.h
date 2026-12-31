#pragma once

#include "fmt/core.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>


#define RP(T) T *__restrict


template <class T, class... Ts>
std::array<T, sizeof...(Ts)> cast_array(Ts &&...ts)
{
    return { { (T)(ts)... } };
}

typedef std::vector<std::pair<int, double>> diffusion_t;

typedef void (*func_t)(const double *z, const double *p, double *out);
typedef void (*pjac_t)(const double *z, const double *p, const int *pmask, const int nparam, double *out);
typedef void (*fpjac_t)(const double *z, const double *p, const int *pmask, const int nparam, double *out);
typedef void (*fhess_vec_t)(const double *z, const double *p, const double *v, double *out);
typedef void (*fcpjac_t)(const double *z, const double *p, const int *pmask, const int nparam, double *out);


namespace TWIST
{
    // maybe I'll use single precision later?
    // for now just define it as T so I can do `typename T`

    constexpr int max_nparam = 2;
    constexpr int pulse_max_nparam = 3;
    using T = double;

    enum FileType : int
    {
        continuation,
        spectrum,
        bifurcation_points,
        preprocess,
        simulation,
        hopf_continuation,
        pulse_continuation,
        bifurcation_continuation
    };

    /// @brief HDF5 continuation archive layout version.
    enum class ArchiveFormat : int
    {
        legacy_v1 = 1,
        multi_branch_v2 = 2
    };

    /// @brief Kind of solution branch stored inside a continuation archive.
    enum class BranchType : int
    {
        periodic = 0,
        standing,
        pulse,
        modulating,
        bifurcation_2p
    };

    enum SolutionTypes : uint64_t
    {
        regular = 0,
        saddleNode,
        branchPoint,
        torusPoint,
        foldPeriodic,
        periodDoubling,
        neimarkSacker,
        standingWave,
        cusp,
        bogdanovTakens,
        generalizedHopf,
        zeroHopf,
        doubleHopf,
        foldFlip
    };

    struct ContinuationBounds
    {
        T ds, dsmin, dsmax, parmin, parmax, geps;
        int min_nodes_adapt, max_nodes_adapt, allow_mesh_adaptation;
        bool stop_on_speed_sign_change = true;
    };

    enum SpectrumStrategy
    {
        ggev4 = 0,
        shiftAndInvert,
        ggev3,
        ggev5
    };

    /// @brief Linear solver backend for steady-wave collocation Newton systems.
    enum class LinearSolver
    {
        tree = 0,
        btree,
        colmat,
        umfpack
    };

    template <typename T>
    T sign(const T x)
    {
        return (x < 0) ? (T)(-1) : (T)1;
    }

    template <typename T>
    void time_code(const std::string_view what_it_is, T lambda_expression)
    {
        auto start_time = std::chrono::high_resolution_clock::now();
        lambda_expression();
        auto stop_time = std::chrono::high_resolution_clock::now();
        double total_time = std::chrono::duration<double>(stop_time - start_time).count();
        fmt::println("{} took {:.3} seconds", what_it_is, total_time);
    }

    inline int read_positive_int_env(const char *env_name, int fallback)
    {
        if (const char *env = getenv(env_name)) {
            char *end = nullptr;
            const long val = strtol(env, &end, 10);
            if (end != env && val > 0) {
                while (*end == ' ' || *end == '\t') {
                    ++end;
                }
                if (*end == '\0') {
                    return (val > std::numeric_limits<int>::max()) ? std::numeric_limits<int>::max() : (int)val;
                }
            }
        }
        return fallback;
    }
} // namespace TWIST

template <typename T>
struct IsComplex : public std::false_type
{
};


template <typename T>
struct IsComplex<std::complex<T>> : public std::true_type
{
};

template <typename T>
constexpr bool is_complex()
{
    return IsComplex<T>::value;
}

template <typename T>
struct TypeOfData
{
    using type = T;
};

template <typename T>
struct TypeOfData<std::complex<T>>
{
    using type = T;
};

template <typename T>
typename TypeOfData<T>::type norm2(const T *x, size_t n)
{
    size_t i;
    std::remove_const_t<typename TypeOfData<T>::type> acc = 0;

    for (i = 0; i < n; i++) {
        if constexpr (is_complex<T>()) {
            typename TypeOfData<T>::type tmp = std::abs(x[i]);
            acc += tmp * tmp;
        }
        else {
            acc += x[i] * x[i];
        }
    }

    return std::sqrt(acc);
}

template <typename T>
typename TypeOfData<T>::type norminf(const T *x, size_t n)
{
    size_t i;
    std::remove_const_t<typename TypeOfData<T>::type> acc = 0;

    for (i = 0; i < n; i++) {
        acc = std::max(acc, std::abs(x[i]));
    }

    return acc;
}

template <typename T>
void normalize(T *x, const size_t n)
{
    const auto normx = norm2(x, n);
    for (size_t i = 0; i < n; i++) {
        x[i] /= normx;
    }
}

template <typename T>
T inner(const T *x, const T *y, size_t n)
{
    size_t i;
    std::remove_const_t<T> acc = 0;

    for (i = 0; i < n; i++) {
        if constexpr (is_complex<T>()) {
            acc += std::conj(x[i]) * y[i];
        }
        else {
            acc += x[i] * y[i];
        }
    }

    return acc;
}

std::vector<std::string_view> split(const std::string &text, const std::string &delimeter);
std::string get_program_argv();
char **get_program_raw_argv();
void set_program_args(int argc, char **argv);
