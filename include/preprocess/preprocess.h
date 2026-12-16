#pragma once

#include "shared.h"
#include <tuple>
#include <vector>

namespace TWIST
{
    struct RadauIVPResult;
}

enum PreprocessingMethods
{
    DIRK5_N = 0,
    DIRK865_N,
    DIRK965_N,
    DIRK1175_N,
    DIRK5_A,
    DIRK865_A,
    DIRK965_A,
    DIRK1175_A,
    IIF2_N,
    RADAU_DG1,
    RADAU_DG2,
    RADAU_DG3,
    RADAU_DG4,
    RADAU_DG5,
    RADAU_DG6,
    RADAU_DG7,
    RADAU_DG8,
    RADAU_DG9
};

enum class SimulationMethods
{
    DIRK5 = 0,
    DIRK865,
    DIRK965,
    DIRK1175,
    IIF2,
    RADAU_DG1,
    RADAU_DG2,
    RADAU_DG3,
    RADAU_DG4,
    RADAU_DG5,
    RADAU_DG6,
    RADAU_DG7,
    RADAU_DG8,
    RADAU_DG9
};

/**
 * @brief Returns true if the given PreprocessingMethods enum value selects a Radau IIA dG initializer.
 */
inline bool is_radau_dg_preprocessing_method(const PreprocessingMethods method)
{
    return (method >= PreprocessingMethods::RADAU_DG1) && (method <= PreprocessingMethods::RADAU_DG9);
}

/**
 * @brief Maps a Radau IIA dG PreprocessingMethods enum value to its number of temporal stages s_t.
 *
 * Mapping: RADAU_DG1 -> 2, ..., RADAU_DG9 -> 10.
 */
inline size_t radau_dg_stages_for_preprocessing_method(const PreprocessingMethods method)
{
    switch (method) {
    case PreprocessingMethods::RADAU_DG1:
        return 2;
    case PreprocessingMethods::RADAU_DG2:
        return 3;
    case PreprocessingMethods::RADAU_DG3:
        return 4;
    case PreprocessingMethods::RADAU_DG4:
        return 5;
    case PreprocessingMethods::RADAU_DG5:
        return 6;
    case PreprocessingMethods::RADAU_DG6:
        return 7;
    case PreprocessingMethods::RADAU_DG7:
        return 8;
    case PreprocessingMethods::RADAU_DG8:
        return 9;
    case PreprocessingMethods::RADAU_DG9:
        return 10;
    default:
        return 0;
    }
}

double *add_velocities(const int nside, const double *x, const double *y, const ptrdiff_t Nx, const ptrdiff_t node, const std::vector<std::pair<int, double>> &diffusion);

bool run_local_ode_pulse(func_t func_ode, func_t fjac_ode, const double *p, size_t Nx, size_t node, const RP(double) rest_state, double tf_ode, const std::tuple<double, double, double> &stim, const std::vector<double> &teval, double *y, bool display, bool refine_rest_state, bool stop_at_ode);

bool report_radau_ivp_result(const TWIST::RadauIVPResult &res, double steady_tol, bool quiet);

void generate_initial_guess(func_t func_ode, func_t fjac_ode, const char *name, const char *paramter_set, const double L, const double *p, const size_t Nx, const size_t node, const RP(double) rest_state, const double tf_ode, const double tf_pde, const std::tuple<double, double, double> stim, const std::vector<std::pair<int, double>> &diffusion, PreprocessingMethods method, const bool display, const bool refine_rest_state, const bool stop_at_ode);

void generate_initial_guess_radau(func_t func_ode, func_t fjac_ode, func_t func, func_t fjac, pjac_t pjac, const char *name, const char *parameter_set, const double L, double *p, const size_t np, const size_t Nx_ode, const size_t node_ode, const RP(double) rest_state, const double tf_ode, const std::tuple<double, double, double> stim, const std::vector<std::pair<int, double>> &diffusion, const size_t st, const size_t ncol, const size_t min_nodes, const size_t max_nodes, const double geps, const double steady_tol, const double rtol, const double atol, const double max_time, const int max_steps, const double init_speed, const bool allow_adapt, const bool center_wave, const bool display, const bool refine_rest_state, const bool stop_at_ode, const bool verbose, const bool quiet);
