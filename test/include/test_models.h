#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace TWIST::Tests::Models
{
    /// @brief Diffusion coefficient for the standard synthetic FitzHugh-Nagumo test model.
    constexpr double FHN_D = 1.0;

    /// @brief Diffusion coefficient for the manufactured cubic-saturated oscillatory RD test model.
    constexpr double MFG_RD_D = 0.05;

    /// @brief Inline FitzHugh-Nagumo JSON model specification used by CLI end-to-end tests.
    constexpr std::string_view FHN_CLI_JSON = "{\"name\": \"__twist_test_model_fhn\", \"system\": {\"v\": \"f(v) - w\", \"w\": \"eps * (v - gamma * w)\"}, \"params\": [\"alpha\", \"gamma\", \"eps\"], \"aux\": {\"f(v)\": \"v * (v - alpha) * (1 - v)\"}, \"diffusion\": {\"v\": 1.0}, \"spatial_period\": 200.0, \"rest_state\": [0, 0], \"parameter_sets\": {\"default\": {\"alpha\": 0.25, \"gamma\": 5.0, \"eps\": 0.003}}}";

    /**
     * @brief FitzHugh-Nagumo local ODE right-hand side: v' = v(v-alpha)(1-v) - w, w' = eps(v - gamma*w).
     * @param z State vector [v, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param out Output derivative [dv, dw].
     */
    void fhn_func_ode(const double *z, const double *p, double *out);

    /**
     * @brief FitzHugh-Nagumo local ODE 2x2 row-major state Jacobian.
     * @param z State vector [v, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param out Row-major 2x2 Jacobian output.
     */
    void fhn_fjac_ode(const double *z, const double *p, double *out);

    /**
     * @brief FitzHugh-Nagumo first-order traveling-wave DAE right-hand side.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param out Output derivative vector of length 3.
     */
    void fhn_func(const double *z, const double *p, double *out);

    /**
     * @brief FitzHugh-Nagumo traveling-wave 3x3 row-major state Jacobian.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param out Row-major 3x3 Jacobian output.
     */
    void fhn_fjac(const double *z, const double *p, double *out);

    /**
     * @brief FitzHugh-Nagumo traveling-wave parameter Jacobian for selected parameters.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param pmask Parameter index mask of length nparam.
     * @param nparam Number of active parameters.
     * @param out Row-major 3 x nparam Jacobian output.
     */
    void fhn_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out);

    /**
     * @brief FitzHugh-Nagumo traveling-wave mixed state-parameter Jacobian d(fjac)/dp.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param pmask Parameter index mask of length nparam.
     * @param nparam Number of active parameters.
     * @param out Output buffer of nparam contiguous 3x3 row-major blocks.
     */
    void fhn_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out);

    /**
     * @brief FitzHugh-Nagumo traveling-wave directional state Hessian sum_l (d(fjac)/dz_l) * vec[l].
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param vec Direction vector of length 3.
     * @param out Row-major 3x3 output matrix.
     */
    void fhn_fhess_vec(const double *z, const double *p, const double *vec, double *out);

    /**
     * @brief Generate a stimulated local ODE pulse profile for FitzHugh-Nagumo using LSODA.
     * @param Nx Number of spatial/time evaluation points.
     * @param tf_ode Total ODE integration time.
     * @param p Parameter vector [c, alpha, gamma, eps, sps].
     * @param x_out Output spatial grid on [0, 200].
     * @param y_out Output flattened [Nx, 2] ODE state trajectory.
     */
    void generate_fhn_ode_pulse(const size_t Nx, const double tf_ode, const double *p, std::vector<double> &x_out, std::vector<double> &y_out);

    /**
     * @brief Manufactured 3-variable cubic-saturated oscillatory RD traveling-wave RHS (D = MFG_RD_D).
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, growth, omega, sps].
     * @param out Output derivative vector of length 3.
     */
    void mfg_rd_func(const double *z, const double *p, double *out);

    /**
     * @brief Manufactured 3-variable oscillatory RD 3x3 row-major state Jacobian.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, growth, omega, sps].
     * @param out Row-major 3x3 Jacobian output.
     */
    void mfg_rd_fjac(const double *z, const double *p, double *out);

    /**
     * @brief Manufactured 3-variable oscillatory RD parameter Jacobian.
     * @param z State vector [v, r, w].
     * @param p Parameter vector [c, growth, omega, sps].
     * @param pmask Parameter index mask of length nparam.
     * @param nparam Number of active parameters.
     * @param out Row-major 3 x nparam Jacobian output.
     */
    void mfg_rd_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out);
} // namespace TWIST::Tests::Models
