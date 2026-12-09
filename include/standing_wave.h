#pragma once

#include "shared.h"
#include <cstddef>
#include <cstdint>

namespace TWIST
{
    /**
     * @brief Index-1 DAE context for standing-wave (c = 0) periodic waves and pulses.
     *
     * Wraps the model's compiled local ODE callbacks (`func_ode`, `fjac_ode`, `pjac_ode`)
     * so that standing waves can be solved without dividing non-diffusive equations by `c`
     * and without recompiling existing model libraries.
     *
     * Extended state layout z in R^node (node = n_ode + ndiff):
     *   - Diffusive variable u_d (diff_loc + d):    u_d' = sps * v_d
     *   - Diffusive velocity v_d (diff_loc + d + 1): v_d' = (sps / D_d) * (gamma * v_d - f_d(u, w; alpha))
     *   - Non-diffusive variable w_a (alg):          0    = g_a(u, w; alpha)
     *
     * Here gamma = p[0] acts as the reversible-system unfolding parameter in the diffusive
     * velocity equations only; by spatial reflection symmetry, gamma -> 0 at every converged
     * standing wave while keeping the bordered Jacobian nonsingular.
     */
    struct StandingWaveContext
    {
        func_t func_ode = nullptr;
        func_t fjac_ode = nullptr;
        pjac_t pjac_ode = nullptr;

        size_t n_ode = 0;
        size_t node = 0;
        size_t ndiff = 0;
        size_t nalg = 0;
        size_t nstages = 0;
        int sps_idx = -1;
        int wn_idx = -1;

        uint8_t *alg_mask = nullptr;    // [node]: 1 if non-diffusive algebraic component, 0 if differential (u or v)
        int *ode_to_twave = nullptr;    // [n_ode]: extended-state index of physical ODE variable i
        int *ode_vel_idx = nullptr;     // [n_ode]: extended-state velocity index of ODE variable i (-1 if non-diffusive)
        double *ode_diff_inv = nullptr; // [n_ode]: 1 / D_i if diffusive, 0.0 otherwise
        int *diff_indices = nullptr;    // [2 * ndiff]: sorted extended-state indices of differential components
        int *alg_indices = nullptr;     // [nalg]: sorted extended-state indices of algebraic components
        int *diff_ode_idx = nullptr;    // [ndiff]: physical ODE indices of diffusive variables
        int *alg_ode_idx = nullptr;     // [nalg]: physical ODE indices of non-diffusive variables
        double *A_gl_inv = nullptr;     // [nstages * nstages]: row-major inverse of GL RK matrix A

        StandingWaveContext() = default;
        StandingWaveContext(const StandingWaveContext &other);
        StandingWaveContext &operator=(const StandingWaveContext &other);
        ~StandingWaveContext();

        /**
         * @brief Free all owned flat arrays and reset metadata to empty state.
         */
        void release();

        /**
         * @brief Initialize index maps, diffusion reciprocals, and A_GL^{-1} for standing-wave mode.
         */
        void init(func_t in_func_ode, func_t in_fjac_ode, pjac_t in_pjac_ode, size_t in_node, size_t in_np, size_t in_nstages, const diffusion_t &diffusion);

        /**
         * @brief Returns true if initialized with valid ODE callbacks.
         */
        bool isValid() const;

        /**
         * @brief Evaluate the standing-wave DAE RHS at extended state z (thread-safe).
         *
         * Differential rows receive the scaled ODE RHS (with unfolding parameter p[0] on v');
         * algebraic rows receive the raw reaction term g_a(u, w; alpha) without 1/c or sps.
         */
        void evalFunc(const double *z, const double *p, double *out) const;

        /**
         * @brief Evaluate the row-major node x node Jacobian dF/dz of evalFunc (thread-safe).
         */
        void evalFjac(const double *z, const double *p, double *J_rowmajor) const;

        /**
         * @brief Evaluate the row-major node x nparam parameter Jacobian dF/dp of evalFunc (thread-safe).
         */
        void evalPjac(const double *z, const double *p, const int *pmask, int nparam, double *P_rowmajor) const;

        /**
         * @brief Recompute full collocation slope vector yp (dy/dtau) from collocation state Y.
         *
         * Differential entries use unscaled_L * evalFunc; algebraic stage entries use the exact
         * GL polynomial derivative S_{k,i} = (1 / h_k) * sum_j (A_GL^{-1})_{ij} (Y_{k,j} - y_k).
         */
        void computeYpFromState(const double *Y, const double *p, const double *h, size_t nnodes, double unscaled_L, double *yp_out) const;

        /**
         * @brief Compute exact algebraic spatial derivatives w' = -g_w^{-1} g_u u' at a single state z.
         *
         * Used for tail metrics and transversality checks in standing pulses.
         */
        bool evalSpatialDerivative(const double *z, const double *p, double *dz_dtau_out) const;

        /**
         * @brief Compute the 2*ndiff x 2*ndiff Schur-reduced spatial Jacobian A_red^T (col-major, unscaled by sps).
         *
         * Eliminates algebraic perturbations via delta_w = -g_w^{-1} g_u delta_u.
         * Returns false if g_w is singular or non-finite.
         */
        bool computeReducedSpatialJacobian(const double *yhat, const double *p, double *A_red_colmajor) const;
    };
} // namespace TWIST
