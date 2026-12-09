#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "shared.h"
#include "standing_wave.h"
#include <cstddef>
#include <string>

namespace TWIST::Pulse
{
    struct ProjectionBCWorkspace
    {
        size_t m_node = 0;
        size_t m_sub_dim = 0;
        size_t m_max_nparam = 0;
        size_t m_ns = 0;
        size_t m_nu = 0;
        bool m_has_ref = false;
        double m_mu_u = 0.0;
        double m_mu_s = 0.0;
        bool m_left_oscillatory = false;
        bool m_right_oscillatory = false;

        // Core Schur and basis buffers (allocated in one flat block or explicit raw arrays)
        double *m_A_col = nullptr;  // m x m col-major B = A^T (unfactored)
        double *m_S = nullptr;      // m x m Schur T (neg first)
        double *m_U = nullptr;      // m x m Schur Q (neg first: [Us | Uu])
        double *m_S_u = nullptr;    // m x m Schur T (pos first)
        double *m_U_u = nullptr;    // m x m Schur Q (pos first: [Uu_tilde | Us_tilde])
        double *m_Qs = nullptr;     // m x ns aligned left stable basis
        double *m_Qu = nullptr;     // m x nu aligned left unstable basis
        double *m_Qs_ref = nullptr; // m x ns reference stable basis
        double *m_Qu_ref = nullptr; // m x nu reference unstable basis

        // Pre-computed Procrustes alignment factors for derivative gauge
        double *m_Rs = nullptr;     // ns x ns
        double *m_Ru = nullptr;     // nu x nu
        double *m_W2Ts = nullptr;   // ns x ns
        double *m_W2Tu = nullptr;   // nu x nu
        double *m_sigmas = nullptr; // ns
        double *m_sigmau = nullptr; // nu

        // Linearization and Newton buffers (zero alloc during Newton)
        double *m_J_lu = nullptr;      // m x m
        double *m_Jp = nullptr;        // m x max_nparam
        double *m_dyhat = nullptr;     // m x max_nparam
        double *m_dJ_all = nullptr;    // max_nparam x m x m
        double *m_dJ_hess = nullptr;   // m x m
        double *m_dB = nullptr;        // m x m
        double *m_wr = nullptr;        // m
        double *m_wi = nullptr;        // m
        double *m_wr_u = nullptr;      // m
        double *m_wi_u = nullptr;      // m
        double *m_diff = nullptr;      // m
        double *m_M_svd = nullptr;     // m x m
        double *m_W1_svd = nullptr;    // m x m
        double *m_C_syl = nullptr;     // m x m
        double *m_Y_tilde = nullptr;   // m x m
        double *m_K_gauge = nullptr;   // m x m
        double *m_Omega_hat = nullptr; // m x m
        double *m_Omega = nullptr;     // m x m
        double *m_UtQref = nullptr;    // m x m
        double *m_dQ = nullptr;        // m x m
        double *m_lapack_work = nullptr;

        int *m_ipiv = nullptr;   // m
        int *m_bwork = nullptr;  // m
        int *m_select = nullptr; // m
        int *m_iwork = nullptr;  // liwork
        int m_lwork = 0;
        int m_liwork = 0;

        ProjectionBCWorkspace() = default;
        ProjectionBCWorkspace(const ProjectionBCWorkspace &other);
        ProjectionBCWorkspace &operator=(const ProjectionBCWorkspace &other);
        ~ProjectionBCWorkspace();

        void release();
        void reserve(size_t node, size_t max_nparam);
        void resetReference();
        void commitReferenceBases();

        bool refineEquilibrium(func_t func, func_t fjac, const double *p, double *yhat, int max_iter = 30, double tol = 1e-14);
        bool tryEvaluateSubspaces(func_t fjac, const double *yhat, const double *p, double sps, std::string *err_msg = nullptr);
        void evaluateSubspaces(func_t fjac, const double *yhat, const double *p, double sps);

        void computeResidualBC(const RP(double) y0, const RP(double) yn, const RP(double) yhat, RP(double) out) const;
        void computeLinearizationBCp(func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const RP(double) y0, const RP(double) yn, const RP(double) yhat, const RP(double) p, const int *pmask, int nparam, int sps_idx, RP(double) BCp_out, RP(double) dyhat_out);

        /**
         * @brief Refine equilibrium yhat for standing-wave pulses using func_ode/fjac_ode (no 1/c).
         */
        bool refineEquilibriumStanding(const StandingWaveContext &sw, const double *p, double *yhat, int max_iter = 30, double tol = 1e-14);

        /**
         * @brief Evaluate stable/unstable left bases (Qs, Qu) of the 2*ndiff Schur-reduced standing-wave Jacobian.
         */
        bool tryEvaluateSubspacesStanding(const StandingWaveContext &sw, const double *yhat, const double *p, std::string *err_msg = nullptr);
        void evaluateSubspacesStanding(const StandingWaveContext &sw, const double *yhat, const double *p);

        /**
         * @brief Evaluate standing-pulse boundary residual: [Qs^T(y0_d - yhat_d); Qu^T(yn_d - yhat_d); g(yn, p)].
         */
        void computeResidualBCStanding(const StandingWaveContext &sw, const RP(double) y0, const RP(double) yn, const RP(double) yhat, const RP(double) p, RP(double) out) const;

        /**
         * @brief Compute standing-pulse BC parameter derivatives (BCp_proj), dyhat/dp, and right-endpoint algebraic Jacobians.
         */
        void computeLinearizationBCpStanding(const StandingWaveContext &sw, const RP(double) y0, const RP(double) yn, const RP(double) yhat, const RP(double) p, size_t np, const int *pmask, int nparam, RP(double) BCp_proj_out, RP(double) dyhat_out, RP(double) J_yn_out, RP(double) P_yn_out);

        double slowestUnstableRate() const
        {
            return m_mu_u;
        }
        double slowestStableRate() const
        {
            return m_mu_s;
        }
        bool leftTailOscillatory() const
        {
            return m_left_oscillatory;
        }
        bool rightTailOscillatory() const
        {
            return m_right_oscillatory;
        }
    };
} // namespace TWIST::Pulse

#endif
