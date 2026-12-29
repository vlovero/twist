#pragma once

#include "bif_points/bif_curve_types.h"
#include "bif_points/ma_test_functions.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "h5_archive.h"
#include "observer.h"
#include "shared.h"
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace TWIST::Bifurcation
{
    /// @brief Two-parameter continuation solver for codimension-1 bifurcations
    ///        (Fold/LP, Hopf/Torus, Spatial Period-Doubling, and Symmetry-Breaking BP)
    ///        of periodic traveling waves using Minimally Augmented systems.
    class TwoParamBifSolver
    {
    public:
        TwoParamBifSolver() = default;
        ~TwoParamBifSolver();

        TwoParamBifSolver(const TwoParamBifSolver &) = delete;
        TwoParamBifSolver &operator=(const TwoParamBifSolver &) = delete;

        /// @brief Initialize directly from an in-memory Collocator and symbolic second derivatives.
        /// @param omega_init Optional initial Hopf frequency (> 0 for Hopf curves; auto-detected via spectrum if <= 0).
        /// @param psi_init   Optional initial complex Hopf right eigenvector (length col.NUnknowns()).
        void initFromCollocator(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const TwoParamConfig &cfg, double omega_init = 0.0, const std::complex<double> *psi_init = nullptr);

        /// @brief Initialize from a detected bifurcation point in an existing 1-parameter HDF5 archive.
        void initFromSteadyArchive(const std::string &h5_path, const std::string &branch_path, int sol_index, const TwoParamConfig &cfg, const std::string &model_name = "");

        /// @brief Resume from an existing 2-parameter bifurcation branch in a v2 HDF5 archive.
        ///        Restores saved state, nullvectors, omega, and continuation tangent to preserve direction.
        void resumeFromH5(const std::string &h5_path, const std::string &branch_path, int sol_index, const TwoParamConfig &cfg, const std::string &model_name = "");

        /// @brief Polish the current point at fixed parameter 2 (1-parameter MA Newton pinpointing).
        /// @return true if Newton converged to cfg.solve_tol.
        bool polishAtFixedParam2(double tol = 1e-10, int max_iter = 30);

        /// @brief Compute the exact unit tangent vector to the 2-parameter curve at the current point.
        /// @param align_with_prev If true, enforce dot(t_new, t_prev) >= 0.
        bool computeTangent(bool align_with_prev = true);

        /// @brief Negate the current continuation tangent direction (for backward continuation).
        void flipTangentDirection();

        /// @brief Take one pseudo-arclength Newton corrector step of size @p ds.
        /// @return true if Newton converged.
        bool solveNewtonStep(double ds, int *out_iters = nullptr, double *out_damp_avg = nullptr);

        /// @brief Adapt spatial mesh to cfg.solve_geps, interpolating Y, bordering vectors, and tangent,
        ///        followed by a ds=0 Newton polish (rolling back cleanly on polish failure).
        bool adaptMesh();

        /// @brief Run the pseudo-arclength continuation loop, writing accepted points to a v2 HDF5 archive.
        /// @return Number of accepted points written.
        int runContinuation(const std::string &out_filepath, const std::string &branch_name, const std::string &parent_branch = "", int parent_index = -1, const std::string &source_file = "", TWIST::RunObserver *observer = nullptr, bool append_to_existing = false);

        /// @brief Accessors for diagnostics and automated testing.
        const TWIST::Collocator &collocator() const
        {
            return m_col;
        }
        const TwoParamConfig &config() const
        {
            return m_cfg;
        }
        const TwoParamStepMetrics &lastMetrics() const
        {
            return m_metrics;
        }
        size_t stateDim() const
        {
            return m_col.NUnknowns();
        }
        int newtonNParam() const
        {
            return (m_cfg.type == BifCurveType::hopf) ? 4 : 3;
        }
        size_t totalUnknowns() const
        {
            return m_col.NUnknowns() + (size_t)newtonNParam();
        }
        const double *currentX() const
        {
            return m_X;
        }
        const double *currentTangent() const
        {
            return m_tangent;
        }
        double currentOmega() const
        {
            return m_omega;
        }
        double currentParam1() const;
        double currentParam2() const;
        double currentWaveSpeed() const;

    private:
        TWIST::Collocator m_col;
        SymbolicSecondDerivs m_derivs;
        TwoParamConfig m_cfg;
        TwoParamStepMetrics m_metrics;

        FoldMATest m_fold_test;
        PeriodDoublingMATest m_pd_test;
        HopfMATest m_hopf_test;

        TWIST::ColMat::Matrix m_newton_mat;
        TWIST::ColMat::BoundaryConditions m_newton_bc;

        // Flat working arrays (sized to N_X = N_sys + nparam_newton)
        size_t m_cap_NX = 0;
        size_t m_cap_Nsys = 0;
        double *m_X = nullptr;
        double *m_X_prev = nullptr;
        double *m_X_trial = nullptr;
        double *m_tangent = nullptr;
        double *m_tangent_prev = nullptr;
        double *m_Y_ref = nullptr;
        double *m_Yp_ref = nullptr;
        double *m_phase_row = nullptr;
        double *m_res = nullptr;
        double *m_res_trial = nullptr;
        double *m_dx = nullptr;
        double *m_yp_tmp = nullptr;
        double *m_V_newton = nullptr; // nparam_newton x N_X

        // Gradient buffers
        double *m_gY_re = nullptr;
        double *m_gY_im = nullptr;

        // Real bordering & nullvectors (Fold/BP: N_sys + 1; PD: N_sys)
        double *m_pb = nullptr;
        double *m_qb = nullptr;
        double *m_v = nullptr;
        double *m_w = nullptr;

        // Complex bordering & eigenvectors (Hopf: N_sys)
        std::complex<double> *m_pb_c = nullptr;
        std::complex<double> *m_qb_c = nullptr;
        std::complex<double> *m_psi = nullptr;
        std::complex<double> *m_phi = nullptr;

        // Parameter scratch
        std::vector<double> m_p_work;
        double m_omega = 0.0;
        bool m_has_prev_tangent = false;
        bool m_has_prev_codim2 = false;
        double m_prev_cusp = 0.0;
        double m_prev_bt = 0.0;
        double m_prev_c = 0.0;

        void ensureWorkspace(size_t N_sys);
        void syncParamsFromX(const double *X, double *p_out) const;
        void packCurrentStateIntoX();
        void unpackXIntoCollocator(const double *X);
        void initializeBorderingVectors(double omega_init, const std::complex<double> *psi_init);
        void refreshBorderingVectors();
        void refreshPhaseReference();

        /// @brief Evaluate full augmented residual (steady BVP + phase + MA test g + last_row_res).
        ///        Optionally also fills MA gradients and scalar metrics.
        void evaluateResidualAndMA(const double *X, double *res_out, bool compute_grad, double &g_c_re, double &g_c_im, double &g_w_re, double &g_w_im, double &g_p1_re, double &g_p1_im, double &g_p2_re, double &g_p2_im, double *cusp_out = nullptr, double *bt_out = nullptr);

        /// @brief Assemble the Newton ColMat::Matrix at state X with the specified last border row.
        void assembleNewtonMatrix(const double *X, const double *last_row, double g_c_re, double g_c_im, double g_w_re, double g_w_im, double g_p1_re, double g_p1_im, double g_p2_re, double g_p2_im);

        void writeSolutionToH5(H5::H5File &file, H5::Group &branch_grp, int sol_idx, bool append_summary) const;
        bool isInsideBox(const double *X) const;
        void updateCodim2Flags(double cusp_val, double bt_val);
    };
} // namespace TWIST::Bifurcation
