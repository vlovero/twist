#pragma once

#include "colmat/tcolmat.h"
#include "local/local_hdf5.h"
#include "local/local_system.h"
#include <cstddef>

namespace TWIST::Local
{
    struct LimitCycleContinuer;

    /// @brief RAII scope guard binding the active LimitCycleContinuer for C-style ODE trampolines.
    struct ScopedActiveLC
    {
        const LimitCycleContinuer *m_prev = nullptr;
        explicit ScopedActiveLC(const LimitCycleContinuer *cur);
        ~ScopedActiveLC();
    };

    struct LimitCycleContinuer
    {
        const LocalODESystem *m_sys = nullptr;
        ptrdiff_t m_nsys = 0;
        ptrdiff_t m_np = 0;
        int m_pindex = 0;
        ptrdiff_t m_nstages = 4;
        ptrdiff_t m_nnodes = 25;
        ptrdiff_t m_nblocks = 24;
        ptrdiff_t m_npts_y = 0; // (m_nblocks * (m_nstages + 1) + 1) * m_nsys

        int m_pmask1[1] = { 0 };
        int m_pmask2[2] = { 0, 0 };
        double *m_p_ext = nullptr; // m_np + 1 (last slot is period T)

        double *m_t = nullptr;         // m_nnodes
        double *m_h = nullptr;         // m_nblocks
        double *m_curr = nullptr;      // m_npts_y + 2: [Y, T, alpha]
        double *m_prev = nullptr;      // m_npts_y + 2
        double *m_trial = nullptr;     // m_npts_y + 2
        double *m_tangent = nullptr;   // m_npts_y + 2
        double *m_tang_old = nullptr;  // m_npts_y + 2
        double *m_ypold = nullptr;     // m_npts_y (T_prev * f(Y_prev))
        double *m_yp_work = nullptr;   // m_npts_y
        double *m_V = nullptr;         // (m_npts_y + 2) * 2
        double *m_rhs = nullptr;       // m_npts_y + 2
        double *m_dx = nullptr;        // m_npts_y + 2
        double *m_phase_dir = nullptr; // m_npts_y (unit L2 phase direction)

        // Floquet & periodic Schur buffers
        double *m_mu_real = nullptr;      // m_nsys
        double *m_mu_imag = nullptr;      // m_nsys
        double *m_floq_AR = nullptr;      // m_nsys * m_nsys
        double *m_floq_M = nullptr;       // m_nblocks * m_nsys * m_nsys
        double *m_floq_Z = nullptr;       // m_nblocks * m_nsys * m_nsys
        double **m_floq_M_ptrs = nullptr; // m_nblocks
        double **m_floq_Z_ptrs = nullptr; // m_nblocks
        double *m_floq_schur_work = nullptr;
        ptrdiff_t m_floq_schur_cap = 0;
        int *m_floq_ipiv = nullptr;   // m_nsys
        int *m_floq_select = nullptr; // m_nsys

        // Mesh adaptation scratch
        double *m_adapt_F = nullptr; // m_nnodes + 2
        double *m_adapt_v = nullptr; // m_nnodes + 2

        // Collocation linear solvers
        TWIST::ColMat::BoundaryConditionsBlocks<double> m_bc2;
        TWIST::ColMat::BoundaryConditionsBlocks<double> m_bc1;
        TWIST::ColMat::BoundaryConditionsBlocks<double> m_bc0;
        TWIST::ColMat::Matrix m_mat2;
        TWIST::ColMat::Matrix m_mat1;
        TWIST::ColMat::Matrix m_mat0;

        // Cached state metrics on current converged solution
        double m_trivial_err = 0.0;
        int m_n_unstable = 0;
        int m_n_unstable_complex = 0;
        bool m_has_floquet = false;
        double m_psi_pd = 1.0;
        double m_psi_ns = 1.0;
        double m_prev_psi_pd = 1.0;
        double m_prev_psi_ns = 1.0;

        LimitCycleContinuer() = default;
        LimitCycleContinuer(const LimitCycleContinuer &) = delete;
        LimitCycleContinuer &operator=(const LimitCycleContinuer &) = delete;
        ~LimitCycleContinuer();

        void init(const LocalODESystem &sys, const int ncol = 4);
        void allocateGrid(const ptrdiff_t nnodes);
        void freeGridBuffers();
        void freeAll();

        // Inner products & GL quadrature
        double l2DotY(const double *u, const double *v) const;
        double l2NormY(const double *u) const;
        double fullDot(const double *u, const double *v) const;
        double fullNorm(const double *u) const;
        void normalizeFull(double *v) const;
        void buildPhaseDir(const double *yp_ref);
        void buildConstraintRow2(const double *row0_dir, const double *row1_y, const double row1_T, const double row1_alpha);
        void buildConstraintRow1(const double *row0_dir);
        void evalYPAll(const double *X, double *yp_out) const;
        void evalCollocationResidual(const double *X, double *res_out, double *yp_out) const;
        void denseOutputAt(const double *tau, const ptrdiff_t ntau, const double *Y, const double *yp, const double *t_grid, const double *h_grid, const ptrdiff_t nnodes, const ptrdiff_t nstages, double *out) const;

        // Linear solves & Newton solvers
        bool computeTangent(const bool init_guess = false, const double *pref_dir = nullptr);
        bool newtonSolveFixedAlpha(const double *Y_ref, const double *yp_ref, const double tol, const int max_iter);
        bool newtonSolveAmpLock(const double *Y_center, const double *amp_dir, const double amp_target, const double *yp_ref, const double tol, const int max_iter);
        bool newtonStepArclength(const double *base_X, const double *tang_dir, const double ds, const double tol, const int max_iter, int *out_niters = nullptr);
        bool adaptMesh(const LocalContinuationConfig &cfg, const bool force = false, const bool small_change = true);

        // Floquet & bifurcations
        bool computeFloquet(double *out_trivial_err = nullptr, int *out_n_unstable = nullptr, int *out_n_unstable_complex = nullptr);
        void evaluateTestFunctions();
        bool extractPDEigenfunction(double *out_phi_pd);
        bool stepAtFixedArclength(const LimitCyclePoint &base_pt, const double ds_target, const double tol, const int max_iter);
        bool locateBifurcationByBrent(const LimitCyclePoint &pt_a, const LimitCyclePoint &pt_b, const double ds_step, const int bif_kind, const LocalContinuationConfig &cfg, LimitCyclePoint &out_pt);

        // Initialization modes
        bool initFromHopf(const EquilibriumPoint &hb_pt, const LocalContinuationConfig &cfg);
        bool initFromPD(const LimitCyclePoint &pd_pt, const LocalContinuationConfig &cfg);
        bool initFromLimitCyclePoint(const LimitCyclePoint &pt, const LocalContinuationConfig &cfg);
        bool initFromSimulation(const LocalContinuationConfig &cfg, const double sim_time = 100.0, const double transient_time = 200.0, const double *y0_override = nullptr);

        // Export & branch continuation driver
        void exportPoint(LimitCyclePoint &out_pt, const LocalBifType stype = LocalBifType::regular, const bool with_pd_mode = false);
        void continueBranch(const LocalContinuationConfig &cfg, LimitCycleBranch &out_branch, const bool allow_reverse = false, const bool show_progress = true);
    };
} // namespace TWIST::Local
