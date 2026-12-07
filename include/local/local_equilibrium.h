#pragma once

#include "local/local_hdf5.h"
#include "local/local_system.h"
#include <cstddef>

namespace TWIST::Local
{
    /// @brief Candidate bifurcation point detected along an equilibrium continuation step.
    struct BifCandidate
    {
        double s_dist;
        EquilibriumPoint pt;
    };

    struct EquilibriumContinuer
    {
        const LocalODESystem *m_sys = nullptr;
        ptrdiff_t m_nsys = 0;
        ptrdiff_t m_np = 0;
        int m_pindex = 0;
        int m_pmask[1] = { 0 };

        double *m_curr = nullptr;     // m_nsys + 1: [y, alpha]
        double *m_prev = nullptr;     // m_nsys + 1
        double *m_trial = nullptr;    // m_nsys + 1
        double *m_tangent = nullptr;  // m_nsys + 1
        double *m_tang_old = nullptr; // m_nsys + 1
        double *m_p = nullptr;        // m_np
        double *m_wr = nullptr;       // m_nsys
        double *m_wi = nullptr;       // m_nsys
        double *m_vl = nullptr;       // m_nsys * m_nsys
        double *m_vr = nullptr;       // m_nsys * m_nsys
        double *m_work = nullptr;     // flat workspace for Newton, dgeev, dgesdd, refine, lyap
        ptrdiff_t m_work_size = 0;
        ptrdiff_t m_dgeev_lwork = 0;
        ptrdiff_t m_dgesdd_lwork = 0;
        int *m_ipiv = nullptr; // 8 * (3 * m_nsys + 2)
        int m_det_sign = 1;

        EquilibriumContinuer() = default;
        EquilibriumContinuer(const EquilibriumContinuer &) = delete;
        EquilibriumContinuer &operator=(const EquilibriumContinuer &) = delete;
        ~EquilibriumContinuer();

        void init(const LocalODESystem &sys);
        void freeBuffers();

        void setState(const double *y, const double *p);
        void setTangent(const double *tangent);
        void flipTangent();

        bool refineEquilibrium(const double tol = 0.0, const int max_iter = 50);
        void computeSpectrum(int *out_n_unstable = nullptr, int *out_n_unst_complex = nullptr);
        bool computeTangent(const bool init_from_svd);
        bool step(const double ds, const double tol, const int max_iter, int *out_niters = nullptr);

        // Bifurcation refinement & normal form
        bool refineLimitPoint();
        bool refineBranchPoint();
        bool refineHopfPoint();
        double computeFirstLyapunov(const int ihat_pos);
        bool computeHopfNormalForm(EquilibriumPoint &pt);
        bool computeBPBranchTangent(const EquilibriumPoint &bp_pt, double *out_sec_tangent);

        // Scalar test functions / bisection helpers
        bool stepAtFixedArclength(const EquilibriumPoint &base_pt, const double ds_target, const double tol, const int max_iter);
        bool locateByBrent(const EquilibriumPoint &pt_a, const EquilibriumPoint &pt_b, const double ds_step, const int bif_kind, EquilibriumPoint &out_pt);

        void exportPoint(EquilibriumPoint &out_pt, const LocalBifType stype = LocalBifType::regular) const;

        // High-level branch continuation driver
        void continueDirection(const EquilibriumPoint &start_pt, const double ds_init, const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress = true);

        void run(const EquilibriumPoint &start_pt, const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress = true);

        void runFromStart(const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress = true);
    };
} // namespace TWIST::Local
