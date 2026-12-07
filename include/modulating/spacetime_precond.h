#pragma once

#include "colmat/tcolmat.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "shared.h"
#include <complex>
#include <cstddef>
#include <cstring>

namespace TWIST::Modulating
{
    enum class PrecondMode
    {
        SchurBE = 0,
        SchurBDF2 = 1,
        TwoLevel = 2,
        DirectLagged = 3
    };

    inline PrecondMode parse_precond_mode(const char *name)
    {
        if (!name) {
            return PrecondMode::SchurBE;
        }
        if (strcmp(name, "schur_bdf2") == 0 || strcmp(name, "bdf2") == 0) {
            return PrecondMode::SchurBDF2;
        }
        if (strcmp(name, "two_level") == 0 || strcmp(name, "coarse_tree") == 0) {
            return PrecondMode::TwoLevel;
        }
        if (strcmp(name, "direct_lagged") == 0 || strcmp(name, "direct") == 0) {
            return PrecondMode::DirectLagged;
        }
        return PrecondMode::SchurBE;
    }

    inline const char *precond_mode_name(PrecondMode m)
    {
        switch (m) {
        case PrecondMode::SchurBE:
            return "schur_be";
        case PrecondMode::SchurBDF2:
            return "schur_bdf2";
        case PrecondMode::TwoLevel:
            return "two_level";
        case PrecondMode::DirectLagged:
            return "direct_lagged";
        }
        return "schur_be";
    }

    class RealSchurSpaceTimePrecond
    {
    public:
        using complex_t = std::complex<double>;

        RealSchurSpaceTimePrecond() = default;
        RealSchurSpaceTimePrecond(const RealSchurSpaceTimePrecond &) = delete;
        RealSchurSpaceTimePrecond &operator=(const RealSchurSpaceTimePrecond &) = delete;
        ~RealSchurSpaceTimePrecond();

        void freeBuffers();
        void invalidate()
        {
            m_nt = 0;
        }

        // Updates the preconditioner from the current N_t slices, condensers, temporal step sizes dtau[0..nt-1],
        // scalar period T, parameter vector p, and theta (default 1.0, L-stable for DAE algebraic modes).
        void update(size_t nt, const SpatialSlice *slices, const SubintervalCondenser *condensers, const double *y_end, const double *dtau, double T, const double *p, double theta = 1.0, bool use_bdf2 = false);
        void update(size_t nt, const SpatialSlice *const *slice_ptrs, const SubintervalCondenser *condensers, const double *y_end, const double *dtau, double T, const double *p, double theta = 1.0, bool use_bdf2 = false);

        // Applies z = P_ST^(-1) * r on the condensed endpoint space (sum_n slices[n].n_space).
        // `r` and `z` may NOT alias.
        void apply(const RP(double) r, RP(double) z) const;

        size_t totalEndSize() const
        {
            return m_total_end;
        }
        size_t nt() const
        {
            return m_nt;
        }
        bool isBlockDiag() const
        {
            return m_is_block_diag;
        }
        const SpatialSlice &refSlice() const
        {
            return m_ref_slice;
        }

    private:
        struct SchurBlock
        {
            bool is_complex;
            bool has_upper; // true if S_tau(0..col-1, col[:+1]) has any nonzero entry
            size_t col;     // starting index in 0..nt-1
            double a;
            double beta;
            double kappa; // scale for 2x2 diagonal similarity
            double sgn;   // sign of S(col, col+1)
            size_t mat_idx;
        };

        void ensureBuffers(size_t nt, size_t n_ref, size_t total_end);

        size_t m_nt = 0;
        size_t m_n_ref = 0;
        size_t m_total_end = 0;
        double m_T = 1.0;
        double m_theta = 0.55;
        bool m_use_bdf2 = false;
        bool m_is_block_diag = false;

        SpatialSlice m_ref_slice;
        size_t m_ref_sig_nnodes = 0;
        double *m_ref_sig_t = nullptr;
        size_t m_ref_sig_cap = 0;
        TWIST::ColMat::BoundaryConditions m_real_bc;
        TWIST::ColMat::ComplexBoundaryConditions m_complex_bc;
        TWIST::ColMat::Matrix m_ref_jac;

        // Per-slice offsets & mesh transfers
        size_t *m_offsets = nullptr;
        double *m_dtau = nullptr;
        double *m_bdf_b1 = nullptr;
        double *m_bdf_b2 = nullptr;
        SparseDenseOutputOp *m_to_ref = nullptr;
        SparseDenseOutputOp *m_from_ref = nullptr;
        size_t *m_sig_nnodes = nullptr;
        double **m_sig_t = nullptr;
        size_t *m_sig_cap = nullptr;
        size_t m_slice_cap = 0;

        // Temporal Nt x Nt matrices (column-major)
        double *m_S_tau = nullptr;
        double *m_Q_tau = nullptr;
        double *m_V_out = nullptr; // Q_tau or Q_tau * Y_tau (column-major)
        double *m_W_in = nullptr;  // Q_tau^T * M_tau^(-1) or Y_tau^(-1) * Q_tau^T * M_tau^(-1)
        double *m_lapack_work = nullptr;
        int *m_ipiv = nullptr;
        int *m_bwork = nullptr;
        size_t m_nt_cap = 0;

        // Schur block solvers
        SchurBlock *m_blocks = nullptr;
        size_t m_nblocks = 0;
        mutable TWIST::ColMat::Matrix *m_real_mats = nullptr;
        mutable TWIST::ColMat::ComplexMatrix *m_complex_mats = nullptr;
        size_t m_nreal_mats = 0;
        size_t m_ncomplex_mats = 0;
        size_t m_real_cap = 0;
        size_t m_complex_cap = 0;

        // Pre-allocated scratch buffers
        mutable double *m_work = nullptr;
        size_t m_work_cap = 0;
        mutable complex_t *m_cwork = nullptr;
        size_t m_cwork_cap = 0;
    };
} // namespace TWIST::Modulating
