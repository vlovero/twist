#pragma once

#include "H5Cpp.h"
#include "collocator.h"
#include "krylov/gmres.h"
#include "libloader.h"
#include "modulating/coarse_tree_precond.h"
#include "modulating/floquet.h"
#include "modulating/radau_dg.h"
#include "modulating/spacetime_precond.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "shared.h"
#include <complex>
#include <cstddef>
#include <string>

namespace TWIST::Modulating
{
    /// @brief Solver and preconditioner configuration for HopfBranchSolver.
    struct HopfSolverConfig
    {
        PrecondMode precond_mode = PrecondMode::DirectLagged;
        TWIST::Krylov::KrylovMethod outer_solver = TWIST::Krylov::KrylovMethod::GMRES;
        LocalStageSolverMode local_solver = LocalStageSolverMode::HybridUmfpack;
        int outer_gmres_dim = 100;
        int direct_lag_max = 16;
        int outer_recycle_k = 6;
        size_t user_win_M = 0; // 0 = auto-select window count
    };

    struct HopfTimingStats
    {
        double t_residual = 0.0;
        double t_condense_factor = 0.0;
        double t_condense_rhs_p = 0.0;
        double t_precond_update = 0.0;
        double t_gmres_total = 0.0;
        double t_gmres_preelim = 0.0;
        double t_gmres_A_op = 0.0;
        double t_gmres_M_op = 0.0;
        double t_gmres_direct_lu = 0.0;
        double t_gmres_reconstruct = 0.0;
        double t_stage_recover = 0.0;
        double t_adapt = 0.0;
        double t_phase = 0.0;
        double t_tangent = 0.0;
        double t_amp = 0.0;
        double t_serialize = 0.0;

        size_t n_newton_iters = 0;
        size_t n_gmres_iters = 0;
        size_t n_local_gmres_fallbacks = 0;
        size_t n_richardson_sweeps = 0;
        size_t n_failed_steps = 0;

        void reset();
        void printSummary(double wall_total) const;
    };

    struct HopfContinuationBounds
    {
        double ds = 1e-2;
        double dsmin = 1e-6;
        double dsmax = 1e-1;
        double parmin = 0.0;
        double parmax = 1.0;
        double geps = 1e-10;
        size_t min_nodes_adapt = 16;
        size_t max_nodes_adapt = 200;
        size_t min_nt_adapt = 16;
        size_t max_nt_adapt = 30;
        bool allow_mesh_adaptation = true;
    };

    class HopfBranchSolver
    {
    public:
        using complex_t = std::complex<double>;

        HopfBranchSolver() = default;
        HopfBranchSolver(const HopfBranchSolver &other);
        HopfBranchSolver &operator=(const HopfBranchSolver &other);
        ~HopfBranchSolver();

        void freeBuffers();

        // Initializes at the Hopf bifurcation point (A = 0) from a converged steady Collocator,
        // Hopf frequency `omega`, and complex eigenfunction `psi` (length col.NUnknowns()).
        void initFromHopfPoint(const Collocator &hopf_col, double omega, const complex_t *psi, size_t nt = 20, size_t ncol_time = 3, int parnum = -1);

        // Loads step `solution_index` from an existing hopf_continuation HDF5 file or branch group (for --resume or postprocessing).
        void loadFromH5(const std::string &h5_path, int solution_index);
        void loadFromH5(const H5::H5File &file, int solution_index);
        void loadFromH5(const H5::H5File &file, const std::string &branch_group_path, int solution_index);
        void loadFromH5(const H5::Group &root, int solution_index);

        // Sets up continuation predictor step: z_curr = z_prev + ds * tangent, updates m_y_stages accordingly.
        void predict(double ds);

        // Globalized damped Inexact Newton-GMRES solve for the space-time dG(q) + phase + pseudo-arclength system.
        // Returns true if Newton converged, false on failure.
        bool solveNewton(double ds, double tol = 1e-10, double min_damp = 1e-4, int max_iter = 25, bool verbose = false);

        // Adapts temporal grid {tau_n} and per-element spatial meshes {M_n} to maintain `geps`,
        // then polishes with 1-2 Newton steps.
        void adaptSpaceTimeMesh(const HopfContinuationBounds &bounds, double ds, bool small_change = true, bool verbose = false);

        // Computes unit continuation tangent `m_tangent` via one bordered GMRES solve at converged state.
        void computeTangent();

        // Updates reference state & orthogonalized (g_space, g_time) phase templates from current solution.
        void updatePhaseConditions();

        // Commits current solution as `m_z_prev` (after convergence + adaptation).
        void acceptStep();

        // Restores state from `m_z_prev` (e.g. on step failure / ds reduction).
        void restoreAcceptedStep();

        // Computes Floquet spectrum at current converged state using FloquetAnalyzer.
        FloquetSpectrum computeFloquet(size_t neig = 12, size_t nsub = 24, double tol = 1e-10, bool verbose = false);

        // Serializes current solution step to HDF5 (creates standalone file or unified /hopf_branches/<branch_name> group on first call).
        void serialize(const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix = ".cache/continuation_data", SolutionTypes stype = SolutionTypes::regular, const std::string &target_h5_path = "", const std::string &branch_name = "", int source_index = -1, double precomputed_amp = -1.0);

        void setSerializationFileAndIndex(H5::H5File &file, int index);
        void setSerializationTarget(H5::H5File &file, const std::string &branch_group_path, int index);
        void setModelMetadata(const ModelMetadata &meta);
        void setParentBranch(const std::string &parent_branch);

        /**
         * @brief Apply linear solver and preconditioner configuration to this solver instance.
         */
        void setSolverConfig(const HopfSolverConfig &cfg);

        // Accessors
        size_t nt() const
        {
            return m_nt;
        }
        size_t st() const
        {
            return m_st;
        }
        size_t node() const
        {
            return m_node;
        }
        size_t spatialNStages() const
        {
            return m_spatial_nstages;
        }
        size_t maxSpatialNodes() const;
        size_t totalEndSize() const
        {
            return m_total_end;
        }
        size_t totalStageSize() const
        {
            return m_total_stages;
        }

        double waveSpeed() const
        {
            return m_p ? m_p[0] : 0.0;
        }
        double period() const
        {
            return m_T;
        }
        double spatialPeriod() const
        {
            return (m_np > 0 && m_p != nullptr) ? (m_unscaled_spatial_period * m_p[m_np - 1]) : m_unscaled_spatial_period;
        }
        double continuationParam() const
        {
            return m_p ? m_p[m_pmask[1]] : 0.0;
        }
        int continuationParamIndex() const
        {
            return m_pmask[1];
        }
        double oscillationAmplitude() const;
        double solutionNormL2() const;
        double tangentAlpha() const
        {
            return m_tangent ? m_tangent[m_total_end + 2] : 0.0;
        }
        int lastNewtonIters() const
        {
            return m_last_newton_iters;
        }

        const SpatialSlice *slices() const
        {
            return m_slices;
        }
        const SparseDenseOutputOp *transfers() const
        {
            return m_transfers;
        }
        const SubintervalCondenser *condensers() const
        {
            return m_condensers;
        }
        const double *yStages() const
        {
            return m_y_stages;
        }
        const double *dtau() const
        {
            return m_dtau;
        }
        const double *p() const
        {
            return m_p;
        }
        const LibHandle &libHandle() const
        {
            return m_handle;
        }
        void setLibHandle(LibHandle h)
        {
            m_handle = std::move(h);
        }

        HopfTimingStats &timingStats()
        {
            return m_timing;
        }
        const HopfTimingStats &timingStats() const
        {
            return m_timing;
        }
        void resetTimingStats();
        void collectCondenserStats();
        const std::string &serializationFilePath() const;
        void closeSerializationFile();

    private:
        void allocateForGrid(size_t nt, size_t st, const size_t *slice_nnodes, bool preserve_direct_precond = false);
        void rebuildOffsetsAndWeights();
        void rebuildTransfers();
        void syncEndpointsFromStages(double *end_out) const;
        void updateMassMatricesAll();

        // Evaluates uncondensed stage residual G (size m_total_stages) and 3 scalar constraints R_p[3].
        // Also computes spatial residual R_space(Y_{n,l}) into `m_r_space` (for dG/dT) if `store_r_space` is true.
        void evaluateFullResidual(const double *y_stages, double c, double T, double alpha, double ds, double *G_out, double *Rp_out, bool store_r_space);

        // Evaluates full residual norm (Euclidean/weighted)
        double computeResidualNorm(const double *G, const double *Rp) const;

        // Factors condensers, computes condensed RHS `b_Y`, scalar param columns `J_Yp`, and updates preconditioner.
        void assembleCondensedSystem(const double *G, bool update_precond);
        // Updates only condensed RHS `m_b_Y` and `m_dk_rhs_stages` reusing current factored condensers & `J_Yp`.
        void updateCondensedRHSOnly(const double *G);

        // Solves the (m_total_end + 3) bordered system via right-preconditioned weighted GMRES
        // with adaptive M-window exact block condensation.
        size_t defaultWindowCount() const;
        int ensureGmresWorkspace(size_t sys_dim, int requested_subspace_dim);
        int solveBorderedGMRES(const double *rhs_Y, const double *rhs_p, const double *row3_Y, const double *row3_p, double *sol_Y, double *sol_p, double rtol, int maxiter, bool verbose, double local_rtol = 1e-12, double *out_prop_stages = nullptr, bool *out_prop_filled = nullptr);

        // Weighted L2 inner product on endpoint space (length m_total_end)
        double endpointDot(const double *a, const double *b) const;
        double endpointNorm(const double *a) const;

        // Weighted L2 inner product of bordered vector (m_total_end + 3)
        double borderedDot(const double *a, const double *b) const;
        double borderedNorm(const double *a) const;

        // Model metadata & function pointers
        LibHandle m_handle;
        func_t m_func = nullptr;
        func_t m_fjac = nullptr;
        pjac_t m_pjac = nullptr;
        size_t m_node = 0;
        size_t m_spatial_nstages = 0;
        size_t m_np = 0;
        int m_pmask[2] = { 0, 1 };
        double m_unscaled_spatial_period = 0.0;
        diffusion_t m_diffusion;
        std::string m_model_name;

        // Time-space grid
        size_t m_nt = 0;
        size_t m_st = 3;
        double *m_tau = nullptr;  // length m_nt + 1
        double *m_dtau = nullptr; // length m_nt
        SpatialSlice *m_slices = nullptr;
        SparseDenseOutputOp *m_transfers = nullptr;
        SubintervalCondenser *m_condensers = nullptr;
        RealSchurSpaceTimePrecond m_precond;
        TwoLevelTreePrecond m_two_level_precond;
        DirectTreePrecond m_direct_precond;
        PrecondMode m_precond_mode = PrecondMode::DirectLagged;
        LocalStageSolverMode m_local_solver_mode = LocalStageSolverMode::HybridUmfpack;
        int m_direct_lag_max = 16;
        mutable int m_direct_lag_count = 0;
        mutable double m_last_pc_build_time = 0.0;
        mutable double m_gmres_time_since_pc = 0.0;
        mutable int m_last_gmres_iters = 0;

        size_t *m_end_offsets = nullptr;   // length m_nt + 1
        size_t *m_stage_offsets = nullptr; // length m_nt + 1
        size_t m_total_end = 0;
        size_t m_total_stages = 0;

        // Primary state & continuation vectors
        double *m_y_stages = nullptr;      // m_total_stages
        double *m_y_prev_stages = nullptr; // m_total_stages (accepted backup)
        double *m_p = nullptr;             // m_np
        double m_c_prev = 0.0;
        double m_T = 0.0;
        double m_T_prev = 0.0;
        double m_T_scale = 1.0;
        double m_alpha_prev = 0.0;

        double *m_y_ref_end = nullptr;      // m_total_end (reference for phase conditions)
        double *m_y_prev_end = nullptr;     // m_total_end (for pseudo-arclength)
        double *m_g_space = nullptr;        // m_total_end (normalized spatial phase template)
        double *m_g_time = nullptr;         // m_total_end (normalized orthogonalized temporal phase template)
        double *m_tangent = nullptr;        // m_total_end + 3
        double *m_tangent_stages = nullptr; // m_total_stages (full-stage tangent for exact predictor)
        bool m_tangent_stages_valid = false;
        int m_stage_pred_enabled = (getenv("TWIST_HOPF_STAGE_PRED") == nullptr || atoi(getenv("TWIST_HOPF_STAGE_PRED")) != 0) ? 1 : 0;
        double *m_weights_end = nullptr;  // m_total_end (temporal * spatial quadrature weights)
        double *m_weights_bord = nullptr; // m_total_end + 3

        // Pre-allocated workspace for Newton + GMRES (zero alloc inside inner loops)
        double *m_r_space = nullptr;       // m_total_stages (stores R_space(Y_{n,l}))
        double *m_G = nullptr;             // m_total_stages
        double *m_G_trial = nullptr;       // m_total_stages
        double *m_y_trial = nullptr;       // m_total_stages
        double *m_delta_stages = nullptr;  // m_total_stages
        double *m_dk_rhs_stages = nullptr; // m_total_stages (cached A_n^(-1)(-G_n))
        double *m_dk_p_stages = nullptr;   // 3 * m_total_stages (cached A_n^(-1)(dG/dp))
        double *m_prop_stages = nullptr;   // m_total_stages (cached propagator stages)
        double *m_b_Y = nullptr;           // m_total_end
        double *m_J_Yp = nullptr;          // 3 * m_total_end (columns for c, T, alpha)
        double *m_J_win_swept = nullptr;   // 3 * m_total_end (cached window-swept J_Yp columns)
        double *m_Minv_U = nullptr;        // 3 * m_total_end (P_ST^(-1) * J_Yp)
        double *m_bord_rhs = nullptr;      // m_total_end + 3
        double *m_bord_sol = nullptr;      // m_total_end + 3
        double *m_gmres_work = nullptr;    // gmres_lwork(m_total_end + 3, m_outer_gmres_dim)
        size_t m_gmres_work_cap = 0;
        int m_outer_gmres_dim = 100;

        double *m_stage_scratch = nullptr; // per-thread/general scratch
        size_t m_stage_scratch_cap = 0;
        size_t m_stage_scratch_stride = 0;
        size_t *m_win_idx = nullptr;
        size_t m_win_idx_cap = 0;
        const SpatialSlice **m_win_slice_ptrs = nullptr;
        double *m_win_buf = nullptr;
        size_t m_win_buf_cap = 0;
        double *m_direct_work = nullptr;
        size_t m_direct_work_cap = 0;
        int *m_direct_ipiv = nullptr;
        size_t m_direct_ipiv_cap = 0;
        size_t m_user_win_M = 0;
        mutable size_t m_win_M = 0;
        mutable size_t m_gmres_calls = 0;
        mutable size_t m_win_J_cached_M = 0;
        mutable bool m_win_J_cache_valid = false;
        TWIST::Krylov::KrylovMethod m_outer_krylov_method = TWIST::Krylov::KrylovMethod::GMRES;
        int m_outer_recycle_k = 6;
        mutable TWIST::Krylov::GmresRecycleState m_krylov_rec;
        mutable bool m_rec_c_stale = true;
        mutable const double *m_last_rec_row3 = nullptr;
        int m_last_newton_iters = 0;
        bool m_condensed_fresh = false;
        double m_last_delta_norm = 1.0;

        // HDF5 serialization state
        int m_serialization_index = -1;
        H5::H5File m_serialization_file;
        H5::Group m_serialization_root;
        std::string m_serialization_branch;
        std::string m_serialization_filepath;
        bool m_serialization_v2 = true;
        ModelMetadata m_model_meta;
        std::string m_parent_branch;

        mutable HopfTimingStats m_timing;
    };
} // namespace TWIST::Modulating
