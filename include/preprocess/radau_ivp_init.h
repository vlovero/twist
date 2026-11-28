#pragma once

#include "modulating/radau_dg.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "shared.h"
#include <cstddef>

namespace TWIST
{
    struct RadauIVPConfig
    {
        size_t st = 3;                 // Radau IIA stages: 2 (dG1), 3 (dG2), 4 (dG3)
        size_t ncol = 8;               // Spatial GL collocation stages (1..16)
        size_t min_nodes = 20;         // Minimum spatial mesh nodes during AMR
        size_t max_nodes = 150;        // Maximum spatial mesh nodes during AMR
        double geps = 1e-7;            // Spatial AMR global error tolerance
        double rtol = 1e-3;            // Temporal relative tolerance
        double atol = 1e-6;            // Temporal absolute tolerance
        double steady_tol = 1e-6;      // Steady-state convergence tolerance
        double max_time = 0.0;         // <= 0 selects automatic cap max(200 * tf_ode, 1e5)
        int max_steps = 2000;          // Maximum accepted Radau steps
        double init_speed = 0.0;       // <= 0 selects L / tf_ode
        bool allow_adapt = true;       // Enable spatial AMR with upwind DG flux
        bool center_wave = false;      // Translate wave so first- and second-half spatial averages match
        bool verbose = false;
        bool quiet = false;
    };

    struct RadauIVPResult
    {
        bool converged_steady = false; // Reached steady traveling wave within steady_tol
        bool wave_collapsed = false;   // Wave decayed to spatially uniform state
        bool interrupted = false;      // Stopped early via SIGINT
        int steps_accepted = 0;
        int steps_rejected = 0;
        int total_newton_iters = 0;
        int total_factorizations = 0;
        int num_remeshes = 0;
        double final_time = 0.0;
        double wave_speed = 0.0;
        double final_res_space = 0.0;
        double final_res_time = 0.0;
        double wall_seconds = 0.0;
        size_t nnodes_final = 0;
        size_t min_nnodes_used = 0;
        size_t max_nnodes_used = 0;
    };

    class RadauIVPInitializer
    {
    public:
        RadauIVPInitializer() = default;
        RadauIVPInitializer(const RadauIVPInitializer &) = delete;
        RadauIVPInitializer &operator=(const RadauIVPInitializer &) = delete;
        ~RadauIVPInitializer();

        void freeBuffers();

        // Initializes spatial GL-RK discretization and pre-adapted mesh M_0 from an ODE pulse (or arbitrary DAE/ODE profile).
        // `y_ode` has shape (Nx_ode x node_ode) on `x_ode` in [0, L].
        void initFromODEProfile(
            func_t func,
            func_t fjac,
            pjac_t pjac,
            size_t node_ode,
            const diffusion_t &diffusion,
            double L,
            const double *p_in,
            size_t np,
            size_t Nx_ode,
            const double *x_ode,
            const double *y_ode,
            double tf_ode,
            const RadauIVPConfig &cfg);

        // Initializes directly on a uniform mesh from a first-order DAE point-evaluator callback (useful for testing).
        void initFromDAEProfile(
            func_t func,
            func_t fjac,
            pjac_t pjac,
            size_t node_dae,
            const diffusion_t &diffusion,
            double L,
            const double *p_in,
            size_t np,
            size_t nnodes_init,
            const double *t_init,
            const double *y_dae_pts,
            double c_init,
            const RadauIVPConfig &cfg);

        // Simulates co-moving IVP until steady traveling wave, collapse, or time/step limit.
        RadauIVPResult run();

        // Circularly translates the periodic wave and AMR mesh so the primary variable's average
        // on the first half of the spatial domain [0, L/2] equals that on the second half [L/2, L].
        void centerWave();

        // Exports converged (or best-residual) solution sampled at high-order GL dense output points
        // into `.cache/models/init_data`-compatible arrays (`nnodes_out` nodes in [0, 1], `y_out` size nnodes_out * node_dae).
        // Caller frees `*t_out` and `*y_out`.
        void exportInitialData(size_t &nnodes_out, double **t_out, double **y_out, double &wave_speed_out) const;

        // Exports physical ODE variables (stripping derivative auxiliary variables in `to_delete`) on x in [0, L]
        // for interactive visualization (`-d`). Caller frees `*x_out` and `*y_phys_out`.
        void exportPhysicalProfile(size_t npts_out, double **x_out, double **y_phys_out) const;

        const SpatialSlice &slice() const { return m_slice; }
        const double *stateEnd() const { return m_y_prev; }
        double waveSpeed() const { return m_c; }

        // Exposed for unit testing of step residual and bordered Newton solve.
        void evalStepResidual(const double *y_stages, double c_val, double dt, bool freeze_c, double *res_stages, double *psi_out) const;
        bool solveStep(double dt, bool freeze_c, int &out_niters, int &out_nfacts);

    private:
        void allocateForSlice(size_t n_space);
        void buildWeightsAndPhaseMask();
        void buildPhaseTemplate();
        void evalSpatialDerivPhys(const double *Y, double *dY_dxi) const;
        double computeWeightedNorm(const double *vec) const;
        double computeStageResidualNorm(const double *res_stages, double psi_val, bool freeze_c) const;
        double computePhysicalL2DiffNorm(const double *a, const double *b) const;
        double computePhysicalAmplitude(const double *Y) const;
        void computeSpatialErrorAndMonitor(const double *y_stages, bool all_stages, double *F_cum, double *v_max, double &theta, double &err_exp, double &err_space) const;
        bool adaptSpatialMesh(double err_space, double *F_cum, double *v_max, double theta, double err_exp, bool force_unconstrained, bool update_y0_only);
        void updateBestSnapshot(double res_space, double res_time);

        RadauIVPConfig m_cfg;
        size_t m_st = 3;
        size_t m_node = 0;
        size_t m_node_ode = 0;
        size_t m_np = 0;
        double m_L = 0.0;
        double m_tf_ode = 1.0;
        double m_c = 0.0;
        double m_c_sign = 1.0;
        double m_c_floor = 1e-6;
        double *m_p = nullptr;

        SpatialSlice m_slice;
        SpatialSlice m_slice_next;
        SparseDenseOutputOp m_transfer;
        SubintervalCondenser m_condenser;

        size_t m_n_space = 0;
        size_t m_space_cap = 0;
        size_t m_mon_cap = 0;

        // State buffers (all sized to m_space_cap or m_st * m_space_cap)
        double *m_y_prev = nullptr;      // Accepted solution at t_n on m_slice (length n_space)
        double *m_y0 = nullptr;          // Upwind DG input Y_{n,0} on current mesh (length n_space)
        double *m_y_stages = nullptr;    // Radau stages (length st * n_space)
        double *m_y_trial = nullptr;     // Trial stages for line search (length st * n_space)
        double *m_res_stages = nullptr;  // Step residual (length st * n_space)
        double *m_res_trial = nullptr;   // Trial residual (length st * n_space)
        double *m_rhs_batch = nullptr;   // Batched RHS [rhs, J_c] (length 2 * st * n_space)
        double *m_dk_batch = nullptr;    // Batched solves [k_rhs, k_c] (length 2 * st * n_space)
        double *m_kc_cached = nullptr;   // Cached k_c for Chord-Newton (length st * n_space)
        double *m_yp_scratch = nullptr;  // Spatial evalResidual scratch (length n_space)
        double *m_mass_tmp = nullptr;    // Scratch for mass diff (length n_space)
        double *m_err_buf = nullptr;     // Temporal error scratch (length 2 * n_space)
        double *m_v_phase = nullptr;     // Orthogonal freezing template (length n_space)
        double *m_quad_weights = nullptr;// Positive quadrature weights (length n_space)
        double *m_phys_weights = nullptr;// Physical-only quadrature weights (length n_space)
        double *m_phys_mask = nullptr;   // 1 for physical vars, 0 for derivative vars (length node)
        double *m_mon_F = nullptr;       // Cumulative monitor (length >= max_nodes + 1)
        double *m_mon_v = nullptr;       // Element monitor (length >= max_nodes)
        double *m_mon_vmax = nullptr;    // Max over stages monitor (length >= max_nodes)
        double *m_mon_work = nullptr;    // Monitor scratch (length >= 2*node*ncol + ncol*ncol)

        // Best-residual snapshot (for modulating / non-convergent fallback)
        bool m_converged_steady = false;
        bool m_has_best = false;
        bool m_has_v_rest = false;
        double m_v_rest = 0.0;
        double m_best_res_space = 0.0;
        double m_best_res_time = 0.0;
        double m_best_c = 0.0;
        size_t m_best_nnodes = 0;
        size_t m_best_n_space = 0;
        double *m_best_t = nullptr;
        double *m_best_y = nullptr;
        size_t m_best_t_cap = 0;
        size_t m_best_y_cap = 0;
    };
} // namespace TWIST
