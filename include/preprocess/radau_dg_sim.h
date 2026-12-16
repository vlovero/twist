#pragma once

#include "collocator.h"
#include "modulating/radau_dg.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "observer.h"
#include "preprocess/preprocess.h"
#include "shared.h"
#include <cstddef>

namespace TWIST
{
    /**
     * @brief Returns true if the given SimulationMethods enum value selects a Radau IIA dG integrator.
     */
    inline bool is_radau_dg_simulation_method(const SimulationMethods method)
    {
        return (method >= SimulationMethods::RADAU_DG1) && (method <= SimulationMethods::RADAU_DG9);
    }

    /**
     * @brief Maps a Radau IIA dG SimulationMethods enum value to its number of temporal stages s_t.
     *
     * Mapping: RADAU_DG1 -> 2, ..., RADAU_DG9 -> 10.
     */
    inline size_t radau_dg_stages_for_simulation_method(const SimulationMethods method)
    {
        switch (method) {
        case SimulationMethods::RADAU_DG1:
            return 2;
        case SimulationMethods::RADAU_DG2:
            return 3;
        case SimulationMethods::RADAU_DG3:
            return 4;
        case SimulationMethods::RADAU_DG4:
            return 5;
        case SimulationMethods::RADAU_DG5:
            return 6;
        case SimulationMethods::RADAU_DG6:
            return 7;
        case SimulationMethods::RADAU_DG7:
            return 8;
        case SimulationMethods::RADAU_DG8:
            return 9;
        case SimulationMethods::RADAU_DG9:
            return 10;
        default:
            return 0;
        }
    }

    /**
     * @brief Configuration parameters for forward PDE simulation using Radau IIA dG in time
     *        and Gauss-Legendre orthogonal collocation in space.
     */
    struct RadauDGSimConfig
    {
        size_t st = 3;            // Radau IIA temporal stages: 2 (dG1) .. 10 (dG9)
        double rtol = 2e-3;       // Temporal relative error tolerance
        double atol = 1e-6;       // Temporal absolute error tolerance
        double geps = 1e-6;       // Spatial adaptive mesh error tolerance (used when allow_adapt is true)
        size_t min_nodes = 20;    // Minimum spatial mesh nodes during AMR
        size_t max_nodes = 150;   // Maximum spatial mesh nodes during AMR
        double max_dt = 0.0;      // Maximum time step size (<= 0 selects automatic cap)
        bool allow_adapt = false; // Enable spatial AMR with upwind DG transfer
        bool animate = false;     // Stream live lab-frame frames to animation script
        bool quiet = false;       // Suppress progress output
        bool verbose = false;     // Print per-step diagnostics instead of progress bar
    };

    /**
     * @brief Diagnostics returned after a RadauDGSimulator run.
     */
    struct RadauDGSimResult
    {
        bool interrupted = false; // Stopped early via SIGINT
        int steps_accepted = 0;
        int steps_rejected = 0;
        int total_newton_iters = 0;
        int total_factorizations = 0;
        int num_remeshes = 0;
        double final_time = 0.0;
        double wall_seconds = 0.0;
        size_t nnodes_final = 0;
        size_t min_nnodes_used = 0;
        size_t max_nnodes_used = 0;
    };

    /**
     * @brief Forward time integrator for 1D periodic reaction-diffusion PDEs using Radau IIA dG
     *        temporal integration and Gauss-Legendre spatial collocation.
     *
     * Integrates the co-moving semi-discrete index-1 DAE at fixed reference frame speed c:
     *
     *     B_M(c, L) * dY/dt = R_space(Y; p),   xi_hat = (x + c * t) / L in [0, 1]
     *
     * At each accepted Radau step [t_n, t_{n+1}], dense temporal output is evaluated via the
     * degree-s_t Radau IIA Lagrange interpolant on {0, c_1, ..., c_{s_t}} and sampled in the
     * co-moving frame xi_hat = x / L in [0, 1] using the spatial GL dense output to populate
     * the physical (non-derivative) solution array yeval[nteval, nxeval, node_ode].
     */
    class RadauDGSimulator
    {
    public:
        RadauDGSimulator() = default;
        RadauDGSimulator(const RadauDGSimulator &) = delete;
        RadauDGSimulator &operator=(const RadauDGSimulator &) = delete;
        ~RadauDGSimulator();

        /**
         * @brief Releases all internal heap buffers.
         */
        void freeBuffers();

        /**
         * @brief Initializes the simulator directly from a converged periodic Collocator solution.
         *
         * Preserves the exact spatial GL collocation mesh and stage order of `col`, ensuring zero
         * discretization mismatch at t = 0. If `vscale != 0.0`, variable 0 (and its spatial
         * derivative component, if diffusive) is scaled by (1 + vscale).
         *
         * @param col     Source periodic traveling wave collocator.
         * @param vscale  Optional initial perturbation scale applied to variable 0.
         * @param cfg     Simulator configuration.
         */
        void initFromCollocator(const Collocator &col, double vscale, const RadauDGSimConfig &cfg);

        /**
         * @brief Initializes the simulator from an explicit SpatialSlice, initial state, and parameter vector.
         *
         * @param slice   Pre-initialized SpatialSlice (mass matrices will be updated using p_in[0] and p_in[np - 1]).
         * @param y_init  Initial spatial collocation state vector of length slice.n_space.
         * @param p_in    Full model parameter vector [c, ..., sps] of length np.
         * @param np      Number of entries in p_in.
         * @param cfg     Simulator configuration.
         */
        void initFromSlice(const Modulating::SpatialSlice &slice, const double *y_init, const double *p_in, size_t np, const RadauDGSimConfig &cfg);

        /**
         * @brief Runs the forward PDE simulation from t = 0 to t = tf.
         *
         * @param tf      Final simulation time (>= 0).
         * @param nteval  Number of temporal sample points (0 disables checkpoint storage).
         * @param teval   Monotonically non-decreasing array of sample times in [0, tf], length nteval.
         * @param nxeval  Number of lab-frame spatial sample points in [0, L].
         * @param xeval   Lab-frame spatial coordinates in [0, L], length nxeval.
         * @param yeval   Output buffer of shape (nteval, nxeval, node_ode), row-major. May be null if nteval == 0.
         * @return        Simulation diagnostics.
         */
        RadauDGSimResult run(double tf, size_t nteval, const double *teval, size_t nxeval, const double *xeval, double *yeval, RunObserver *observer = nullptr);

        /**
         * @brief Evaluates the physical (non-derivative) state variables in the co-moving frame.
         *
         * Maps each spatial coordinate x in xeval[0..nxeval-1] to xi_hat = x / L in [0, 1]
         * and evaluates the GL dense output of Y_comoving on the current SpatialSlice.
         *
         * @param Y_comoving  Co-moving spatial collocation state vector of length m_n_space.
         * @param nxeval      Number of spatial points.
         * @param xeval       Spatial coordinates in [0, L], length nxeval.
         * @param y_phys_out  Output array of length nxeval * m_node_ode.
         */
        void evalPhysical(const double *Y_comoving, size_t nxeval, const double *xeval, double *y_phys_out) const;

        const Modulating::SpatialSlice &slice() const
        {
            return m_slice;
        }
        const double *stateEnd() const
        {
            return m_y_prev;
        }
        size_t nodeODE() const
        {
            return m_node_ode;
        }

    private:
        void allocateForSlice(size_t n_space);
        void buildPhysicalMetadata();
        void buildWeights();
        double computeWeightedNorm(const double *vec) const;
        double computeStageResidualNorm(const double *res_stages) const;
        void evalStepResidual(const double *y_stages, double dt, double *res_stages) const;
        bool solveStep(double dt, int &out_niters, int &out_nfacts);
        void computeSpatialErrorAndMonitor(const double *y_stages, double *F_cum, double *v_max, double &theta, double &err_exp, double &err_space) const;
        bool adaptSpatialMesh(double err_space, double *F_cum, double *v_max, double theta, double err_exp, bool force_unconstrained, bool update_y0_only);

        RadauDGSimConfig m_cfg;
        size_t m_st = 3;
        size_t m_node = 0;
        size_t m_node_ode = 0;
        size_t m_np = 0;
        size_t m_min_nodes = 20;
        size_t m_max_nodes = 150;
        double m_L = 0.0;
        double m_c = 0.0;
        double *m_p = nullptr;

        Modulating::SpatialSlice m_slice;
        Modulating::SpatialSlice m_slice_next;
        Modulating::SparseDenseOutputOp m_transfer;
        Modulating::SubintervalCondenser m_condenser;

        size_t m_n_space = 0;
        size_t m_space_cap = 0;
        size_t m_mon_cap = 0;

        // State and Newton buffers (sized to m_space_cap or m_st * m_space_cap)
        double *m_y_prev = nullptr;       // Accepted solution at t_n (length n_space)
        double *m_y0 = nullptr;           // Upwind DG input Y_{n,0} on current mesh (length n_space)
        double *m_y_stages = nullptr;     // Radau stages Y_{n,1..st} (length st * n_space)
        double *m_y_trial = nullptr;      // Trial stages for line search (length st * n_space)
        double *m_res_stages = nullptr;   // Step residual (length st * n_space)
        double *m_res_trial = nullptr;    // Trial residual (length st * n_space)
        double *m_rhs_buf = nullptr;      // Negative residual RHS (length st * n_space)
        double *m_dk_buf = nullptr;       // Newton update (length st * n_space)
        double *m_yp_scratch = nullptr;   // Spatial evalResidual scratch (length n_space)
        double *m_mass_tmp = nullptr;     // Scratch for mass diff / dense output (length n_space)
        double *m_err_buf = nullptr;      // Temporal error / transfer scratch (length 2 * n_space)
        double *m_quad_weights = nullptr; // Positive quadrature weights (length n_space)
        double *m_phys_weights = nullptr; // Physical-only quadrature weights (length n_space)
        double *m_phys_mask = nullptr;    // 1 for physical vars, 0 for derivative vars (length node)
        int *m_phys_indices = nullptr;    // Indices of physical vars in 0..node-1 (length node_ode)
        double *m_mon_F = nullptr;        // Cumulative monitor (length >= max_nodes + 1)
        double *m_mon_v = nullptr;        // Element monitor (length >= max_nodes)
        double *m_mon_vmax = nullptr;     // Max-over-stages monitor (length >= max_nodes)
        double *m_mon_work = nullptr;     // Monitor scratch
    };
} // namespace TWIST
