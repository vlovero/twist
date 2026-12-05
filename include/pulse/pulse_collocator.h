#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "collocator.h"
#include "pulse/projection_bc.h"

namespace TWIST
{
    struct RadauIVPConfig;
    struct RadauIVPResult;
    class RadauIVPInitializer;

    struct PulseTailMetrics
    {
        double amplitude = 0.0;
        double d0 = 0.0;
        double d1 = 0.0;
        double rel_d0 = 0.0;
        double rel_d1 = 0.0;
        double lin_defect0 = 0.0;
        double lin_defect1 = 0.0;
        double transversality0 = 0.0;
        double transversality1 = 0.0;
    };

    struct PulseAutoInitConfig
    {
        double eps_rel = 1e-4;
        double lin_tol = 1e-3;
        double speed_tol = 1e-9;
        double min_transversality = 0.2;
        double solve_tol = 0.0;
        double solve_geps = 1e-12;
        int solve_min_nodes = 2;
        int solve_max_nodes = -1;
        double min_damp = 3.0517578125e-05;
        int max_iter = 100;
        int max_sps_steps = 500;
        bool verbose = false;
    };

    class PulseCollocator : public Collocator
    {
    protected:
        fpjac_t m_fpjac = nullptr;
        fhess_vec_t m_fhess_vec = nullptr;
        bool m_free_length = true;
        int m_sps_idx = -1;
        T m_eps0 = 0.0;
        T m_eps1 = 0.0;
        mutable T *m_yhat = nullptr;
        T *m_V_pulse = nullptr;
        size_t m_V_pulse_cap = 0;
        mutable T *m_bc_buf = nullptr;
        mutable Pulse::ProjectionBCWorkspace m_proj_ws;

        void initWorkspaceAndBuffers();
        void ensureStateCapacity(size_t nparam_cap);
        void centerPeriodicTail();
        int resolveSpsIndex() const;
        void loadPulseFile(const H5::H5File &file, int solution_index);

        size_t maxNParam() const override;
        int solveNParam() const override;
        int contNParam() const override;
        bool hasIntegralPhaseCondition() const override;
        bool isPeriodicDomain() const override;
        bool useTreeMat() const override;
        bool onParametersUpdated(const RP(T) p) override;
        void onStepAccepted() override;
        void onGridAdapted(size_t nnodes_new) override;
        void evaluateBoundaryAndConstraints(const RP(T) Y, const RP(T) Yold, const RP(T) Ypold, const RP(T) p, RP(T) out) const override;
        void generateJacobianColmat(const RP(T) Y, const RP(T) Yold, const RP(T) Ypold, const RP(T) p, RP(T) work, RP(T) v = nullptr) override;
        void writePulseHeader(H5::H5File &file, const std::string &name) const;
        void writePulseSolutionGroup(H5::H5File &file, int index, SolutionTypes solution_type) const;
        bool continueSpsToCriteria(
            T &eps0_target,
            T &eps1_target,
            T eps_floor,
            T lin_tol,
            T speed_tol,
            bool allow_lin_tighten,
            T tol,
            T solve_geps,
            int solve_min_nodes,
            int solve_max_nodes,
            T min_damp,
            int max_iter,
            bool verbose,
            int max_sps_steps);

    public:
        PulseCollocator() = default;
        PulseCollocator(const PulseCollocator &other);
        PulseCollocator &operator=(const PulseCollocator &other);
        PulseCollocator(
            const size_t ncol,
            func_t func,
            func_t fjac,
            pjac_t pjac,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            size_t node,
            size_t nnodes,
            const T *t,
            const T *y0,
            size_t np,
            const T *p,
            const std::vector<std::pair<int, T>> &diffusion,
            const T spatial_period,
            const T *yhat_init,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0);
        PulseCollocator(
            const Collocator &periodic,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            const T *yhat_init = nullptr,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0,
            bool center_tail = true);
        PulseCollocator(const std::string &h5data_path, int solution_index);
        PulseCollocator(const H5::H5File &file, int solution_index);
        ~PulseCollocator() override;

        void copyPulseDataIntoSelf(const PulseCollocator &other);
        void setFreeLength(bool free_length);
        bool freeLength() const;
        void setEndpointDistances(T eps0, T eps1);
        void endpointDistances(T &eps0_out, T &eps1_out) const;
        T targetEps0() const;
        T targetEps1() const;
        size_t stableDim() const;
        size_t unstableDim() const;
        T slowestUnstableRate() const;
        T slowestStableRate() const;
        bool leftTailOscillatory() const;
        bool rightTailOscillatory() const;
        PulseTailMetrics computeTailMetrics() const;
        const T *equilibrium() const;
        fpjac_t fpjac() const;
        fhess_vec_t fhessVec() const;
        void setContinuationParameter(int parnum);
        bool continueSpsUntilEndpoints(
            T eps0_target,
            T eps1_target,
            T tol = 0.0,
            T solve_geps = 1e-12,
            int solve_min_nodes = 2,
            int solve_max_nodes = -1,
            T min_damp = 3.0517578125e-05,
            int max_iter = 100,
            bool verbose = false,
            int max_sps_steps = 500);
        bool prepareFreeLengthTarget(
            T eps0_target,
            T eps1_target,
            T tol = 1e-12,
            T min_damp = 3.0517578125e-05,
            int max_iter = 50,
            bool verbose = false,
            bool allow_target_adjust = false,
            T min_transversality = 0.2);

        bool autoInitializePulse(const PulseAutoInitConfig &cfg, bool use_free_length = true, int parnum = -1);

        /// Refine a periodic-derived guess in Fixed-L mode before switching to Free-L mode with a safe endpoint floor.
        bool warmupFreeLengthFromPeriodic(T solve_tol = 0.0, T min_damp = 3.0517578125e-05, int max_iter = 100, int parnum = -1, bool verbose = false);

        // Expose protected helpers for verification and diagnostics
        void evaluatePulseResidual(RP(T) residual, RP(T) yp) const;
        void updatePulseJacobianColmat(RP(T) v = nullptr);
        void pulseJacobianGemv(T beta, RP(T) y, T alpha, const RP(T) x) const;
        void pulseJacobianSolve(const RP(T) b, RP(T) x);
        int setupABPencilForSpectrum(T **A, T **B, const bool include_c = false) override;
        void essentialSpectrumCurve(std::vector<T> &ess_real, std::vector<T> &ess_imag, size_t nk = 400, T k_max = 0.0) const;

        void serializePulse(
            const std::string &name,
            const std::string &parameter_set,
            const std::string &parameter,
            const std::string &tag,
            const std::string &prefix = "",
            const SolutionTypes solution_type = SolutionTypes::regular);

        /// Serialize a single converged PulseCollocator snapshot to an explicit HDF5 file path.
        void serializePulseToFile(
            const std::string &file_path,
            const std::string &name,
            const SolutionTypes solution_type = SolutionTypes::regular) const;

        /// Build a PulseCollocator from a completed RadauIVPInitializer run.
        static PulseCollocator initFromRadauResult(
            const RadauIVPInitializer &init,
            const RadauIVPResult &res,
            size_t ncol,
            func_t func,
            func_t fjac,
            pjac_t pjac,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            size_t node_twave,
            size_t np,
            const T *p_in,
            const std::vector<std::pair<int, T>> &diffusion,
            T spatial_period_unscaled,
            T steady_tol,
            bool quiet,
            const T *yhat_init = nullptr,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0,
            bool center_tail = true);

        /// Initialize a PulseCollocator via local ODE stimulation and co-moving Radau DG IVP integration.
        static PulseCollocator initFromODEWithRadau(
            size_t ncol,
            func_t func_ode,
            func_t fjac_ode,
            func_t func,
            func_t fjac,
            pjac_t pjac,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            size_t node_ode,
            size_t Nx_ode,
            const RP(T) rest_state_ode,
            T tf_ode,
            const std::tuple<double, double, double> &stim,
            const std::vector<std::pair<int, T>> &diffusion,
            T L,
            size_t np,
            const T *p_in,
            const RadauIVPConfig &radau_cfg,
            const T *yhat_init = nullptr,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0,
            bool center_tail = true,
            bool refine_rest_state = false);

        /// Initialize a PulseCollocator by relaxing a nodal DAE profile with co-moving Radau DG IVP integration.
        static PulseCollocator initFromNodalDAEWithRadau(
            size_t ncol,
            func_t func,
            func_t fjac,
            pjac_t pjac,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            size_t node_twave,
            size_t nn_init,
            const T *t_init,
            const T *y_nodal,
            T c_init,
            const std::vector<std::pair<int, T>> &diffusion,
            T L,
            size_t np,
            const T *p_in,
            const RadauIVPConfig &radau_cfg,
            const T *yhat_init = nullptr,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0,
            bool center_tail = true);

        /// Initialize a PulseCollocator by relaxing an existing Collocator profile with co-moving Radau DG IVP integration.
        static PulseCollocator initFromCollocatorWithRadau(
            size_t ncol,
            const Collocator &src_col,
            fpjac_t fpjac,
            fhess_vec_t fhess_vec,
            T L_override,
            const RadauIVPConfig &radau_cfg,
            const T *yhat_init = nullptr,
            bool free_length = true,
            T eps0 = 0.0,
            T eps1 = 0.0,
            bool center_tail = true);
    };

    void pulse_continuation_work_loop(
        PulseCollocator &collocator,
        int parnum,
        ContinuationBounds &bounds,
        int max_steps,
        const std::string &name,
        const std::string &parameter_set,
        const std::string &parameter,
        const std::string &tag,
        const std::string &prefix,
        bool get_nullspace = true,
        bool verbose = false);
} // namespace TWIST

#endif
