#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "collocator.h"
#include "pulse/projection_bc.h"

namespace TWIST
{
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
        const T *equilibrium() const;
        fpjac_t fpjac() const;
        fhess_vec_t fhessVec() const;
        void setContinuationParameter(int parnum);
        bool prepareFreeLengthTarget(T eps0_target, T eps1_target, T tol = 1e-12, T min_damp = 3.0517578125e-05, int max_iter = 50, bool verbose = false);

        // Expose protected helpers for verification and diagnostics
        void evaluatePulseResidual(RP(T) residual, RP(T) yp) const;
        void updatePulseJacobianColmat(RP(T) v = nullptr);
        void pulseJacobianGemv(T beta, RP(T) y, T alpha, const RP(T) x) const;
        void pulseJacobianSolve(const RP(T) b, RP(T) x);

        void serializePulse(
            const std::string &name,
            const std::string &parameter_set,
            const std::string &parameter,
            const std::string &tag,
            const std::string &prefix = "",
            const SolutionTypes solution_type = SolutionTypes::regular);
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
