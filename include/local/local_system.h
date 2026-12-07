#pragma once

#include "libloader.h"
#include "shared.h"
#include <cstddef>
#include <string>
#include <vector>

namespace TWIST::Local
{
    enum class LocalMode : int
    {
        ode = 0,
        twave = 1
    };

    enum class LocalBifType : int
    {
        regular = 0,
        saddleNode = 1,
        branchPoint = 2,
        hopf = 3,
        foldPeriodic = 4,
        periodDoubling = 5,
        neimarkSacker = 6
    };

    inline const char *bif_type_short(const LocalBifType type)
    {
        switch (type) {
        case LocalBifType::regular:
            return "RG";
        case LocalBifType::saddleNode:
            return "LP";
        case LocalBifType::branchPoint:
            return "BP";
        case LocalBifType::hopf:
            return "HB";
        case LocalBifType::foldPeriodic:
            return "LPC";
        case LocalBifType::periodDoubling:
            return "PD";
        case LocalBifType::neimarkSacker:
            return "NS";
        default:
            return "??";
        }
    }

    inline const char *bif_type_name(const LocalBifType type)
    {
        switch (type) {
        case LocalBifType::regular:
            return "Regular";
        case LocalBifType::saddleNode:
            return "Fold (LP)";
        case LocalBifType::branchPoint:
            return "Branch Point (BP)";
        case LocalBifType::hopf:
            return "Hopf (HB)";
        case LocalBifType::foldPeriodic:
            return "Fold of Cycles (LPC)";
        case LocalBifType::periodDoubling:
            return "Period Doubling (PD)";
        case LocalBifType::neimarkSacker:
            return "Neimark-Sacker (NS)";
        default:
            return "Unknown";
        }
    }

    struct LocalTransform
    {
        int index = 0;
        double shift = 0.0;
        double scale = 1.0;
    };

    struct LocalContinuationConfig
    {
        bool forward = false;
        bool backward = false;
        double parmin = 0.0;
        double parmax = 0.0;
        double ds = 0.0;
        double dsmin = 1e-7;
        double dsmax = 0.2;
        int max_steps = 5000;
        double newton_tol = 0.0;
        int max_newton_iter = 25;
        bool refine_init = true;
        bool verbose = false;

        // Limit-cycle GL-RK options
        int ncol = 4;
        int nnodes = 25;
        int min_nodes = 15;
        int max_nodes = 200;
        double geps = 1e-9;
        bool allow_adapt = true;
        double hopf_amp = 1e-2;
        double max_period = 1e4;
        double min_period = 1e-8;
        bool compute_floquet = true;
        bool follow_hopf = false;
        bool follow_pd = false;
        bool follow_bp = false;
        int max_depth = 2;
    };

    struct LocalODESystem
    {
        func_t m_func = nullptr;
        func_t m_fjac = nullptr;
        pjac_t m_pjac = nullptr;
        LibHandle m_lib;

        LocalMode m_mode = LocalMode::ode;
        ptrdiff_t m_nsys = 0;
        ptrdiff_t m_np = 0;
        int m_pindex = 1;
        double m_wave_speed = 0.0;

        double *m_y_init = nullptr;
        double *m_p_init = nullptr;

        std::string m_name;
        std::string m_parameter_set;
        std::string m_parameter_name;
        std::string m_spec_path;
        std::vector<std::string> m_state_names;
        std::vector<std::string> m_param_names;
        std::vector<LocalTransform> m_transforms;

        LocalODESystem() = default;
        LocalODESystem(const LocalODESystem &) = delete;
        LocalODESystem &operator=(const LocalODESystem &) = delete;
        LocalODESystem(LocalODESystem &&other) noexcept;
        LocalODESystem &operator=(LocalODESystem &&other) noexcept;
        ~LocalODESystem();

        void clear();

        void loadFromSpec(const std::string &spec_path, const std::string &parameter_name, const std::string &parameter_set, const LocalMode mode, const double wave_speed = 0.0);

        void initFromFunctions(func_t func, func_t fjac, pjac_t pjac, const ptrdiff_t nsys, const ptrdiff_t np, const int pindex, const double *y_init, const double *p_init, const std::string &name = "model", const std::string &parameter_set = "default", const std::string &parameter_name = "alpha", const LocalMode mode = LocalMode::ode);

        void overrideInitialState(const double *y, const ptrdiff_t len);
        void overrideParameterValue(const int idx, const double val);

        inline void evalFunc(const double *y, const double *p, double *out) const
        {
            m_func(y, p, out);
        }

        inline void evalFjac(const double *y, const double *p, double *J_rowmajor) const
        {
            m_fjac(y, p, J_rowmajor);
        }

        inline void evalPjac(const double *y, const double *p, const int *pmask, const int nparam, double *Jp_rowmajor) const
        {
            m_pjac(y, p, pmask, nparam, Jp_rowmajor);
        }
    };

    /// @brief Queued branch-switching task for automated local continuation traversal.
    struct BranchTask
    {
        int depth = 0;
        bool is_lc = false;
        std::string src_branch_name;
        int src_pt_idx = -1;
        LocalBifType bif_type = LocalBifType::regular;
    };
} // namespace TWIST::Local
