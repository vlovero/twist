#pragma once

#include "local/local_system.h"
#include <cstddef>
#include <string>
#include <vector>

namespace TWIST::Local
{
    struct EquilibriumPoint
    {
        ptrdiff_t nsys = 0;
        ptrdiff_t np = 0;
        double *y = nullptr;       // nsys
        double *p = nullptr;       // np
        double *tangent = nullptr; // nsys + 1
        double *wr = nullptr;      // nsys
        double *wi = nullptr;      // nsys
        int n_unstable = 0;
        LocalBifType stype = LocalBifType::regular;

        bool has_hopf_info = false;
        double omega = 0.0;
        double l1 = 0.0;
        double *q_real = nullptr; // nsys
        double *q_imag = nullptr; // nsys
        double *p_real = nullptr; // nsys
        double *p_imag = nullptr; // nsys

        EquilibriumPoint() = default;
        EquilibriumPoint(const EquilibriumPoint &other);
        EquilibriumPoint &operator=(const EquilibriumPoint &other);
        EquilibriumPoint(EquilibriumPoint &&other) noexcept;
        EquilibriumPoint &operator=(EquilibriumPoint &&other) noexcept;
        ~EquilibriumPoint();

        void allocate(const ptrdiff_t in_nsys, const ptrdiff_t in_np, const bool alloc_hopf = false);
        void allocateHopf();
        void freeBuffers();
    };

    struct LimitCyclePoint
    {
        ptrdiff_t nsys = 0;
        ptrdiff_t np = 0;
        ptrdiff_t nstages = 0;
        ptrdiff_t nnodes = 0;
        ptrdiff_t npts_y = 0; // ((nnodes - 1) * (nstages + 1) + 1) * nsys
        ptrdiff_t nfloq = 0;  // 0 or nsys

        double *t = nullptr;          // nnodes
        double *h = nullptr;          // nnodes - 1
        double *state_curr = nullptr; // npts_y
        double *ypold = nullptr;      // npts_y (df/dtau = T * f(y))
        double *tangent = nullptr;    // npts_y + 2: [dY, dT, dalpha]
        double *p = nullptr;          // np
        double *y_min = nullptr;      // nsys
        double *y_max = nullptr;      // nsys
        double *mu_real = nullptr;    // nfloq
        double *mu_imag = nullptr;    // nfloq

        double T = 0.0;
        double norm_l2 = 0.0;
        double trivial_err = 0.0;
        int n_unstable = 0;
        LocalBifType stype = LocalBifType::regular;

        bool has_pd_info = false;
        double *phi_pd = nullptr; // npts_y (floquet eigenfunction at PD)

        LimitCyclePoint() = default;
        LimitCyclePoint(const LimitCyclePoint &other);
        LimitCyclePoint &operator=(const LimitCyclePoint &other);
        LimitCyclePoint(LimitCyclePoint &&other) noexcept;
        LimitCyclePoint &operator=(LimitCyclePoint &&other) noexcept;
        ~LimitCyclePoint();

        void allocate(const ptrdiff_t in_nsys, const ptrdiff_t in_np, const ptrdiff_t in_nstages, const ptrdiff_t in_nnodes, const ptrdiff_t in_nfloq = 0, const bool alloc_pd = false);
        void allocateFloquet(const ptrdiff_t in_nfloq);
        void allocatePD();
        void freeBuffers();
    };

    struct EquilibriumBranch
    {
        std::string name;
        std::string parent_branch;
        int parent_index = -1;
        EquilibriumPoint *pts = nullptr;
        ptrdiff_t count = 0;
        ptrdiff_t cap = 0;

        EquilibriumBranch() = default;
        EquilibriumBranch(const EquilibriumBranch &) = delete;
        EquilibriumBranch &operator=(const EquilibriumBranch &) = delete;
        EquilibriumBranch(EquilibriumBranch &&other) noexcept;
        EquilibriumBranch &operator=(EquilibriumBranch &&other) noexcept;
        ~EquilibriumBranch();

        void clear();
        void reserve(const ptrdiff_t new_cap);
        void pushBack(const EquilibriumPoint &pt);
        void pushBackMove(EquilibriumPoint &&pt);
        void reverseInPlace();
        void appendBranch(const EquilibriumBranch &other, const bool skip_first);
    };

    struct LimitCycleBranch
    {
        std::string name;
        std::string parent_branch;
        int parent_index = -1;
        ptrdiff_t nstages = 4;
        LimitCyclePoint *pts = nullptr;
        ptrdiff_t count = 0;
        ptrdiff_t cap = 0;

        LimitCycleBranch() = default;
        LimitCycleBranch(const LimitCycleBranch &) = delete;
        LimitCycleBranch &operator=(const LimitCycleBranch &) = delete;
        LimitCycleBranch(LimitCycleBranch &&other) noexcept;
        LimitCycleBranch &operator=(LimitCycleBranch &&other) noexcept;
        ~LimitCycleBranch();

        void clear();
        void reserve(const ptrdiff_t new_cap);
        void pushBack(const LimitCyclePoint &pt);
        void pushBackMove(LimitCyclePoint &&pt);
        void reverseInPlace();
        void appendBranch(const LimitCycleBranch &other, const bool skip_first);
    };

    struct LocalBifEntry
    {
        std::string branch_name;
        bool is_limit_cycle = false;
        int index = 0;
        LocalBifType stype = LocalBifType::regular;
        double param_val = 0.0;
        double period = 0.0;
        double omega = 0.0;
        double l1 = 0.0;
    };

    struct LocalArchiveMetadata
    {
        int format_version = 1;
        std::string name;
        std::string parameter_set;
        std::string parameter_name;
        std::string spec_path;
        LocalMode mode = LocalMode::ode;
        double wave_speed = 0.0;
        int pindex = 1;
        ptrdiff_t np = 0;
        ptrdiff_t nsys = 0;
        std::vector<std::string> state_names;
        std::vector<std::string> param_names;
        std::vector<LocalTransform> transforms;
        std::vector<std::string> eq_branch_names;
        std::vector<std::string> lc_branch_names;
    };

    struct LocalHDF5Archive
    {
        static void write(
            const std::string &filepath,
            const LocalODESystem &sys,
            const EquilibriumBranch *eq_branches,
            const ptrdiff_t n_eq,
            const LimitCycleBranch *lc_branches,
            const ptrdiff_t n_lc
        );

        static LocalArchiveMetadata readMetadata(const std::string &filepath);
        static std::vector<LocalBifEntry> listBifurcations(const std::string &filepath);

        static void loadEquilibriumBranch(
            const std::string &filepath,
            const std::string &branch_name,
            EquilibriumBranch &out_branch
        );

        static void loadLimitCycleBranch(
            const std::string &filepath,
            const std::string &branch_name,
            LimitCycleBranch &out_branch
        );

        static void loadEquilibriumPoint(
            const std::string &filepath,
            const std::string &branch_name,
            const int index,
            EquilibriumPoint &out_pt
        );

        static void loadLimitCyclePoint(
            const std::string &filepath,
            const std::string &branch_name,
            const int index,
            LimitCyclePoint &out_pt
        );

        static void printSummary(const std::string &filepath);
    };
} // namespace TWIST::Local
