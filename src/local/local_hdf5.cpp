#include "local/local_hdf5.h"
#include "GL/gl.h"
#include "H5Cpp.h"
#include "cli/colors.h"
#include "fmt/core.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace TWIST::Local
{
    // -------------------------------------------------------------------------
    // EquilibriumPoint
    // -------------------------------------------------------------------------

    EquilibriumPoint::EquilibriumPoint(const EquilibriumPoint &other)
    {
        *this = other;
    }

    EquilibriumPoint &EquilibriumPoint::operator=(const EquilibriumPoint &other)
    {
        if (this == &other) {
            return *this;
        }
        allocate(other.nsys, other.np, other.has_hopf_info);
        if (nsys > 0) {
            memcpy(y, other.y, (size_t)nsys * sizeof(double));
            memcpy(tangent, other.tangent, (size_t)(nsys + 1) * sizeof(double));
            memcpy(wr, other.wr, (size_t)nsys * sizeof(double));
            memcpy(wi, other.wi, (size_t)nsys * sizeof(double));
        }
        if (np > 0) {
            memcpy(p, other.p, (size_t)np * sizeof(double));
        }
        n_unstable = other.n_unstable;
        stype = other.stype;
        omega = other.omega;
        l1 = other.l1;
        if (other.has_hopf_info && nsys > 0) {
            memcpy(q_real, other.q_real, (size_t)nsys * sizeof(double));
            memcpy(q_imag, other.q_imag, (size_t)nsys * sizeof(double));
            memcpy(p_real, other.p_real, (size_t)nsys * sizeof(double));
            memcpy(p_imag, other.p_imag, (size_t)nsys * sizeof(double));
        }
        return *this;
    }

    EquilibriumPoint::EquilibriumPoint(EquilibriumPoint &&other) noexcept : nsys(other.nsys), np(other.np), y(other.y), p(other.p), tangent(other.tangent), wr(other.wr), wi(other.wi), n_unstable(other.n_unstable), stype(other.stype), has_hopf_info(other.has_hopf_info), omega(other.omega), l1(other.l1), q_real(other.q_real), q_imag(other.q_imag), p_real(other.p_real), p_imag(other.p_imag)
    {
        other.y = nullptr;
        other.p = nullptr;
        other.tangent = nullptr;
        other.wr = nullptr;
        other.wi = nullptr;
        other.q_real = nullptr;
        other.q_imag = nullptr;
        other.p_real = nullptr;
        other.p_imag = nullptr;
        other.nsys = 0;
        other.np = 0;
        other.has_hopf_info = false;
    }

    EquilibriumPoint &EquilibriumPoint::operator=(EquilibriumPoint &&other) noexcept
    {
        if (this != &other) {
            freeBuffers();
            nsys = other.nsys;
            np = other.np;
            y = other.y;
            p = other.p;
            tangent = other.tangent;
            wr = other.wr;
            wi = other.wi;
            n_unstable = other.n_unstable;
            stype = other.stype;
            has_hopf_info = other.has_hopf_info;
            omega = other.omega;
            l1 = other.l1;
            q_real = other.q_real;
            q_imag = other.q_imag;
            p_real = other.p_real;
            p_imag = other.p_imag;

            other.y = nullptr;
            other.p = nullptr;
            other.tangent = nullptr;
            other.wr = nullptr;
            other.wi = nullptr;
            other.q_real = nullptr;
            other.q_imag = nullptr;
            other.p_real = nullptr;
            other.p_imag = nullptr;
            other.nsys = 0;
            other.np = 0;
            other.has_hopf_info = false;
        }
        return *this;
    }

    EquilibriumPoint::~EquilibriumPoint()
    {
        freeBuffers();
    }

    void EquilibriumPoint::allocate(const ptrdiff_t in_nsys, const ptrdiff_t in_np, const bool alloc_hopf)
    {
        freeBuffers();
        nsys = in_nsys;
        np = in_np;
        if (nsys > 0) {
            y = (double *)calloc((size_t)nsys, sizeof(double));
            tangent = (double *)calloc((size_t)(nsys + 1), sizeof(double));
            wr = (double *)calloc((size_t)nsys, sizeof(double));
            wi = (double *)calloc((size_t)nsys, sizeof(double));
        }
        if (np > 0) {
            p = (double *)calloc((size_t)np, sizeof(double));
        }
        if (alloc_hopf) {
            allocateHopf();
        }
    }

    void EquilibriumPoint::allocateHopf()
    {
        if (nsys <= 0) {
            return;
        }
        if (!has_hopf_info) {
            q_real = (double *)calloc((size_t)nsys, sizeof(double));
            q_imag = (double *)calloc((size_t)nsys, sizeof(double));
            p_real = (double *)calloc((size_t)nsys, sizeof(double));
            p_imag = (double *)calloc((size_t)nsys, sizeof(double));
            has_hopf_info = true;
        }
    }

    void EquilibriumPoint::freeBuffers()
    {
        if (y) {
            free(y);
            y = nullptr;
        }
        if (p) {
            free(p);
            p = nullptr;
        }
        if (tangent) {
            free(tangent);
            tangent = nullptr;
        }
        if (wr) {
            free(wr);
            wr = nullptr;
        }
        if (wi) {
            free(wi);
            wi = nullptr;
        }
        if (q_real) {
            free(q_real);
            q_real = nullptr;
        }
        if (q_imag) {
            free(q_imag);
            q_imag = nullptr;
        }
        if (p_real) {
            free(p_real);
            p_real = nullptr;
        }
        if (p_imag) {
            free(p_imag);
            p_imag = nullptr;
        }
        nsys = 0;
        np = 0;
        has_hopf_info = false;
    }

    // -------------------------------------------------------------------------
    // LimitCyclePoint
    // -------------------------------------------------------------------------

    LimitCyclePoint::LimitCyclePoint(const LimitCyclePoint &other)
    {
        *this = other;
    }

    LimitCyclePoint &LimitCyclePoint::operator=(const LimitCyclePoint &other)
    {
        if (this == &other) {
            return *this;
        }
        allocate(other.nsys, other.np, other.nstages, other.nnodes, other.nfloq, other.has_pd_info);
        if (nnodes > 0) {
            memcpy(t, other.t, (size_t)nnodes * sizeof(double));
            if (nnodes > 1) {
                memcpy(h, other.h, (size_t)(nnodes - 1) * sizeof(double));
            }
        }
        if (npts_y > 0) {
            memcpy(state_curr, other.state_curr, (size_t)npts_y * sizeof(double));
            memcpy(ypold, other.ypold, (size_t)npts_y * sizeof(double));
            memcpy(tangent, other.tangent, (size_t)(npts_y + 2) * sizeof(double));
        }
        if (np > 0) {
            memcpy(p, other.p, (size_t)np * sizeof(double));
        }
        if (nsys > 0) {
            memcpy(y_min, other.y_min, (size_t)nsys * sizeof(double));
            memcpy(y_max, other.y_max, (size_t)nsys * sizeof(double));
        }
        if (nfloq > 0) {
            memcpy(mu_real, other.mu_real, (size_t)nfloq * sizeof(double));
            memcpy(mu_imag, other.mu_imag, (size_t)nfloq * sizeof(double));
        }
        T = other.T;
        norm_l2 = other.norm_l2;
        trivial_err = other.trivial_err;
        n_unstable = other.n_unstable;
        stype = other.stype;
        if (other.has_pd_info && npts_y > 0) {
            memcpy(phi_pd, other.phi_pd, (size_t)npts_y * sizeof(double));
        }
        return *this;
    }

    LimitCyclePoint::LimitCyclePoint(LimitCyclePoint &&other) noexcept : nsys(other.nsys), np(other.np), nstages(other.nstages), nnodes(other.nnodes), npts_y(other.npts_y), nfloq(other.nfloq), t(other.t), h(other.h), state_curr(other.state_curr), ypold(other.ypold), tangent(other.tangent), p(other.p), y_min(other.y_min), y_max(other.y_max), mu_real(other.mu_real), mu_imag(other.mu_imag), T(other.T), norm_l2(other.norm_l2), trivial_err(other.trivial_err), n_unstable(other.n_unstable), stype(other.stype), has_pd_info(other.has_pd_info), phi_pd(other.phi_pd)
    {
        other.t = nullptr;
        other.h = nullptr;
        other.state_curr = nullptr;
        other.ypold = nullptr;
        other.tangent = nullptr;
        other.p = nullptr;
        other.y_min = nullptr;
        other.y_max = nullptr;
        other.mu_real = nullptr;
        other.mu_imag = nullptr;
        other.phi_pd = nullptr;
        other.nsys = 0;
        other.np = 0;
        other.nnodes = 0;
        other.npts_y = 0;
        other.nfloq = 0;
        other.has_pd_info = false;
    }

    LimitCyclePoint &LimitCyclePoint::operator=(LimitCyclePoint &&other) noexcept
    {
        if (this != &other) {
            freeBuffers();
            nsys = other.nsys;
            np = other.np;
            nstages = other.nstages;
            nnodes = other.nnodes;
            npts_y = other.npts_y;
            nfloq = other.nfloq;
            t = other.t;
            h = other.h;
            state_curr = other.state_curr;
            ypold = other.ypold;
            tangent = other.tangent;
            p = other.p;
            y_min = other.y_min;
            y_max = other.y_max;
            mu_real = other.mu_real;
            mu_imag = other.mu_imag;
            T = other.T;
            norm_l2 = other.norm_l2;
            trivial_err = other.trivial_err;
            n_unstable = other.n_unstable;
            stype = other.stype;
            has_pd_info = other.has_pd_info;
            phi_pd = other.phi_pd;

            other.t = nullptr;
            other.h = nullptr;
            other.state_curr = nullptr;
            other.ypold = nullptr;
            other.tangent = nullptr;
            other.p = nullptr;
            other.y_min = nullptr;
            other.y_max = nullptr;
            other.mu_real = nullptr;
            other.mu_imag = nullptr;
            other.phi_pd = nullptr;
            other.nsys = 0;
            other.np = 0;
            other.nnodes = 0;
            other.npts_y = 0;
            other.nfloq = 0;
            other.has_pd_info = false;
        }
        return *this;
    }

    LimitCyclePoint::~LimitCyclePoint()
    {
        freeBuffers();
    }

    void LimitCyclePoint::allocate(const ptrdiff_t in_nsys, const ptrdiff_t in_np, const ptrdiff_t in_nstages, const ptrdiff_t in_nnodes, const ptrdiff_t in_nfloq, const bool alloc_pd)
    {
        freeBuffers();
        nsys = in_nsys;
        np = in_np;
        nstages = in_nstages;
        nnodes = in_nnodes;
        npts_y = (nnodes > 1) ? (((nnodes - 1) * (nstages + 1) + 1) * nsys) : 0;
        if (nnodes > 0) {
            t = (double *)calloc((size_t)nnodes, sizeof(double));
        }
        if (nnodes > 1) {
            h = (double *)calloc((size_t)(nnodes - 1), sizeof(double));
        }
        if (npts_y > 0) {
            state_curr = (double *)calloc((size_t)npts_y, sizeof(double));
            ypold = (double *)calloc((size_t)npts_y, sizeof(double));
            tangent = (double *)calloc((size_t)(npts_y + 2), sizeof(double));
        }
        if (np > 0) {
            p = (double *)calloc((size_t)np, sizeof(double));
        }
        if (nsys > 0) {
            y_min = (double *)calloc((size_t)nsys, sizeof(double));
            y_max = (double *)calloc((size_t)nsys, sizeof(double));
        }
        if (in_nfloq > 0) {
            allocateFloquet(in_nfloq);
        }
        if (alloc_pd) {
            allocatePD();
        }
    }

    void LimitCyclePoint::allocateFloquet(const ptrdiff_t in_nfloq)
    {
        if (mu_real) {
            free(mu_real);
            mu_real = nullptr;
        }
        if (mu_imag) {
            free(mu_imag);
            mu_imag = nullptr;
        }
        nfloq = in_nfloq;
        if (nfloq > 0) {
            mu_real = (double *)calloc((size_t)nfloq, sizeof(double));
            mu_imag = (double *)calloc((size_t)nfloq, sizeof(double));
        }
    }

    void LimitCyclePoint::allocatePD()
    {
        if (npts_y <= 0) {
            return;
        }
        if (!has_pd_info) {
            phi_pd = (double *)calloc((size_t)npts_y, sizeof(double));
            has_pd_info = true;
        }
    }

    void LimitCyclePoint::freeBuffers()
    {
        if (t) {
            free(t);
            t = nullptr;
        }
        if (h) {
            free(h);
            h = nullptr;
        }
        if (state_curr) {
            free(state_curr);
            state_curr = nullptr;
        }
        if (ypold) {
            free(ypold);
            ypold = nullptr;
        }
        if (tangent) {
            free(tangent);
            tangent = nullptr;
        }
        if (p) {
            free(p);
            p = nullptr;
        }
        if (y_min) {
            free(y_min);
            y_min = nullptr;
        }
        if (y_max) {
            free(y_max);
            y_max = nullptr;
        }
        if (mu_real) {
            free(mu_real);
            mu_real = nullptr;
        }
        if (mu_imag) {
            free(mu_imag);
            mu_imag = nullptr;
        }
        if (phi_pd) {
            free(phi_pd);
            phi_pd = nullptr;
        }
        nsys = 0;
        np = 0;
        nnodes = 0;
        npts_y = 0;
        nfloq = 0;
        has_pd_info = false;
    }

    // -------------------------------------------------------------------------
    // EquilibriumBranch & LimitCycleBranch
    // -------------------------------------------------------------------------

    EquilibriumBranch::EquilibriumBranch(EquilibriumBranch &&other) noexcept : name(std::move(other.name)), parent_branch(std::move(other.parent_branch)), parent_index(other.parent_index), pts(other.pts), count(other.count), cap(other.cap)
    {
        other.pts = nullptr;
        other.count = 0;
        other.cap = 0;
    }

    EquilibriumBranch &EquilibriumBranch::operator=(EquilibriumBranch &&other) noexcept
    {
        if (this != &other) {
            clear();
            name = std::move(other.name);
            parent_branch = std::move(other.parent_branch);
            parent_index = other.parent_index;
            pts = other.pts;
            count = other.count;
            cap = other.cap;
            other.pts = nullptr;
            other.count = 0;
            other.cap = 0;
        }
        return *this;
    }

    EquilibriumBranch::~EquilibriumBranch()
    {
        clear();
    }

    void EquilibriumBranch::clear()
    {
        if (pts) {
            for (ptrdiff_t i = 0; i < count; i++) {
                pts[i].~EquilibriumPoint();
            }
            free(pts);
            pts = nullptr;
        }
        count = 0;
        cap = 0;
    }

    void EquilibriumBranch::reserve(const ptrdiff_t new_cap)
    {
        if (new_cap <= cap) {
            return;
        }
        EquilibriumPoint *new_pts = (EquilibriumPoint *)malloc((size_t)new_cap * sizeof(EquilibriumPoint));
        for (ptrdiff_t i = 0; i < count; i++) {
            new (&new_pts[i]) EquilibriumPoint(std::move(pts[i]));
            pts[i].~EquilibriumPoint();
        }
        if (pts) {
            free(pts);
        }
        pts = new_pts;
        cap = new_cap;
    }

    void EquilibriumBranch::pushBack(const EquilibriumPoint &pt)
    {
        if (count >= cap) {
            reserve(cap ? (2 * cap) : 64);
        }
        new (&pts[count]) EquilibriumPoint(pt);
        count++;
    }

    void EquilibriumBranch::pushBackMove(EquilibriumPoint &&pt)
    {
        if (count >= cap) {
            reserve(cap ? (2 * cap) : 64);
        }
        new (&pts[count]) EquilibriumPoint(std::move(pt));
        count++;
    }

    void EquilibriumBranch::reverseInPlace()
    {
        for (ptrdiff_t i = 0; i < count / 2; i++) {
            EquilibriumPoint tmp = std::move(pts[i]);
            pts[i] = std::move(pts[count - 1 - i]);
            pts[count - 1 - i] = std::move(tmp);
        }
        for (ptrdiff_t i = 0; i < count; i++) {
            for (ptrdiff_t j = 0; j < pts[i].nsys + 1; j++) {
                pts[i].tangent[j] = -pts[i].tangent[j];
            }
        }
    }

    void EquilibriumBranch::appendBranch(const EquilibriumBranch &other, const bool skip_first)
    {
        const ptrdiff_t start = skip_first ? 1 : 0;
        if (other.count <= start) {
            return;
        }
        reserve(count + (other.count - start));
        for (ptrdiff_t i = start; i < other.count; i++) {
            pushBack(other.pts[i]);
        }
    }

    LimitCycleBranch::LimitCycleBranch(LimitCycleBranch &&other) noexcept : name(std::move(other.name)), parent_branch(std::move(other.parent_branch)), parent_index(other.parent_index), nstages(other.nstages), pts(other.pts), count(other.count), cap(other.cap)
    {
        other.pts = nullptr;
        other.count = 0;
        other.cap = 0;
    }

    LimitCycleBranch &LimitCycleBranch::operator=(LimitCycleBranch &&other) noexcept
    {
        if (this != &other) {
            clear();
            name = std::move(other.name);
            parent_branch = std::move(other.parent_branch);
            parent_index = other.parent_index;
            nstages = other.nstages;
            pts = other.pts;
            count = other.count;
            cap = other.cap;
            other.pts = nullptr;
            other.count = 0;
            other.cap = 0;
        }
        return *this;
    }

    LimitCycleBranch::~LimitCycleBranch()
    {
        clear();
    }

    void LimitCycleBranch::clear()
    {
        if (pts) {
            for (ptrdiff_t i = 0; i < count; i++) {
                pts[i].~LimitCyclePoint();
            }
            free(pts);
            pts = nullptr;
        }
        count = 0;
        cap = 0;
    }

    void LimitCycleBranch::reserve(const ptrdiff_t new_cap)
    {
        if (new_cap <= cap) {
            return;
        }
        LimitCyclePoint *new_pts = (LimitCyclePoint *)malloc((size_t)new_cap * sizeof(LimitCyclePoint));
        for (ptrdiff_t i = 0; i < count; i++) {
            new (&new_pts[i]) LimitCyclePoint(std::move(pts[i]));
            pts[i].~LimitCyclePoint();
        }
        if (pts) {
            free(pts);
        }
        pts = new_pts;
        cap = new_cap;
    }

    void LimitCycleBranch::pushBack(const LimitCyclePoint &pt)
    {
        if (count >= cap) {
            reserve(cap ? (2 * cap) : 64);
        }
        new (&pts[count]) LimitCyclePoint(pt);
        count++;
    }

    void LimitCycleBranch::pushBackMove(LimitCyclePoint &&pt)
    {
        if (count >= cap) {
            reserve(cap ? (2 * cap) : 64);
        }
        new (&pts[count]) LimitCyclePoint(std::move(pt));
        count++;
    }

    void LimitCycleBranch::reverseInPlace()
    {
        for (ptrdiff_t i = 0; i < count / 2; i++) {
            LimitCyclePoint tmp = std::move(pts[i]);
            pts[i] = std::move(pts[count - 1 - i]);
            pts[count - 1 - i] = std::move(tmp);
        }
        for (ptrdiff_t i = 0; i < count; i++) {
            for (ptrdiff_t j = 0; j < pts[i].npts_y + 2; j++) {
                pts[i].tangent[j] = -pts[i].tangent[j];
            }
        }
    }

    void LimitCycleBranch::appendBranch(const LimitCycleBranch &other, const bool skip_first)
    {
        const ptrdiff_t start = skip_first ? 1 : 0;
        if (other.count <= start) {
            return;
        }
        reserve(count + (other.count - start));
        for (ptrdiff_t i = start; i < other.count; i++) {
            pushBack(other.pts[i]);
        }
    }

    // -------------------------------------------------------------------------
    // LocalHDF5Archive helpers
    // -------------------------------------------------------------------------

    static void serialize_str(H5::Group &grp, const std::string &name, const std::string &val)
    {
        if (val.empty()) {
            const char empty = '\0';
            ::serialize<char, 1>(grp, name, &empty, { 1 });
        }
        else {
            ::serialize<char, 1>(grp, name, val.c_str(), { (hsize_t)val.size() });
        }
    }

    static std::string deserialize_str(H5::Group &grp, const std::string &name)
    {
        if (!grp.nameExists(name)) {
            return "";
        }
        char *buf = nullptr;
        size_t sz = 0;
        ::deserialize(grp, name, buf, sz);
        std::string res = buf ? std::string(buf) : "";
        free(buf);
        return res;
    }

    static std::string join_lines(const std::vector<std::string> &items)
    {
        std::string out;
        for (size_t i = 0; i < items.size(); i++) {
            if (i > 0) {
                out += '\n';
            }
            out += items[i];
        }
        return out;
    }

    static std::vector<std::string> split_lines(const std::string &s)
    {
        std::vector<std::string> out;
        if (s.empty()) {
            return out;
        }
        size_t start = 0;
        while (start <= s.size()) {
            size_t pos = s.find('\n', start);
            if (pos == std::string::npos) {
                out.push_back(s.substr(start));
                break;
            }
            out.push_back(s.substr(start, pos - start));
            start = pos + 1;
        }
        return out;
    }

    static herr_t collect_names_cb(hid_t, const char *name, const H5L_info_t *, void *op_data)
    {
        if (name && name[0] != '\0') {
            ((std::vector<std::string> *)op_data)->emplace_back(name);
        }
        return 0;
    }

    static std::vector<std::string> list_subgroups(H5::Group &grp)
    {
        std::vector<std::string> names;
        H5Literate(grp.getId(), H5_INDEX_NAME, H5_ITER_INC, NULL, collect_names_cb, &names);
        return names;
    }

    static void sort_branch_names(std::vector<std::string> &names)
    {
        auto parse_idx = [](const std::string &s) -> int {
            size_t pos = s.find('_');
            if (pos == std::string::npos) {
                return 0;
            }
            return std::atoi(s.c_str() + pos + 1);
        };
        std::sort(names.begin(), names.end(), [&](const std::string &a, const std::string &b) { return parse_idx(a) < parse_idx(b); });
    }

    void LocalHDF5Archive::write(const std::string &filepath, const LocalODESystem &sys, const EquilibriumBranch *eq_branches, const ptrdiff_t n_eq, const LimitCycleBranch *lc_branches, const ptrdiff_t n_lc)
    {
        std::filesystem::path fpath(filepath);
        if (fpath.has_parent_path()) {
            std::filesystem::create_directories(fpath.parent_path());
        }

        H5::H5File file(filepath.c_str(), H5F_ACC_TRUNC);

        // /meta_data
        {
            H5::Group meta = file.createGroup("meta_data");
            const std::string program_argv = get_program_argv();
            const std::string cwd = std::filesystem::current_path().string();
            const std::string schema = "twist_local_continuation_v1";
            ::serialize<int>(meta, "format_version", 1);
            serialize_str(meta, "schema", schema);
            serialize_str(meta, "directory", cwd);
            serialize_str(meta, "cmdline", program_argv);
            serialize_str(meta, "spec_path", sys.m_spec_path);
            ::serialize<int>(meta, "mode", (int)sys.m_mode);
            ::serialize<double>(meta, "wave_speed", sys.m_wave_speed);
        }

        // /basic_info
        {
            H5::Group info = file.createGroup("basic_info");
            serialize_str(info, "name", sys.m_name);
            serialize_str(info, "parameter_set", sys.m_parameter_set);
            serialize_str(info, "parameter", sys.m_parameter_name);
            ::serialize<int>(info, "pindex", sys.m_pindex);
            ::serialize<size_t>(info, "np", (size_t)sys.m_np);
            ::serialize<size_t>(info, "nsys", (size_t)sys.m_nsys);
            serialize_str(info, "state_names", join_lines(sys.m_state_names));
            serialize_str(info, "param_names", join_lines(sys.m_param_names));

            const int ntr = (int)sys.m_transforms.size();
            ::serialize<int>(info, "n_transforms", ntr);
            if (ntr > 0) {
                std::vector<int> tr_idx(ntr);
                std::vector<double> tr_shift(ntr), tr_scale(ntr);
                for (int i = 0; i < ntr; i++) {
                    tr_idx[i] = sys.m_transforms[i].index;
                    tr_shift[i] = sys.m_transforms[i].shift;
                    tr_scale[i] = sys.m_transforms[i].scale;
                }
                ::serialize<int, 1>(info, "transform_indices", tr_idx.data(), { (hsize_t)ntr });
                ::serialize<double, 1>(info, "transform_shifts", tr_shift.data(), { (hsize_t)ntr });
                ::serialize<double, 1>(info, "transform_scales", tr_scale.data(), { (hsize_t)ntr });
            }
        }

        H5::Group branches_grp = file.createGroup("branches");

        // Write equilibrium branches
        for (ptrdiff_t b = 0; b < n_eq; b++) {
            const EquilibriumBranch &br = eq_branches[b];
            const std::string bname = br.name.empty() ? fmt::format("eq_{}", b) : br.name;
            H5::Group bgrp = branches_grp.createGroup(bname);
            ::serialize<int>(bgrp, "branch_type", 0);
            serialize_str(bgrp, "parent_branch", br.parent_branch);
            ::serialize<int>(bgrp, "parent_index", br.parent_index);
            ::serialize<size_t>(bgrp, "count", (size_t)br.count);

            if (br.count > 0) {
                const ptrdiff_t m = sys.m_nsys;
                std::vector<double> p_vals(br.count);
                std::vector<double> y_vals(br.count * m);
                std::vector<int> n_unst(br.count);
                std::vector<int> stypes(br.count);

                for (ptrdiff_t i = 0; i < br.count; i++) {
                    const EquilibriumPoint &pt = br.pts[i];
                    p_vals[i] = pt.p[sys.m_pindex];
                    memcpy(&y_vals[i * m], pt.y, (size_t)m * sizeof(double));
                    n_unst[i] = pt.n_unstable;
                    stypes[i] = (int)pt.stype;

                    H5::Group pgrp = bgrp.createGroup(fmt::format("{}", i));
                    ::serialize<double, 1>(pgrp, "y", pt.y, { (hsize_t)pt.nsys });
                    ::serialize<double, 1>(pgrp, "p", pt.p, { (hsize_t)pt.np });
                    ::serialize<double, 1>(pgrp, "tangent", pt.tangent, { (hsize_t)(pt.nsys + 1) });
                    ::serialize<double, 1>(pgrp, "wr", pt.wr, { (hsize_t)pt.nsys });
                    ::serialize<double, 1>(pgrp, "wi", pt.wi, { (hsize_t)pt.nsys });
                    ::serialize<int>(pgrp, "n_unstable", pt.n_unstable);
                    ::serialize<int>(pgrp, "stype", (int)pt.stype);

                    if (pt.has_hopf_info) {
                        H5::Group hgrp = pgrp.createGroup("hopf_info");
                        ::serialize<double>(hgrp, "omega", pt.omega);
                        ::serialize<double>(hgrp, "l1", pt.l1);
                        ::serialize<double, 1>(hgrp, "q_real", pt.q_real, { (hsize_t)pt.nsys });
                        ::serialize<double, 1>(hgrp, "q_imag", pt.q_imag, { (hsize_t)pt.nsys });
                        ::serialize<double, 1>(hgrp, "p_real", pt.p_real, { (hsize_t)pt.nsys });
                        ::serialize<double, 1>(hgrp, "p_imag", pt.p_imag, { (hsize_t)pt.nsys });
                    }
                }

                ::serialize<double, 1>(bgrp, "p_values", p_vals.data(), { (hsize_t)br.count });
                ::serialize<double, 2>(bgrp, "y_values", y_vals.data(), { (hsize_t)br.count, (hsize_t)m });
                ::serialize<int, 1>(bgrp, "n_unstable", n_unst.data(), { (hsize_t)br.count });
                ::serialize<int, 1>(bgrp, "stypes", stypes.data(), { (hsize_t)br.count });
            }
        }

        // Write limit-cycle branches
        for (ptrdiff_t b = 0; b < n_lc; b++) {
            const LimitCycleBranch &br = lc_branches[b];
            const std::string bname = br.name.empty() ? fmt::format("lc_{}", b) : br.name;
            H5::Group bgrp = branches_grp.createGroup(bname);
            ::serialize<int>(bgrp, "branch_type", 1);
            serialize_str(bgrp, "parent_branch", br.parent_branch);
            ::serialize<int>(bgrp, "parent_index", br.parent_index);
            ::serialize<size_t>(bgrp, "count", (size_t)br.count);
            ::serialize<size_t>(bgrp, "nstages", (size_t)br.nstages);
            if ((br.nstages >= 1) && (br.nstages < (ptrdiff_t)GL_methods.size())) {
                const double *c_P = std::get<4>(GL_methods[(size_t)br.nstages]);
                ::serialize<double, 2>(bgrp, "P", c_P, { (hsize_t)br.nstages, (hsize_t)br.nstages });
            }

            if (br.count > 0) {
                const ptrdiff_t m = sys.m_nsys;
                std::vector<double> p_vals(br.count);
                std::vector<double> T_vals(br.count);
                std::vector<double> y_min(br.count * m);
                std::vector<double> y_max(br.count * m);
                std::vector<double> norm_l2(br.count);
                std::vector<int> n_unst(br.count);
                std::vector<int> stypes(br.count);

                for (ptrdiff_t i = 0; i < br.count; i++) {
                    const LimitCyclePoint &pt = br.pts[i];
                    p_vals[i] = pt.p[sys.m_pindex];
                    T_vals[i] = pt.T;
                    memcpy(&y_min[i * m], pt.y_min, (size_t)m * sizeof(double));
                    memcpy(&y_max[i * m], pt.y_max, (size_t)m * sizeof(double));
                    norm_l2[i] = pt.norm_l2;
                    n_unst[i] = pt.n_unstable;
                    stypes[i] = (int)pt.stype;

                    H5::Group pgrp = bgrp.createGroup(fmt::format("{}", i));
                    ::serialize<size_t>(pgrp, "nnodes", (size_t)pt.nnodes);
                    ::serialize<double, 1>(pgrp, "t", pt.t, { (hsize_t)pt.nnodes });
                    ::serialize<double, 1>(pgrp, "h", pt.h, { (hsize_t)(pt.nnodes - 1) });
                    ::serialize<double, 1>(pgrp, "state_curr", pt.state_curr, { (hsize_t)pt.npts_y });
                    ::serialize<double, 1>(pgrp, "ypold", pt.ypold, { (hsize_t)pt.npts_y });
                    ::serialize<double, 1>(pgrp, "tangent", pt.tangent, { (hsize_t)(pt.npts_y + 2) });
                    ::serialize<double, 1>(pgrp, "p", pt.p, { (hsize_t)pt.np });
                    ::serialize<double>(pgrp, "T", pt.T);
                    ::serialize<double>(pgrp, "norm_l2", pt.norm_l2);
                    ::serialize<double>(pgrp, "trivial_err", pt.trivial_err);
                    ::serialize<int>(pgrp, "n_unstable", pt.n_unstable);
                    ::serialize<int>(pgrp, "stype", (int)pt.stype);

                    if (pt.nfloq > 0) {
                        ::serialize<double, 1>(pgrp, "mu_real", pt.mu_real, { (hsize_t)pt.nfloq });
                        ::serialize<double, 1>(pgrp, "mu_imag", pt.mu_imag, { (hsize_t)pt.nfloq });
                    }
                    if (pt.has_pd_info && pt.phi_pd != nullptr) {
                        H5::Group pdgrp = pgrp.createGroup("pd_info");
                        ::serialize<double, 1>(pdgrp, "phi", pt.phi_pd, { (hsize_t)pt.npts_y });
                    }
                }

                ::serialize<double, 1>(bgrp, "p_values", p_vals.data(), { (hsize_t)br.count });
                ::serialize<double, 1>(bgrp, "T_values", T_vals.data(), { (hsize_t)br.count });
                ::serialize<double, 2>(bgrp, "y_min", y_min.data(), { (hsize_t)br.count, (hsize_t)m });
                ::serialize<double, 2>(bgrp, "y_max", y_max.data(), { (hsize_t)br.count, (hsize_t)m });
                ::serialize<double, 1>(bgrp, "norm_l2", norm_l2.data(), { (hsize_t)br.count });
                ::serialize<int, 1>(bgrp, "n_unstable", n_unst.data(), { (hsize_t)br.count });
                ::serialize<int, 1>(bgrp, "stypes", stypes.data(), { (hsize_t)br.count });
            }
        }

        file.flush(H5F_SCOPE_GLOBAL);
        file.close();
    }

    LocalArchiveMetadata LocalHDF5Archive::readMetadata(const std::string &filepath)
    {
        verify_hdf5_file(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        if (!file.nameExists("meta_data") || !file.nameExists("basic_info") || !file.nameExists("branches")) {
            throw std::runtime_error(fmt::format("'{}' is not a valid local-continuation HDF5 file", filepath));
        }

        LocalArchiveMetadata meta_out;
        {
            H5::Group meta = file.openGroup("meta_data");
            int mode_int = 0;
            ::deserialize(meta, "format_version", meta_out.format_version);
            meta_out.spec_path = deserialize_str(meta, "spec_path");
            ::deserialize(meta, "mode", mode_int);
            meta_out.mode = (LocalMode)mode_int;
            ::deserialize(meta, "wave_speed", meta_out.wave_speed);
        }
        {
            H5::Group info = file.openGroup("basic_info");
            size_t np_s = 0, nsys_s = 0;
            int ntr = 0;
            meta_out.name = deserialize_str(info, "name");
            meta_out.parameter_set = deserialize_str(info, "parameter_set");
            meta_out.parameter_name = deserialize_str(info, "parameter");
            ::deserialize(info, "pindex", meta_out.pindex);
            ::deserialize(info, "np", np_s);
            ::deserialize(info, "nsys", nsys_s);
            meta_out.np = (ptrdiff_t)np_s;
            meta_out.nsys = (ptrdiff_t)nsys_s;
            meta_out.state_names = split_lines(deserialize_str(info, "state_names"));
            meta_out.param_names = split_lines(deserialize_str(info, "param_names"));
            if (info.nameExists("n_transforms")) {
                ::deserialize(info, "n_transforms", ntr);
                if (ntr > 0) {
                    int *tr_idx = nullptr;
                    double *tr_shift = nullptr, *tr_scale = nullptr;
                    ::deserialize(info, "transform_indices", tr_idx);
                    ::deserialize(info, "transform_shifts", tr_shift);
                    ::deserialize(info, "transform_scales", tr_scale);
                    for (int i = 0; i < ntr; i++) {
                        meta_out.transforms.push_back({ tr_idx[i], tr_shift[i], tr_scale[i] });
                    }
                    free(tr_idx);
                    free(tr_shift);
                    free(tr_scale);
                }
            }
        }

        H5::Group bgrp = file.openGroup("branches");
        std::vector<std::string> bnames = list_subgroups(bgrp);
        for (const auto &bn : bnames) {
            H5::Group bg = bgrp.openGroup(bn);
            int btype = 0;
            ::deserialize(bg, "branch_type", btype);
            if (btype == 0) {
                meta_out.eq_branch_names.push_back(bn);
            }
            else {
                meta_out.lc_branch_names.push_back(bn);
            }
        }
        sort_branch_names(meta_out.eq_branch_names);
        sort_branch_names(meta_out.lc_branch_names);
        return meta_out;
    }

    static EquilibriumPoint read_eq_point_from_group(H5::Group &pgrp, const ptrdiff_t nsys, const ptrdiff_t np)
    {
        EquilibriumPoint pt;
        const bool has_hopf = pgrp.nameExists("hopf_info");
        pt.allocate(nsys, np, has_hopf);

        double *tmp = nullptr;
        ::deserialize(pgrp, "y", tmp);
        memcpy(pt.y, tmp, (size_t)nsys * sizeof(double));
        ::deserialize(pgrp, "p", tmp);
        memcpy(pt.p, tmp, (size_t)np * sizeof(double));
        ::deserialize(pgrp, "tangent", tmp);
        memcpy(pt.tangent, tmp, (size_t)(nsys + 1) * sizeof(double));
        ::deserialize(pgrp, "wr", tmp);
        memcpy(pt.wr, tmp, (size_t)nsys * sizeof(double));
        ::deserialize(pgrp, "wi", tmp);
        memcpy(pt.wi, tmp, (size_t)nsys * sizeof(double));
        free(tmp);

        int st_int = 0;
        ::deserialize(pgrp, "n_unstable", pt.n_unstable);
        ::deserialize(pgrp, "stype", st_int);
        pt.stype = (LocalBifType)st_int;

        if (has_hopf) {
            H5::Group hgrp = pgrp.openGroup("hopf_info");
            ::deserialize(hgrp, "omega", pt.omega);
            ::deserialize(hgrp, "l1", pt.l1);
            double *hbuf = nullptr;
            ::deserialize(hgrp, "q_real", hbuf);
            memcpy(pt.q_real, hbuf, (size_t)nsys * sizeof(double));
            ::deserialize(hgrp, "q_imag", hbuf);
            memcpy(pt.q_imag, hbuf, (size_t)nsys * sizeof(double));
            ::deserialize(hgrp, "p_real", hbuf);
            memcpy(pt.p_real, hbuf, (size_t)nsys * sizeof(double));
            ::deserialize(hgrp, "p_imag", hbuf);
            memcpy(pt.p_imag, hbuf, (size_t)nsys * sizeof(double));
            free(hbuf);
        }
        return pt;
    }

    static LimitCyclePoint read_lc_point_from_group(H5::Group &pgrp, const ptrdiff_t nsys, const ptrdiff_t np, const ptrdiff_t nstages)
    {
        size_t nn_s = 0;
        ::deserialize(pgrp, "nnodes", nn_s);
        const ptrdiff_t nnodes = (ptrdiff_t)nn_s;
        ptrdiff_t nfloq = 0;
        if (pgrp.nameExists("mu_real")) {
            nfloq = nsys;
        }
        const bool has_pd = pgrp.nameExists("pd_info");

        LimitCyclePoint pt;
        pt.allocate(nsys, np, nstages, nnodes, nfloq, has_pd);

        double *tmp = nullptr;
        ::deserialize(pgrp, "t", tmp);
        memcpy(pt.t, tmp, (size_t)nnodes * sizeof(double));
        ::deserialize(pgrp, "h", tmp);
        memcpy(pt.h, tmp, (size_t)(nnodes - 1) * sizeof(double));
        ::deserialize(pgrp, "state_curr", tmp);
        memcpy(pt.state_curr, tmp, (size_t)pt.npts_y * sizeof(double));
        ::deserialize(pgrp, "ypold", tmp);
        memcpy(pt.ypold, tmp, (size_t)pt.npts_y * sizeof(double));
        ::deserialize(pgrp, "tangent", tmp);
        memcpy(pt.tangent, tmp, (size_t)(pt.npts_y + 2) * sizeof(double));
        ::deserialize(pgrp, "p", tmp);
        memcpy(pt.p, tmp, (size_t)np * sizeof(double));
        if (nfloq > 0) {
            ::deserialize(pgrp, "mu_real", tmp);
            memcpy(pt.mu_real, tmp, (size_t)nfloq * sizeof(double));
            ::deserialize(pgrp, "mu_imag", tmp);
            memcpy(pt.mu_imag, tmp, (size_t)nfloq * sizeof(double));
        }
        if (has_pd) {
            H5::Group pdgrp = pgrp.openGroup("pd_info");
            ::deserialize(pdgrp, "phi", tmp);
            memcpy(pt.phi_pd, tmp, (size_t)pt.npts_y * sizeof(double));
        }
        free(tmp);

        ::deserialize(pgrp, "T", pt.T);
        ::deserialize(pgrp, "norm_l2", pt.norm_l2);
        ::deserialize(pgrp, "trivial_err", pt.trivial_err);
        int st_int = 0;
        ::deserialize(pgrp, "n_unstable", pt.n_unstable);
        ::deserialize(pgrp, "stype", st_int);
        pt.stype = (LocalBifType)st_int;

        // Recompute y_min / y_max over nodes and stages
        for (ptrdiff_t d = 0; d < nsys; d++) {
            pt.y_min[d] = pt.state_curr[d];
            pt.y_max[d] = pt.state_curr[d];
        }
        const ptrdiff_t total_pts = pt.npts_y / nsys;
        for (ptrdiff_t k = 1; k < total_pts; k++) {
            for (ptrdiff_t d = 0; d < nsys; d++) {
                const double val = pt.state_curr[k * nsys + d];
                pt.y_min[d] = std::min(pt.y_min[d], val);
                pt.y_max[d] = std::max(pt.y_max[d], val);
            }
        }
        return pt;
    }

    std::vector<LocalBifEntry> LocalHDF5Archive::listBifurcations(const std::string &filepath)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        std::vector<LocalBifEntry> out;

        for (const auto &bn : meta.eq_branch_names) {
            H5::Group bg = file.openGroup(fmt::format("branches/{}", bn));
            size_t cnt_s = 0;
            ::deserialize(bg, "count", cnt_s);
            if (cnt_s == 0) {
                continue;
            }
            double *p_vals = nullptr;
            int *stypes = nullptr;
            ::deserialize(bg, "p_values", p_vals);
            ::deserialize(bg, "stypes", stypes);
            for (size_t i = 0; i < cnt_s; i++) {
                if (stypes[i] != (int)LocalBifType::regular) {
                    LocalBifEntry e;
                    e.branch_name = bn;
                    e.is_limit_cycle = false;
                    e.index = (int)i;
                    e.stype = (LocalBifType)stypes[i];
                    e.param_val = p_vals[i];
                    if (e.stype == LocalBifType::hopf) {
                        H5::Group pg = bg.openGroup(fmt::format("{}", i));
                        if (pg.nameExists("hopf_info")) {
                            H5::Group hg = pg.openGroup("hopf_info");
                            ::deserialize(hg, "omega", e.omega);
                            ::deserialize(hg, "l1", e.l1);
                        }
                    }
                    out.push_back(e);
                }
            }
            free(p_vals);
            free(stypes);
        }

        for (const auto &bn : meta.lc_branch_names) {
            H5::Group bg = file.openGroup(fmt::format("branches/{}", bn));
            size_t cnt_s = 0;
            ::deserialize(bg, "count", cnt_s);
            if (cnt_s == 0) {
                continue;
            }
            double *p_vals = nullptr, *T_vals = nullptr;
            int *stypes = nullptr;
            ::deserialize(bg, "p_values", p_vals);
            ::deserialize(bg, "T_values", T_vals);
            ::deserialize(bg, "stypes", stypes);
            for (size_t i = 0; i < cnt_s; i++) {
                if (stypes[i] != (int)LocalBifType::regular) {
                    LocalBifEntry e;
                    e.branch_name = bn;
                    e.is_limit_cycle = true;
                    e.index = (int)i;
                    e.stype = (LocalBifType)stypes[i];
                    e.param_val = p_vals[i];
                    e.period = T_vals[i];
                    out.push_back(e);
                }
            }
            free(p_vals);
            free(T_vals);
            free(stypes);
        }

        return out;
    }

    void LocalHDF5Archive::loadEquilibriumBranch(const std::string &filepath, const std::string &branch_name, EquilibriumBranch &out_branch)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        const std::string path = fmt::format("branches/{}", branch_name);
        if (!file.nameExists(path)) {
            throw std::runtime_error(fmt::format("Branch '{}' not found in '{}'", branch_name, filepath));
        }
        H5::Group bg = file.openGroup(path);
        int btype = -1;
        ::deserialize(bg, "branch_type", btype);
        if (btype != 0) {
            throw std::runtime_error(fmt::format("Branch '{}' is not an equilibrium branch", branch_name));
        }

        size_t cnt_s = 0;
        ::deserialize(bg, "count", cnt_s);
        out_branch.clear();
        out_branch.name = branch_name;
        out_branch.parent_branch = deserialize_str(bg, "parent_branch");
        ::deserialize(bg, "parent_index", out_branch.parent_index);
        out_branch.reserve((ptrdiff_t)cnt_s);

        for (size_t i = 0; i < cnt_s; i++) {
            H5::Group pg = bg.openGroup(fmt::format("{}", i));
            out_branch.pushBackMove(read_eq_point_from_group(pg, meta.nsys, meta.np));
        }
    }

    void LocalHDF5Archive::loadLimitCycleBranch(const std::string &filepath, const std::string &branch_name, LimitCycleBranch &out_branch)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        const std::string path = fmt::format("branches/{}", branch_name);
        if (!file.nameExists(path)) {
            throw std::runtime_error(fmt::format("Branch '{}' not found in '{}'", branch_name, filepath));
        }
        H5::Group bg = file.openGroup(path);
        int btype = -1;
        ::deserialize(bg, "branch_type", btype);
        if (btype != 1) {
            throw std::runtime_error(fmt::format("Branch '{}' is not a limit-cycle branch", branch_name));
        }

        size_t cnt_s = 0, nst_s = 4;
        ::deserialize(bg, "count", cnt_s);
        ::deserialize(bg, "nstages", nst_s);
        out_branch.clear();
        out_branch.name = branch_name;
        out_branch.parent_branch = deserialize_str(bg, "parent_branch");
        ::deserialize(bg, "parent_index", out_branch.parent_index);
        out_branch.nstages = (ptrdiff_t)nst_s;
        out_branch.reserve((ptrdiff_t)cnt_s);

        for (size_t i = 0; i < cnt_s; i++) {
            H5::Group pg = bg.openGroup(fmt::format("{}", i));
            out_branch.pushBackMove(read_lc_point_from_group(pg, meta.nsys, meta.np, (ptrdiff_t)nst_s));
        }
    }

    void LocalHDF5Archive::loadEquilibriumPoint(const std::string &filepath, const std::string &branch_name, const int index, EquilibriumPoint &out_pt)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        H5::Group bg = file.openGroup(fmt::format("branches/{}", branch_name));
        size_t cnt_s = 0;
        ::deserialize(bg, "count", cnt_s);
        const int n = (int)cnt_s;
        if (n == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' is empty", branch_name));
        }
        const int idx = ((index % n) + n) % n;
        H5::Group pg = bg.openGroup(fmt::format("{}", idx));
        out_pt = read_eq_point_from_group(pg, meta.nsys, meta.np);
    }

    void LocalHDF5Archive::loadLimitCyclePoint(const std::string &filepath, const std::string &branch_name, const int index, LimitCyclePoint &out_pt)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);
        H5::Group bg = file.openGroup(fmt::format("branches/{}", branch_name));
        size_t cnt_s = 0, nst_s = 4;
        ::deserialize(bg, "count", cnt_s);
        ::deserialize(bg, "nstages", nst_s);
        const int n = (int)cnt_s;
        if (n == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' is empty", branch_name));
        }
        const int idx = ((index % n) + n) % n;
        H5::Group pg = bg.openGroup(fmt::format("{}", idx));
        out_pt = read_lc_point_from_group(pg, meta.nsys, meta.np, (ptrdiff_t)nst_s);
    }

    void LocalHDF5Archive::printSummary(const std::string &filepath)
    {
        LocalArchiveMetadata meta = readMetadata(filepath);
        H5::H5File file(filepath.c_str(), H5F_ACC_RDONLY);

        fmt::println(COLOR_CYAN "=== Local Continuation Archive: {} ===" COLOR_RESET, filepath);
        fmt::println("Model        : {} (set: '{}', mode: {}, nsys = {})", meta.name, meta.parameter_set, (meta.mode == LocalMode::ode) ? "ODE" : "twave-ODE", meta.nsys);
        fmt::println("Parameter    : {} (index {})", meta.parameter_name, meta.pindex);
        if (!meta.spec_path.empty()) {
            fmt::println("Spec         : {}", meta.spec_path);
        }

        auto print_branch_header = [&]() {
            fmt::println("\n{:<10s} | {:<12s} | {:>6s} | {:>25s} | {:<16s} | {}", "Branch", "Type", "Points", "Parameter Range", "Parent", "Bifurcations");
            fmt::println("{:-<96s}", "");
        };
        print_branch_header();

        for (const auto &bn : meta.eq_branch_names) {
            H5::Group bg = file.openGroup(fmt::format("branches/{}", bn));
            size_t cnt_s = 0;
            int p_idx = -1;
            ::deserialize(bg, "count", cnt_s);
            ::deserialize(bg, "parent_index", p_idx);
            std::string p_br = deserialize_str(bg, "parent_branch");
            std::string parent_str = p_br.empty() ? "-" : fmt::format("{}[{}]", p_br, p_idx);

            std::string prange = "-";
            std::string bifs;
            if (cnt_s > 0) {
                double *p_vals = nullptr;
                int *stypes = nullptr;
                ::deserialize(bg, "p_values", p_vals);
                ::deserialize(bg, "stypes", stypes);
                auto [mn, mx] = std::minmax_element(p_vals, p_vals + cnt_s);
                prange = fmt::format("[{:.4g}, {:.4g}]", *mn, *mx);
                for (size_t i = 0; i < cnt_s; i++) {
                    if (stypes[i] != 0) {
                        if (!bifs.empty()) {
                            bifs += ", ";
                        }
                        bifs += fmt::format("{}@{} ({:.4g})", bif_type_short((LocalBifType)stypes[i]), i, p_vals[i]);
                    }
                }
                free(p_vals);
                free(stypes);
            }
            if (bifs.empty()) {
                bifs = "-";
            }
            fmt::println("{:<10s} | {:<12s} | {:>6d} | {:>25s} | {:<16s} | {}", bn, "Equilibrium", (int)cnt_s, prange, parent_str, bifs);
        }

        for (const auto &bn : meta.lc_branch_names) {
            H5::Group bg = file.openGroup(fmt::format("branches/{}", bn));
            size_t cnt_s = 0;
            int p_idx = -1;
            ::deserialize(bg, "count", cnt_s);
            ::deserialize(bg, "parent_index", p_idx);
            std::string p_br = deserialize_str(bg, "parent_branch");
            std::string parent_str = p_br.empty() ? "-" : fmt::format("{}[{}]", p_br, p_idx);

            std::string prange = "-";
            std::string bifs;
            if (cnt_s > 0) {
                double *p_vals = nullptr, *T_vals = nullptr;
                int *stypes = nullptr;
                ::deserialize(bg, "p_values", p_vals);
                ::deserialize(bg, "T_values", T_vals);
                ::deserialize(bg, "stypes", stypes);
                auto [mn, mx] = std::minmax_element(p_vals, p_vals + cnt_s);
                prange = fmt::format("[{:.4g}, {:.4g}]", *mn, *mx);
                for (size_t i = 0; i < cnt_s; i++) {
                    if (stypes[i] != 0) {
                        if (!bifs.empty()) {
                            bifs += ", ";
                        }
                        bifs += fmt::format("{}@{} ({:.4g}, T={:.3g})", bif_type_short((LocalBifType)stypes[i]), i, p_vals[i], T_vals[i]);
                    }
                }
                free(p_vals);
                free(T_vals);
                free(stypes);
            }
            if (bifs.empty()) {
                bifs = "-";
            }
            fmt::println("{:<10s} | {:<12s} | {:>6d} | {:>25s} | {:<16s} | {}", bn, "Limit Cycle", (int)cnt_s, prange, parent_str, bifs);
        }

        std::vector<LocalBifEntry> bifs = listBifurcations(filepath);
        if (!bifs.empty()) {
            fmt::println("\nDetected Bifurcations:");
            for (const auto &b : bifs) {
                if (b.stype == LocalBifType::hopf) {
                    const char *crit = (b.l1 < 0.0) ? "supercritical" : ((b.l1 > 0.0) ? "subcritical" : "degenerate");
                    fmt::println("  {:<8s} [{:>3d}]  {:<22s}  {} = {: .6e}  omega = {:.5f}  T0 = {:.5f}  l1 = {: .4e} ({})", b.branch_name, b.index, bif_type_name(b.stype), meta.parameter_name, b.param_val, b.omega, (b.omega > 0.0 ? 2.0 * M_PI / b.omega : 0.0), b.l1, crit);
                }
                else if (b.is_limit_cycle) {
                    fmt::println("  {:<8s} [{:>3d}]  {:<22s}  {} = {: .6e}  T = {:.5f}", b.branch_name, b.index, bif_type_name(b.stype), meta.parameter_name, b.param_val, b.period);
                }
                else {
                    fmt::println("  {:<8s} [{:>3d}]  {:<22s}  {} = {: .6e}", b.branch_name, b.index, bif_type_name(b.stype), meta.parameter_name, b.param_val);
                }
            }
        }
    }
} // namespace TWIST::Local
