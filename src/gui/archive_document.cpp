#include "gui/archive_document.h"
#include "GL/gl.h"
#include "fmt/core.h"
#include "modulating/radau_dg.h"
#include "serialize.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace TWIST::Gui
{
    namespace
    {
        template <typename T>
        bool read_1d_dataset(const H5::Group &grp, const char *name, std::vector<T> &out)
        {
            if (!grp.nameExists(name)) {
                return false;
            }
            H5::DataSet ds = grp.openDataSet(name);
            H5::DataSpace sp = ds.getSpace();
            const int ndims = sp.getSimpleExtentNdims();
            if (ndims != 1) {
                return false;
            }
            hsize_t dim = 0;
            sp.getSimpleExtentDims(&dim);
            out.resize((size_t)dim);
            if (dim > 0) {
                ds.read(out.data(), get_h5_type<T>());
            }
            return true;
        }

        std::string canonical_or_lex(const std::string &path)
        {
            std::error_code ec;
            auto p = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
            return ec ? path : p.string();
        }

        /// @brief Compute 1D Lagrange interpolation weights w_out[0..n-1] at theta on nodes[0..n-1].
        void lagrange_weights_1d(const double *nodes, size_t n, double theta, double *w_out)
        {
            for (size_t l = 0; l < n; l++) {
                double prod = 1.0;
                const double nl = nodes[l];
                for (size_t q = 0; q < n; q++) {
                    if (q != l) {
                        prod *= (theta - nodes[q]) / (nl - nodes[q]);
                    }
                }
                w_out[l] = prod;
            }
        }

        /// @brief Evaluate all `st` temporal stages of one spatial element for state component `comp`
        ///        at monotonically non-decreasing `xi_eval[0..nx-1]` in [0, 1].
        ///        Writes row-major `out[s * nx + ix]`.
        void eval_spatial_element_stages(const HopfTemporalElement &el, size_t st, size_t nstages, size_t node, size_t comp, const double *gl_nodes, const double *xi_eval, size_t nx, double *out)
        {
            const size_t nsub = el.t.size() - 1;
            const size_t n_basis = nstages + 1;
            const size_t npts = el.npts;
            const double *t_el = el.t.data();
            const double *h_el = el.h.data();
            const double *ys_all = el.y_stages.data();
            double w_gl[18];

            size_t sub_idx = 0;
            for (size_t ix = 0; ix < nx; ix++) {
                const double xi = xi_eval[ix];
                if (xi >= 1.0 - 1e-15) {
                    const size_t last_p = npts - 1;
                    for (size_t s = 0; s < st; s++) {
                        out[s * nx + ix] = ys_all[(s * npts + last_p) * node + comp];
                    }
                    continue;
                }
                // Two-pointer sweep over adaptive spatial subintervals
                while (sub_idx + 1 < nsub && t_el[sub_idx + 1] <= xi) {
                    sub_idx++;
                }
                const double h_sub = h_el[sub_idx];
                const double theta = (h_sub > 0.0) ? ((xi - t_el[sub_idx]) / h_sub) : 0.0;
                lagrange_weights_1d(gl_nodes, n_basis, theta, w_gl);
                const size_t base_p = sub_idx * n_basis;
                for (size_t s = 0; s < st; s++) {
                    const double *ys = &ys_all[(s * npts + base_p) * node + comp];
                    double acc = 0.0;
                    for (size_t b = 0; b < n_basis; b++) {
                        acc += w_gl[b] * ys[b * node];
                    }
                    out[s * nx + ix] = acc;
                }
            }
        }

        /// @brief Evaluate a single temporal stage `stage_idx` of one spatial element for state component `comp`
        ///        at monotonically non-decreasing `xi_eval[0..nx-1]` in [0, 1].
        void eval_spatial_element_single_stage(const HopfTemporalElement &el, size_t stage_idx, size_t nstages, size_t node, size_t comp, const double *gl_nodes, const double *xi_eval, size_t nx, double *out)
        {
            const size_t nsub = el.t.size() - 1;
            const size_t n_basis = nstages + 1;
            const size_t npts = el.npts;
            const double *t_el = el.t.data();
            const double *h_el = el.h.data();
            const double *ys_stage = &el.y_stages[stage_idx * npts * node + comp];
            double w_gl[18];

            size_t sub_idx = 0;
            for (size_t ix = 0; ix < nx; ix++) {
                const double xi = xi_eval[ix];
                if (xi >= 1.0 - 1e-15) {
                    out[ix] = ys_stage[(npts - 1) * node];
                    continue;
                }
                while (sub_idx + 1 < nsub && t_el[sub_idx + 1] <= xi) {
                    sub_idx++;
                }
                const double h_sub = h_el[sub_idx];
                const double theta = (h_sub > 0.0) ? ((xi - t_el[sub_idx]) / h_sub) : 0.0;
                lagrange_weights_1d(gl_nodes, n_basis, theta, w_gl);
                const double *ys = &ys_stage[(sub_idx * n_basis) * node];
                double acc = 0.0;
                for (size_t b = 0; b < n_basis; b++) {
                    acc += w_gl[b] * ys[b * node];
                }
                out[ix] = acc;
            }
        }

        /// @brief Load serialized Radau IIA / Gauss-Legendre space-time elements for a modulating wave solution.
        bool read_hopf_spacetime_elements(H5::Group &g, const BranchInfo &binfo, size_t node, HopfSpaceTimeData &out)
        {
            out = HopfSpaceTimeData{};
            const size_t nstages = binfo.nstages;
            const size_t st = (binfo.ncol_time > 0) ? binfo.ncol_time : 3;
            if (node == 0 || nstages < 1 || nstages >= GL_methods.size() || st < 2 || st > Modulating::MAX_RADAU_STAGES) {
                return false;
            }

            H5::Group elems;
            if (g.nameExists("solver")) {
                H5::Group sg = g.openGroup("solver");
                if (!sg.nameExists("elements")) {
                    return false;
                }
                elems = sg.openGroup("elements");
            }
            else if (g.nameExists("elements")) {
                elems = g.openGroup("elements");
            }
            else {
                return false;
            }

            size_t nt = 0;
            if (g.attrExists("nt")) {
                read_attr<size_t>(g, "nt", nt);
            }
            else if (g.nameExists("nt")) {
                deserialize(g, "nt", nt);
            }
            if (nt == 0 || !read_1d_dataset<double>(g, "tau", out.tau) || out.tau.size() != nt + 1) {
                return false;
            }

            out.nt = nt;
            out.nstages = nstages;
            out.ncol_time = st;
            out.node = node;
            out.elements.resize(nt);
            const size_t n_basis = nstages + 1;

            for (size_t e = 0; e < nt; e++) {
                const std::string ename = fmt::format("{}", e);
                if (!elems.nameExists(ename)) {
                    out = HopfSpaceTimeData{};
                    return false;
                }
                H5::Group elg = elems.openGroup(ename);
                HopfTemporalElement &el = out.elements[e];
                if (!read_1d_dataset<double>(elg, "t", el.t) || el.t.size() < 2) {
                    out = HopfSpaceTimeData{};
                    return false;
                }
                const size_t nsub = el.t.size() - 1;
                if (!read_1d_dataset<double>(elg, "h", el.h) || el.h.size() != nsub) {
                    el.h.resize(nsub);
                    for (size_t k = 0; k < nsub; k++) {
                        el.h[k] = el.t[k + 1] - el.t[k];
                    }
                }
                el.npts = nsub * n_basis + 1;
                if (!read_1d_dataset<double>(elg, "y_stages", el.y_stages) || el.y_stages.size() != st * el.npts * node) {
                    out = HopfSpaceTimeData{};
                    return false;
                }
            }

            out.valid = true;
            return true;
        }
    } // namespace

    std::mutex &h5_global_mutex()
    {
        static std::mutex mtx;
        return mtx;
    }

    int ArchiveDocument::findArchiveByPath(const std::string &filepath) const
    {
        const std::string target = canonical_or_lex(filepath);
        for (size_t i = 0; i < m_archives.size(); i++) {
            if (canonical_or_lex(m_archives[i].filepath) == target) {
                return (int)i;
            }
        }
        return -1;
    }

    void ArchiveDocument::invalidateArchiveCache(int archive_id)
    {
        auto it = m_cache.begin();
        while (it != m_cache.end()) {
            if (it->archive_id == archive_id) {
                it = m_cache.erase(it);
            }
            else {
                ++it;
            }
        }
    }

    void ArchiveDocument::rebuildBranchDerivedData(BranchPlotData &br)
    {
        br.segments.clear();
        br.markers.clear();
        br.has_stability = false;

        const int n = (int)br.parameter.size();
        if (n == 0) {
            return;
        }

        auto classify = [&](int idx) -> int {
            if (idx < 0 || idx >= (int)br.n_unstable.size()) {
                return 0;
            }
            const int nu = br.n_unstable[idx];
            if (nu < 0) {
                return 0;
            }
            br.has_stability = true;
            return (nu == 0) ? 1 : 2;
        };

        int seg_start = 0;
        int seg_stab = classify(0);
        for (int i = 1; i < n; i++) {
            const int st = classify(i);
            if (st != seg_stab) {
                // Include overlap point so plotted segments connect cleanly
                br.segments.push_back({ seg_start, i, seg_stab });
                seg_start = i;
                seg_stab = st;
            }
        }
        br.segments.push_back({ seg_start, n - 1, seg_stab });

        for (int i = 0; i < n; i++) {
            const SolutionTypes stype = (i < (int)br.solution_type.size()) ? (SolutionTypes)br.solution_type[i] : SolutionTypes::regular;
            if (stype != SolutionTypes::regular) {
                BifurcationMarker m;
                m.solution_index = i;
                m.type = stype;
                m.parameter = br.parameter[i];
                m.wave_speed = br.wave_speed[i];
                m.norm_l2 = br.norm_l2[i];
                m.domain_length = br.domain_length[i];
                m.amplitude = (i < (int)br.amplitude.size()) ? br.amplitude[i] : 0.0;
                m.period = (i < (int)br.period.size()) ? br.period[i] : 0.0;
                m.parameter2 = (i < (int)br.parameter2.size()) ? br.parameter2[i] : 0.0;
                m.omega = (i < (int)br.omega.size()) ? br.omega[i] : 0.0;
                br.markers.push_back(m);
            }
        }
    }

    bool ArchiveDocument::readBranchSummaryLocked(const H5::H5File &file, const ArchiveInfo &ainfo, const BranchInfo &binfo, BranchPlotData &out)
    {
        out.info = binfo;
        out.parameter.clear();
        out.wave_speed.clear();
        out.domain_length.clear();
        out.norm_l2.clear();
        out.solution_type.clear();
        out.n_unstable.clear();
        out.period.clear();
        out.amplitude.clear();
        out.nt.clear();
        out.parameter2.clear();
        out.omega.clear();

        const size_t nsol = binfo.nsolutions;
        if (nsol == 0) {
            rebuildBranchDerivedData(out);
            return true;
        }

        // Fast path: v2 /branches/<name>/summary datasets
        if (binfo.format == ArchiveFormat::multi_branch_v2) {
            H5::Group bg = open_branch_group(file, binfo);
            if (bg.nameExists("summary")) {
                H5::Group summary = bg.openGroup("summary");
                const bool ok_p = read_1d_dataset<double>(summary, "parameter", out.parameter);
                const bool ok_c = read_1d_dataset<double>(summary, "wave_speed", out.wave_speed);
                if (ok_p && ok_c && out.parameter.size() == nsol && out.wave_speed.size() == nsol) {
                    if (!read_1d_dataset<double>(summary, "domain_length", out.domain_length) || out.domain_length.size() != nsol) {
                        out.domain_length.assign(nsol, ainfo.base_spatial_period);
                    }
                    if (!read_1d_dataset<double>(summary, "norm_l2", out.norm_l2) || out.norm_l2.size() != nsol) {
                        out.norm_l2.assign(nsol, 0.0);
                    }
                    if (!read_1d_dataset<int>(summary, "solution_type", out.solution_type) || out.solution_type.size() != nsol) {
                        out.solution_type.assign(nsol, (int)SolutionTypes::regular);
                    }
                    if (!read_1d_dataset<int>(summary, "n_unstable", out.n_unstable) || out.n_unstable.size() != nsol) {
                        out.n_unstable.assign(nsol, -1);
                    }
                    if (binfo.type == BranchType::modulating) {
                        if (!read_1d_dataset<double>(summary, "period", out.period) || out.period.size() != nsol) {
                            out.period.assign(nsol, 0.0);
                        }
                        if (!read_1d_dataset<double>(summary, "amplitude", out.amplitude) || out.amplitude.size() != nsol) {
                            out.amplitude.assign(nsol, 0.0);
                        }
                        if (!read_1d_dataset<size_t>(summary, "nt", out.nt) || out.nt.size() != nsol) {
                            out.nt.assign(nsol, 0);
                        }
                        out.parameter2.assign(nsol, 0.0);
                        out.omega.assign(nsol, 0.0);
                    }
                    else if (binfo.type == BranchType::bifurcation_2p) {
                        out.period.assign(nsol, 0.0);
                        out.amplitude.assign(nsol, 0.0);
                        out.nt.assign(nsol, 0);
                        if (!read_1d_dataset<double>(summary, "parameter2", out.parameter2) || out.parameter2.size() != nsol) {
                            out.parameter2.assign(nsol, 0.0);
                        }
                        if (!read_1d_dataset<double>(summary, "omega", out.omega) || out.omega.size() != nsol) {
                            out.omega.assign(nsol, 0.0);
                        }
                    }
                    else {
                        out.period.assign(nsol, 0.0);
                        out.amplitude.assign(nsol, 0.0);
                        out.nt.assign(nsol, 0);
                        out.parameter2.assign(nsol, 0.0);
                        out.omega.assign(nsol, 0.0);
                    }
                    rebuildBranchDerivedData(out);
                    return true;
                }
            }
        }

        // Fallback path: v1 archive or v2 branch without summary
        H5::Group sols = open_solutions_group(file, binfo);
        out.parameter.resize(nsol, 0.0);
        out.wave_speed.resize(nsol, 0.0);
        out.domain_length.resize(nsol, ainfo.base_spatial_period);
        out.norm_l2.resize(nsol, 0.0);
        out.solution_type.resize(nsol, (int)SolutionTypes::regular);
        out.n_unstable.resize(nsol, -1);
        out.period.resize(nsol, 0.0);
        out.amplitude.resize(nsol, 0.0);
        out.nt.resize(nsol, 0);
        out.parameter2.resize(nsol, 0.0);
        out.omega.resize(nsol, 0.0);

        const int p_idx = binfo.pmask[1];
        for (size_t i = 0; i < nsol; i++) {
            const std::string key = fmt::format("{}", i);
            if (!sols.nameExists(key)) {
                continue;
            }
            H5::Group g = sols.openGroup(key);
            if (g.nameExists("p")) {
                std::vector<double> pv;
                if (read_1d_dataset<double>(g, "p", pv) && !pv.empty()) {
                    out.wave_speed[i] = pv[0];
                    if (p_idx >= 0 && p_idx < (int)pv.size()) {
                        out.parameter[i] = pv[p_idx];
                    }
                    if (ainfo.base_spatial_period > 0.0) {
                        out.domain_length[i] = ainfo.base_spatial_period * pv.back();
                    }
                }
            }
            if (g.attrExists("norm_l2")) {
                read_attr<double>(g, "norm_l2", out.norm_l2[i]);
            }
            else if (g.nameExists("norm_nv")) {
                deserialize(g, "norm_nv", out.norm_l2[i]);
            }
            else if (g.nameExists("norm_l2")) {
                deserialize(g, "norm_l2", out.norm_l2[i]);
            }

            if (g.attrExists("solution_type_id")) {
                uint64_t sid = 0;
                read_attr<uint64_t>(g, "solution_type_id", sid);
                out.solution_type[i] = (int)sid;
            }
            else if (g.nameExists("stype")) {
                uint64_t sid = 0;
                deserialize(g, "stype", sid);
                out.solution_type[i] = (int)sid;
            }

            if (binfo.type == BranchType::modulating) {
                if (g.attrExists("T")) {
                    read_attr<double>(g, "T", out.period[i]);
                }
                else if (g.nameExists("T")) {
                    deserialize(g, "T", out.period[i]);
                }
                if (g.attrExists("amplitude")) {
                    read_attr<double>(g, "amplitude", out.amplitude[i]);
                }
                else if (g.nameExists("amplitude")) {
                    deserialize(g, "amplitude", out.amplitude[i]);
                }
                if (g.nameExists("floquet")) {
                    H5::Group fg = g.openGroup("floquet");
                    if (fg.attrExists("n_unstable")) {
                        read_attr<int>(fg, "n_unstable", out.n_unstable[i]);
                    }
                    else if (fg.nameExists("n_unstable")) {
                        deserialize(fg, "n_unstable", out.n_unstable[i]);
                    }
                }
            }
            else if (g.nameExists("spectrum")) {
                H5::Group sg = g.openGroup("spectrum");
                if (sg.attrExists("n_unstable")) {
                    read_attr<int>(sg, "n_unstable", out.n_unstable[i]);
                }
                else if (sg.nameExists("alphar") && sg.nameExists("alphai") && sg.nameExists("beta")) {
                    std::vector<double> ar, ai, bt, lr, li;
                    read_1d_dataset<double>(sg, "alphar", ar);
                    read_1d_dataset<double>(sg, "alphai", ai);
                    read_1d_dataset<double>(sg, "beta", bt);
                    int nu = 0;
                    double min_abs = 0.0;
                    compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), lr, li, nu, min_abs);
                    out.n_unstable[i] = nu;
                }
            }
        }

        rebuildBranchDerivedData(out);
        return true;
    }

    bool ArchiveDocument::readArchiveLocked(const std::string &filepath, OpenArchive &out, std::string *err_out)
    {
        try {
            if (!std::filesystem::exists(filepath)) {
                if (err_out) {
                    *err_out = fmt::format("File does not exist: {}", filepath);
                }
                return false;
            }
            H5::H5File file(filepath, H5F_ACC_RDONLY);
            out.filepath = filepath;
            out.display_name = std::filesystem::path(filepath).filename().string();
            out.info = read_archive_info(file);

            std::error_code ec;
            out.last_write_time = std::filesystem::last_write_time(filepath, ec);
            out.last_file_size = std::filesystem::file_size(filepath, ec);

            const auto branch_list = list_branches(file);
            out.branches.clear();
            out.branches.reserve(branch_list.size());
            for (const auto &bi : branch_list) {
                BranchPlotData bd;
                bd.color_index = m_next_color_index++;
                readBranchSummaryLocked(file, out.info, bi, bd);
                out.branches.push_back(std::move(bd));
            }
            file.close();
            return true;
        }
        catch (const H5::Exception &e) {
            if (err_out) {
                *err_out = fmt::format("HDF5 error reading '{}': {}", filepath, e.getDetailMsg());
            }
            return false;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Error reading '{}': {}", filepath, e.what());
            }
            return false;
        }
    }

    int ArchiveDocument::openArchive(const std::string &filepath, std::string *err_out)
    {
        const int existing = findArchiveByPath(filepath);
        if (existing >= 0) {
            reloadArchive(existing, err_out);
            return existing;
        }

        std::lock_guard<std::mutex> lock(h5_global_mutex());
        OpenArchive arc;
        arc.id = m_next_archive_id++;
        if (!readArchiveLocked(filepath, arc, err_out)) {
            return -1;
        }
        m_archives.push_back(std::move(arc));
        return (int)m_archives.size() - 1;
    }

    bool ArchiveDocument::reloadArchive(int archive_index, std::string *err_out)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            return false;
        }

        // Preserve visibility and colors by branch name
        std::vector<std::pair<std::string, std::pair<bool, int>>> prev_style;
        for (const auto &b : m_archives[archive_index].branches) {
            prev_style.push_back({ b.info.name, { b.visible, b.color_index } });
        }

        std::lock_guard<std::mutex> lock(h5_global_mutex());
        OpenArchive fresh;
        fresh.id = m_archives[archive_index].id;
        if (!readArchiveLocked(m_archives[archive_index].filepath, fresh, err_out)) {
            return false;
        }

        for (auto &b : fresh.branches) {
            for (const auto &[name, st] : prev_style) {
                if (b.info.name == name) {
                    b.visible = st.first;
                    b.color_index = st.second;
                    break;
                }
            }
        }

        invalidateArchiveCache(fresh.id);
        m_archives[archive_index] = std::move(fresh);
        return true;
    }

    void ArchiveDocument::closeArchive(int archive_index)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            return;
        }
        invalidateArchiveCache(m_archives[archive_index].id);
        m_archives.erase(m_archives.begin() + archive_index);
    }

    bool ArchiveDocument::deleteBranch(int archive_index, int branch_index, std::string *err_out)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            if (err_out) {
                *err_out = "Invalid archive index";
            }
            return false;
        }
        const auto &arc = m_archives[archive_index];
        if (branch_index < 0 || branch_index >= (int)arc.branches.size()) {
            if (err_out) {
                *err_out = "Invalid branch index";
            }
            return false;
        }
        const std::string filepath = arc.filepath;
        const BranchInfo binfo = arc.branches[branch_index].info;

        try {
            std::lock_guard<std::mutex> lock(h5_global_mutex());
            H5::H5File h5_file(filepath, H5F_ACC_RDWR);
            const ArchiveFormat fmt_ver = detect_archive_format(h5_file);
            if (fmt_ver == ArchiveFormat::multi_branch_v2) {
                if (!h5_file.nameExists("branches") || !h5_file.openGroup("branches").nameExists(binfo.name)) {
                    if (err_out) {
                        *err_out = fmt::format("Branch '{}' not found in '{}'", binfo.name, filepath);
                    }
                    return false;
                }
                h5_file.openGroup("branches").unlink(binfo.name);
                append_v2_history(h5_file, fmt::format("twist-gui: delete branch '{}'", binfo.name));
            }
            else {
                if (binfo.name != "(root)" && h5_file.nameExists("hopf_branches") && h5_file.openGroup("hopf_branches").nameExists(binfo.name)) {
                    h5_file.openGroup("hopf_branches").unlink(binfo.name);
                }
                else {
                    if (err_out) {
                        *err_out = "Cannot delete the root branch of a legacy v1 archive (upgrade to v2 first).";
                    }
                    return false;
                }
            }
            h5_file.flush(H5F_SCOPE_GLOBAL);
            h5_file.close();
        }
        catch (const H5::Exception &e) {
            if (err_out) {
                *err_out = fmt::format("HDF5 error deleting branch '{}': {}", binfo.name, e.getDetailMsg());
            }
            return false;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Error deleting branch '{}': {}", binfo.name, e.what());
            }
            return false;
        }

        return reloadArchive(archive_index, err_out);
    }

    bool ArchiveDocument::deleteSolution(int archive_index, int branch_index, int solution_index, std::string *err_out)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            if (err_out) {
                *err_out = "Invalid archive index";
            }
            return false;
        }
        const auto &arc = m_archives[archive_index];
        if (branch_index < 0 || branch_index >= (int)arc.branches.size()) {
            if (err_out) {
                *err_out = "Invalid branch index";
            }
            return false;
        }
        const std::string filepath = arc.filepath;
        const BranchInfo binfo = arc.branches[branch_index].info;
        if (solution_index < 0 || (size_t)solution_index >= binfo.nsolutions) {
            if (err_out) {
                *err_out = fmt::format("Solution index {} out of range (0..{})", solution_index, binfo.nsolutions);
            }
            return false;
        }

        try {
            std::lock_guard<std::mutex> lock(h5_global_mutex());
            H5::H5File h5_file(filepath, H5F_ACC_RDWR);
            const ArchiveInfo ainfo = read_archive_info(h5_file);
            const BranchInfo fresh_br = resolve_branch(h5_file, binfo.name);
            if ((size_t)solution_index >= fresh_br.nsolutions) {
                if (err_out) {
                    *err_out = fmt::format("Solution index {} no longer exists in branch '{}'", solution_index, fresh_br.name);
                }
                return false;
            }

            H5::Group sols_grp = open_solutions_group(h5_file, fresh_br);
            sols_grp.unlink(fmt::format("{}", solution_index));

            // Shift subsequent solutions down by 1 so indices remain contiguous 0..N-1
            for (size_t k = (size_t)solution_index + 1; k < fresh_br.nsolutions; k++) {
                sols_grp.move(fmt::format("{}", k), fmt::format("{}", k - 1));
            }

            if (fresh_br.format == ArchiveFormat::multi_branch_v2) {
                H5::Group bg = open_branch_group(h5_file, fresh_br);
                const int cont_idx = (fresh_br.pmask[1] >= 0) ? fresh_br.pmask[1] : ainfo.continuation_param_idx;
                rebuild_branch_summary(bg, cont_idx, ainfo.np);
                append_v2_history(h5_file, fmt::format("twist-gui: delete solution {} from branch '{}'", solution_index, fresh_br.name));
            }

            h5_file.flush(H5F_SCOPE_GLOBAL);
            h5_file.close();
        }
        catch (const H5::Exception &e) {
            if (err_out) {
                *err_out = fmt::format("HDF5 error deleting solution {}: {}", solution_index, e.getDetailMsg());
            }
            return false;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Error deleting solution {}: {}", solution_index, e.what());
            }
            return false;
        }

        return reloadArchive(archive_index, err_out);
    }

    bool ArchiveDocument::reloadModifiedArchives(bool skip_if_h5_busy)
    {
        bool any_reloaded = false;
        std::unique_lock<std::mutex> lock(h5_global_mutex(), std::defer_lock);
        if (skip_if_h5_busy) {
            if (!lock.try_lock()) {
                return false;
            }
        }
        else {
            lock.lock();
        }

        for (size_t i = 0; i < m_archives.size(); i++) {
            std::error_code ec;
            const auto mtime = std::filesystem::last_write_time(m_archives[i].filepath, ec);
            if (ec) {
                continue;
            }
            const auto fsize = std::filesystem::file_size(m_archives[i].filepath, ec);
            if (ec) {
                continue;
            }
            if (mtime != m_archives[i].last_write_time || fsize != m_archives[i].last_file_size) {
                std::vector<std::pair<std::string, std::pair<bool, int>>> prev_style;
                for (const auto &b : m_archives[i].branches) {
                    prev_style.push_back({ b.info.name, { b.visible, b.color_index } });
                }
                OpenArchive fresh;
                fresh.id = m_archives[i].id;
                if (readArchiveLocked(m_archives[i].filepath, fresh, nullptr)) {
                    for (auto &b : fresh.branches) {
                        for (const auto &[name, st] : prev_style) {
                            if (b.info.name == name) {
                                b.visible = st.first;
                                b.color_index = st.second;
                                break;
                            }
                        }
                    }
                    invalidateArchiveCache(fresh.id);
                    m_archives[i] = std::move(fresh);
                    any_reloaded = true;
                }
            }
        }
        return any_reloaded;
    }

    bool ArchiveDocument::readSolutionEntryLocked(const OpenArchive &arc, const BranchPlotData &br, int sol_idx, SolutionCacheEntry &out, std::string *err_out)
    {
        try {
            H5::H5File file(arc.filepath, H5F_ACC_RDONLY);
            H5::Group sols = open_solutions_group(file, br.info);
            const std::string key = fmt::format("{}", sol_idx);
            if (!sols.nameExists(key)) {
                if (err_out) {
                    *err_out = fmt::format("Solution index {} not found in branch '{}'", sol_idx, br.info.name);
                }
                return false;
            }

            H5::Group g = sols.openGroup(key);
            out.archive_id = arc.id;
            out.branch_type = br.info.type;
            out.node = arc.info.node;
            if (sol_idx < (int)br.parameter.size()) {
                out.parameter = br.parameter[sol_idx];
                out.wave_speed = br.wave_speed[sol_idx];
                out.domain_length = br.domain_length[sol_idx];
                out.norm_l2 = br.norm_l2[sol_idx];
                out.solution_type = (SolutionTypes)br.solution_type[sol_idx];
                out.n_unstable = br.n_unstable[sol_idx];
                out.period = (sol_idx < (int)br.period.size()) ? br.period[sol_idx] : 0.0;
                out.amplitude = (sol_idx < (int)br.amplitude.size()) ? br.amplitude[sol_idx] : 0.0;
            }

            read_1d_dataset<double>(g, "p", out.p);
            if (g.attrExists("nnodes")) {
                read_attr<size_t>(g, "nnodes", out.nnodes);
            }
            else if (g.nameExists("nnodes")) {
                deserialize(g, "nnodes", out.nnodes);
            }

            if (br.info.type == BranchType::modulating) {
                // Prefer full serialized Radau IIA / Gauss-Legendre space-time elements for exact high-res rendering
                if (read_hopf_spacetime_elements(g, br.info, out.node, out.spacetime)) {
                    out.has_kymograph = true;
                    // Populate default spatial profile from exact tau = 0 (periodic endpoint of last element)
                    const HopfTemporalElement &el_last = out.spacetime.elements[out.spacetime.nt - 1];
                    const size_t st = out.spacetime.ncol_time;
                    reconstruct_collocation_grid(el_last.t.data(), el_last.t.size(), out.spacetime.nstages, out.domain_length, out.x);
                    out.npts = el_last.npts;
                    const size_t stage_offset = (st - 1) * el_last.npts * out.node;
                    out.u.assign(el_last.y_stages.begin() + (ptrdiff_t)stage_offset, el_last.y_stages.begin() + (ptrdiff_t)(stage_offset + el_last.npts * out.node));
                }
                else if (g.nameExists("kymograph")) {
                    // Fallback: read pre-sampled kymograph [nt+1, nx_kymo, node]
                    H5::DataSet kds = g.openDataSet("kymograph");
                    H5::DataSpace ksp = kds.getSpace();
                    if (ksp.getSimpleExtentNdims() == 3) {
                        hsize_t dims[3] = { 0, 0, 0 };
                        ksp.getSimpleExtentDims(dims);
                        out.kymo_nt = (size_t)dims[0];
                        out.kymo_nx = (size_t)dims[1];
                        out.node = (size_t)dims[2];
                        out.kymo_u.resize(out.kymo_nt * out.kymo_nx * out.node);
                        kds.read(out.kymo_u.data(), H5::PredType::NATIVE_DOUBLE);
                        out.has_kymograph = (out.kymo_nt > 0 && out.kymo_nx > 0);

                        if (!read_1d_dataset<double>(g, "t_kymo", out.kymo_t) || out.kymo_t.size() != out.kymo_nt) {
                            out.kymo_t.resize(out.kymo_nt);
                            for (size_t k = 0; k < out.kymo_nt; k++) {
                                out.kymo_t[k] = (out.kymo_nt > 1) ? (out.period * (double)k / (double)(out.kymo_nt - 1)) : 0.0;
                            }
                        }
                        out.kymo_x.resize(out.kymo_nx);
                        for (size_t j = 0; j < out.kymo_nx; j++) {
                            out.kymo_x[j] = (out.kymo_nx > 1) ? (out.domain_length * (double)j / (double)(out.kymo_nx - 1)) : 0.0;
                        }
                        // Populate default spatial profile from t = 0 slice
                        out.npts = out.kymo_nx;
                        out.x = out.kymo_x;
                        out.u.assign(out.kymo_u.begin(), out.kymo_u.begin() + (ptrdiff_t)(out.kymo_nx * out.node));
                    }
                }
                // Read Floquet multipliers if present
                if (g.nameExists("floquet")) {
                    H5::Group fg = g.openGroup("floquet");
                    if (read_1d_dataset<double>(fg, "mu_real", out.mu_real) && read_1d_dataset<double>(fg, "mu_imag", out.mu_imag)) {
                        out.has_floquet = (!out.mu_real.empty() && out.mu_real.size() == out.mu_imag.size());
                    }
                }
            }
            else {
                // Steady / standing / pulse profile
                if (g.nameExists("x") && g.nameExists("u")) {
                    read_1d_dataset<double>(g, "x", out.x);
                    H5::DataSet uds = g.openDataSet("u");
                    H5::DataSpace usp = uds.getSpace();
                    const int nd = usp.getSimpleExtentNdims();
                    if (nd == 2) {
                        hsize_t dims[2] = { 0, 0 };
                        usp.getSimpleExtentDims(dims);
                        out.npts = (size_t)dims[0];
                        out.node = (size_t)dims[1];
                        out.u.resize(out.npts * out.node);
                        uds.read(out.u.data(), H5::PredType::NATIVE_DOUBLE);
                    }
                }
                else if (g.nameExists("state_curr") && g.nameExists("t")) {
                    // Legacy v1 layout
                    std::vector<double> t_nodes, state;
                    read_1d_dataset<double>(g, "t", t_nodes);
                    read_1d_dataset<double>(g, "state_curr", state);
                    if (!t_nodes.empty() && br.info.nstages > 0 && out.node > 0) {
                        reconstruct_collocation_grid(t_nodes.data(), t_nodes.size(), br.info.nstages, out.domain_length, out.x);
                        out.npts = out.x.size();
                        const size_t total = std::min(state.size(), out.npts * out.node);
                        out.u.assign(state.begin(), state.begin() + (ptrdiff_t)total);
                    }
                }

                // Read complex spectrum if present
                if (g.nameExists("spectrum")) {
                    H5::Group sg = g.openGroup("spectrum");
                    if (sg.nameExists("lambda_real") && sg.nameExists("lambda_imag")) {
                        read_1d_dataset<double>(sg, "lambda_real", out.lambda_real);
                        read_1d_dataset<double>(sg, "lambda_imag", out.lambda_imag);
                        out.has_spectrum = (!out.lambda_real.empty() && out.lambda_real.size() == out.lambda_imag.size());
                    }
                    else if (sg.nameExists("alphar") && sg.nameExists("alphai") && sg.nameExists("beta")) {
                        std::vector<double> ar, ai, bt;
                        read_1d_dataset<double>(sg, "alphar", ar);
                        read_1d_dataset<double>(sg, "alphai", ai);
                        read_1d_dataset<double>(sg, "beta", bt);
                        int nu = 0;
                        double min_abs = 0.0;
                        compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), out.lambda_real, out.lambda_imag, nu, min_abs);
                        out.has_spectrum = !out.lambda_real.empty();
                    }
                }
            }

            file.close();
            return true;
        }
        catch (const H5::Exception &e) {
            if (err_out) {
                *err_out = fmt::format("HDF5 error loading solution {}: {}", sol_idx, e.getDetailMsg());
            }
            return false;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Error loading solution {}: {}", sol_idx, e.what());
            }
            return false;
        }
    }

    const SolutionCacheEntry *ArchiveDocument::loadSolution(int archive_index, int branch_index, int solution_index, std::string *err_out)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            return nullptr;
        }
        const OpenArchive &arc = m_archives[archive_index];
        if (branch_index < 0 || branch_index >= (int)arc.branches.size()) {
            return nullptr;
        }
        const BranchPlotData &br = arc.branches[branch_index];
        if (solution_index < 0 || solution_index >= (int)br.info.nsolutions) {
            return nullptr;
        }

        // Check LRU cache
        for (auto it = m_cache.begin(); it != m_cache.end(); ++it) {
            if (it->archive_id == arc.id && it->branch_index == branch_index && it->solution_index == solution_index) {
                if (it != m_cache.begin()) {
                    SolutionCacheEntry entry = std::move(*it);
                    m_cache.erase(it);
                    m_cache.push_front(std::move(entry));
                }
                return &m_cache.front();
            }
        }

        SolutionCacheEntry entry;
        entry.archive_id = arc.id;
        entry.branch_index = branch_index;
        entry.solution_index = solution_index;

        {
            std::lock_guard<std::mutex> lock(h5_global_mutex());
            if (!readSolutionEntryLocked(arc, br, solution_index, entry, err_out)) {
                return nullptr;
            }
        }

        m_cache.push_front(std::move(entry));
        if (m_cache.size() > kMaxCacheEntries) {
            m_cache.pop_back();
        }
        return &m_cache.front();
    }

    bool ArchiveDocument::ensureSpeedExtrema(int archive_index, int branch_index, std::string *err_out)
    {
        if (archive_index < 0 || archive_index >= (int)m_archives.size()) {
            return false;
        }
        OpenArchive &arc = m_archives[archive_index];
        if (branch_index < 0 || branch_index >= (int)arc.branches.size()) {
            return false;
        }
        BranchPlotData &br = arc.branches[branch_index];
        if (br.info.type != BranchType::modulating) {
            return false;
        }
        const size_t nsol = br.info.nsolutions;
        if (br.has_speed_extrema && br.wave_speed_min.size() == nsol && br.wave_speed_max.size() == nsol) {
            return true;
        }

        br.wave_speed_min = br.wave_speed;
        br.wave_speed_max = br.wave_speed;
        if (nsol == 0) {
            br.has_speed_extrema = true;
            return true;
        }

        // Determine physical (non-derivative) state indices matching _visualize.py
        const size_t node = arc.info.node;
        std::vector<int> diff_idx;
        diff_idx.reserve(arc.info.diffusion.size());
        for (const auto &[idx, _] : arc.info.diffusion) {
            diff_idx.push_back(idx);
        }
        std::sort(diff_idx.begin(), diff_idx.end());
        std::vector<bool> is_phys(node, true);
        for (size_t i = 0; i < diff_idx.size(); i++) {
            const int aux_i = diff_idx[i] + 1 + (int)i;
            if (aux_i >= 0 && (size_t)aux_i < node) {
                is_phys[(size_t)aux_i] = false;
            }
        }
        std::vector<size_t> phys_idx;
        for (size_t d = 0; d < node; d++) {
            if (is_phys[d]) {
                phys_idx.push_back(d);
            }
        }
        if (phys_idx.empty()) {
            br.has_speed_extrema = true;
            return true;
        }

        try {
            std::lock_guard<std::mutex> lock(h5_global_mutex());
            H5::H5File file(arc.filepath, H5F_ACC_RDONLY);
            H5::Group sols = open_solutions_group(file, br.info);

            std::vector<double> kymo;
            std::vector<double> tau_k;
            for (size_t k = 0; k < nsol; k++) {
                const double c_mean = br.wave_speed[k];
                const double T_val = (k < br.period.size()) ? br.period[k] : 0.0;
                const double L = (k < br.domain_length.size()) ? br.domain_length[k] : arc.info.base_spatial_period;
                if (T_val <= 0.0) {
                    br.wave_speed_min[k] = c_mean;
                    br.wave_speed_max[k] = c_mean;
                    continue;
                }

                const std::string key = fmt::format("{}", k);
                if (!sols.nameExists(key)) {
                    continue;
                }
                H5::Group g = sols.openGroup(key);
                if (!g.nameExists("kymograph")) {
                    continue;
                }
                H5::DataSet kds = g.openDataSet("kymograph");
                H5::DataSpace ksp = kds.getSpace();
                if (ksp.getSimpleExtentNdims() != 3) {
                    continue;
                }
                hsize_t dims[3] = { 0, 0, 0 };
                ksp.getSimpleExtentDims(dims);
                const size_t nt_full = (size_t)dims[0];
                const size_t nx_full = (size_t)dims[1];
                const size_t n_comp = (size_t)dims[2];
                if (nt_full < 3 || nx_full < 3 || n_comp == 0) {
                    continue;
                }

                kymo.resize(nt_full * nx_full * n_comp);
                kds.read(kymo.data(), H5::PredType::NATIVE_DOUBLE);

                const size_t nt_k = nt_full - 1;
                const size_t nx_k = nx_full - 1;
                const bool has_tau = read_1d_dataset<double>(g, "tau", tau_k) && (tau_k.size() == nt_k + 1);

                double c_lo = std::numeric_limits<double>::infinity();
                double c_hi = -std::numeric_limits<double>::infinity();

                for (size_t it = 0; it < nt_k; it++) {
                    const size_t it_prev = (it + nt_k - 1) % nt_k;
                    const size_t it_next = (it + 1) % nt_k;
                    double inv_dt = (double)nt_k * 0.5;
                    if (has_tau) {
                        const double dt_fwd = tau_k[it + 1] - tau_k[it];
                        const double dt_bwd = tau_k[it_prev + 1] - tau_k[it_prev];
                        const double dt_sum = dt_fwd + dt_bwd;
                        if (dt_sum > 1e-15) {
                            inv_dt = 1.0 / dt_sum;
                        }
                    }

                    double num = 0.0;
                    double den = 0.0;
                    const double scale_x = 0.5 * (double)nx_k;
                    for (size_t ix = 0; ix < nx_k; ix++) {
                        const size_t ix_prev = (ix + nx_k - 1) % nx_k;
                        const size_t ix_next = (ix + 1) % nx_k;
                        const size_t base_cur = (it * nx_full + ix) * n_comp;
                        const size_t base_xp = (it * nx_full + ix_prev) * n_comp;
                        const size_t base_xn = (it * nx_full + ix_next) * n_comp;
                        const size_t base_tp = (it_prev * nx_full + ix) * n_comp;
                        const size_t base_tn = (it_next * nx_full + ix) * n_comp;
                        (void)base_cur;

                        for (size_t d : phys_idx) {
                            if (d >= n_comp) {
                                continue;
                            }
                            const double du_dxi = (kymo[base_xn + d] - kymo[base_xp + d]) * scale_x;
                            const double du_dtau = (kymo[base_tn + d] - kymo[base_tp + d]) * inv_dt;
                            num += du_dtau * du_dxi;
                            den += du_dxi * du_dxi;
                        }
                    }

                    const double c_inst = (den > 1e-30) ? (c_mean + (L / T_val) * (num / den)) : c_mean;
                    if (std::isfinite(c_inst)) {
                        c_lo = std::min(c_lo, c_inst);
                        c_hi = std::max(c_hi, c_inst);
                    }
                }

                if (std::isfinite(c_lo) && std::isfinite(c_hi)) {
                    br.wave_speed_min[k] = c_lo;
                    br.wave_speed_max[k] = c_hi;
                }
            }
            file.close();
            br.has_speed_extrema = true;
            return true;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Failed to compute speed extrema: {}", e.what());
            }
            return false;
        }
    }

    bool ArchiveDocument::loadSimulationFile(const std::string &filepath, SimulationData &out, std::string *err_out)
    {
        try {
            std::lock_guard<std::mutex> lock(h5_global_mutex());
            H5::H5File file(filepath, H5F_ACC_RDONLY);
            H5::Group root = file.openGroup("/");
            if (!read_1d_dataset<double>(root, "x", out.x) || !read_1d_dataset<double>(root, "t", out.t) || !root.nameExists("Y")) {
                if (err_out) {
                    *err_out = fmt::format("'{}' is not a valid simulation HDF5 file (missing x, t, or Y)", filepath);
                }
                return false;
            }
            H5::DataSet yds = root.openDataSet("Y");
            H5::DataSpace ysp = yds.getSpace();
            if (ysp.getSimpleExtentNdims() != 3) {
                if (err_out) {
                    *err_out = "Simulation dataset 'Y' must be 3D (nt, nx, n_ode)";
                }
                return false;
            }
            hsize_t dims[3] = { 0, 0, 0 };
            ysp.getSimpleExtentDims(dims);
            out.nt = (size_t)dims[0];
            out.nx = (size_t)dims[1];
            out.n_ode = (size_t)dims[2];
            out.y.resize(out.nt * out.nx * out.n_ode);
            yds.read(out.y.data(), H5::PredType::NATIVE_DOUBLE);
            out.valid = (out.nt > 0 && out.nx > 0 && out.n_ode > 0);
            out.label = std::filesystem::path(filepath).filename().string();
            file.close();
            return out.valid;
        }
        catch (const std::exception &e) {
            if (err_out) {
                *err_out = fmt::format("Failed to load simulation '{}': {}", filepath, e.what());
            }
            return false;
        }
    }

    void ArchiveDocument::extractProfileSeries(const SolutionCacheEntry &sol, const ArchiveInfo &info, int state_idx, ProfileXAxis x_mode, bool apply_transforms, std::vector<double> &x_out, std::vector<double> &y_out)
    {
        x_out.clear();
        y_out.clear();
        if (sol.npts == 0 || sol.node == 0 || state_idx < 0 || state_idx >= (int)sol.node) {
            return;
        }

        double shift = 0.0;
        double scale = 1.0;
        if (apply_transforms) {
            for (const auto &tr : info.transforms) {
                if (tr.state_index == state_idx) {
                    shift = tr.shift;
                    scale = tr.scale;
                    break;
                }
            }
        }

        const double L = (sol.domain_length > 0.0) ? sol.domain_length : 1.0;
        x_out.resize(sol.npts);
        y_out.resize(sol.npts);
        for (size_t i = 0; i < sol.npts; i++) {
            const double x_phys = (i < sol.x.size()) ? sol.x[i] : (L * (double)i / (double)std::max<size_t>(1, sol.npts - 1));
            switch (x_mode) {
            case ProfileXAxis::normalized_0_1:
                x_out[i] = x_phys / L;
                break;
            case ProfileXAxis::physical_0_L:
                x_out[i] = x_phys;
                break;
            case ProfileXAxis::centered_half_L:
                x_out[i] = x_phys - 0.5 * L;
                break;
            }
            const double val = sol.u[i * sol.node + (size_t)state_idx];
            y_out[i] = apply_transforms ? (val * scale - shift) : val;
        }
    }

    bool ArchiveDocument::reconstructModulatingKymograph(const SolutionCacheEntry &sol, int state_idx, size_t nt_kymo, size_t nx_kymo, std::vector<double> &kymo_out)
    {
        const HopfSpaceTimeData &st_data = sol.spacetime;
        if (!st_data.valid || nt_kymo == 0 || nx_kymo == 0 || state_idx < 0 || state_idx >= (int)st_data.node) {
            return false;
        }

        const size_t nt = st_data.nt;
        const size_t st = st_data.ncol_time;
        const size_t nstages = st_data.nstages;
        const size_t node = st_data.node;
        const size_t comp = (size_t)state_idx;

        const double *gl_c = std::get<3>(GL_methods[nstages]);
        double gl_nodes[18];
        gl_nodes[0] = 0.0;
        for (size_t j = 0; j < nstages; j++) {
            gl_nodes[j + 1] = gl_c[j];
        }

        // Uniform spatial evaluation grid xi in [0, 1]
        std::vector<double> xi_eval(nx_kymo);
        for (size_t ix = 0; ix < nx_kymo; ix++) {
            xi_eval[ix] = (nx_kymo > 1) ? ((double)ix / (double)(nx_kymo - 1)) : 0.0;
        }

        // Evaluate each temporal element's st stages onto xi_eval: flat Y_grid[(e * st + s) * nx_kymo + ix]
        std::vector<double> y_grid(nt * st * nx_kymo);
        for (size_t e = 0; e < nt; e++) {
            eval_spatial_element_stages(st_data.elements[e], st, nstages, node, comp, gl_nodes, xi_eval.data(), nx_kymo, &y_grid[e * st * nx_kymo]);
        }

        // Evaluate exact Radau IIA temporal polynomial onto uniform tau in [0, 1]
        kymo_out.resize(nt_kymo * nx_kymo);
        const double *tau = st_data.tau.data();
        double wt[Modulating::MAX_RADAU_STAGES + 1];

        size_t el_idx = 0;
        for (size_t it = 0; it < nt_kymo; it++) {
            const double tau_val = (nt_kymo > 1) ? ((double)it / (double)(nt_kymo - 1)) : 0.0;
            while (el_idx + 1 < nt && tau[el_idx + 1] <= tau_val) {
                el_idx++;
            }
            const double dtau = tau[el_idx + 1] - tau[el_idx];
            const double theta_t = (dtau > 0.0) ? ((tau_val - tau[el_idx]) / dtau) : 0.0;
            Modulating::radau_dense_weights(st, theta_t, wt);

            const size_t prev_idx = (el_idx + nt - 1) % nt;
            const double *y_left = &y_grid[(prev_idx * st + (st - 1)) * nx_kymo];
            double *row = &kymo_out[it * nx_kymo];

            const double w0 = wt[0];
            for (size_t ix = 0; ix < nx_kymo; ix++) {
                row[ix] = w0 * y_left[ix];
            }
            for (size_t s = 0; s < st; s++) {
                const double ws = wt[s + 1];
                const double *ys = &y_grid[(el_idx * st + s) * nx_kymo];
                for (size_t ix = 0; ix < nx_kymo; ix++) {
                    row[ix] += ws * ys[ix];
                }
            }
        }
        return true;
    }

    bool ArchiveDocument::sampleModulatingProfileExact(const SolutionCacheEntry &sol, int state_idx, double tau_val, ProfileXAxis x_mode, double shift, double scale, bool apply_transforms, std::vector<double> &x_out, std::vector<double> &y_out)
    {
        x_out.clear();
        y_out.clear();
        if (state_idx < 0 || state_idx >= (int)sol.node) {
            return false;
        }

        const double L = (sol.domain_length > 0.0) ? sol.domain_length : 1.0;
        const double tau_clamped = std::clamp(tau_val, 0.0, 1.0);
        const size_t comp = (size_t)state_idx;

        if (sol.spacetime.valid) {
            const HopfSpaceTimeData &st_data = sol.spacetime;
            const size_t nt = st_data.nt;
            const size_t st = st_data.ncol_time;
            const size_t nstages = st_data.nstages;
            const size_t node = st_data.node;
            const double *tau = st_data.tau.data();

            size_t el_idx = 0;
            while (el_idx + 1 < nt && tau[el_idx + 1] <= tau_clamped) {
                el_idx++;
            }
            const double dtau = tau[el_idx + 1] - tau[el_idx];
            const double theta_t = (dtau > 0.0) ? ((tau_clamped - tau[el_idx]) / dtau) : 0.0;

            double wt[Modulating::MAX_RADAU_STAGES + 1];
            Modulating::radau_dense_weights(st, theta_t, wt);

            const HopfTemporalElement &el = st_data.elements[el_idx];
            const size_t npts = el.npts;
            const size_t nsub = el.t.size() - 1;
            const double *gl_c = std::get<3>(GL_methods[nstages]);

            // Build native adaptive GL collocation nodes xi_el in [0, 1]
            std::vector<double> xi_el(npts);
            size_t pos = 0;
            for (size_t k = 0; k < nsub; k++) {
                const double tk = el.t[k];
                const double hk = el.h[k];
                xi_el[pos++] = tk;
                for (size_t j = 0; j < nstages; j++) {
                    xi_el[pos++] = tk + hk * gl_c[j];
                }
            }
            xi_el[pos] = el.t[nsub];

            const HopfTemporalElement &el_prev = st_data.elements[(el_idx + nt - 1) % nt];
            const bool same_mesh = (el_prev.t.size() == el.t.size()) && (memcmp(el_prev.t.data(), el.t.data(), el.t.size() * sizeof(double)) == 0);

            y_out.resize(npts);
            if (same_mesh) {
                const double *ys_prev = &el_prev.y_stages[(st - 1) * npts * node + comp];
                const double w0 = wt[0];
                for (size_t i = 0; i < npts; i++) {
                    y_out[i] = w0 * ys_prev[i * node];
                }
            }
            else {
                double gl_nodes[18];
                gl_nodes[0] = 0.0;
                for (size_t j = 0; j < nstages; j++) {
                    gl_nodes[j + 1] = gl_c[j];
                }
                eval_spatial_element_single_stage(el_prev, st - 1, nstages, node, comp, gl_nodes, xi_el.data(), npts, y_out.data());
                const double w0 = wt[0];
                for (size_t i = 0; i < npts; i++) {
                    y_out[i] *= w0;
                }
            }

            for (size_t s = 0; s < st; s++) {
                const double ws = wt[s + 1];
                const double *ys = &el.y_stages[s * npts * node + comp];
                for (size_t i = 0; i < npts; i++) {
                    y_out[i] += ws * ys[i * node];
                }
            }

            x_out.resize(npts);
            for (size_t i = 0; i < npts; i++) {
                switch (x_mode) {
                case ProfileXAxis::normalized_0_1:
                    x_out[i] = xi_el[i];
                    break;
                case ProfileXAxis::physical_0_L:
                    x_out[i] = xi_el[i] * L;
                    break;
                case ProfileXAxis::centered_half_L:
                    x_out[i] = (xi_el[i] - 0.5) * L;
                    break;
                }
                if (apply_transforms) {
                    y_out[i] = y_out[i] * scale - shift;
                }
            }
            return true;
        }

        // Fallback when serialized elements are absent: linear interpolation in stored kymograph
        if (!sol.has_kymograph || sol.kymo_nt == 0 || sol.kymo_nx == 0) {
            return false;
        }
        const size_t nt = sol.kymo_nt;
        const size_t nx = sol.kymo_nx;
        const double t_period = (sol.period > 0.0) ? sol.period : 1.0;
        const double t_target = tau_clamped * t_period;

        size_t idx_lo = 0;
        size_t idx_hi = 0;
        double alpha = 0.0;
        if (nt > 1) {
            if (sol.kymo_t.size() == nt && sol.kymo_t.back() > sol.kymo_t.front()) {
                while (idx_hi + 1 < nt && sol.kymo_t[idx_hi] < t_target) {
                    idx_hi++;
                }
                idx_lo = (idx_hi > 0) ? (idx_hi - 1) : 0;
                const double dt = sol.kymo_t[idx_hi] - sol.kymo_t[idx_lo];
                alpha = (dt > 0.0) ? std::clamp((t_target - sol.kymo_t[idx_lo]) / dt, 0.0, 1.0) : 0.0;
            }
            else {
                const double fidx = tau_clamped * (double)(nt - 1);
                idx_lo = (size_t)std::floor(fidx);
                idx_hi = std::min(idx_lo + 1, nt - 1);
                alpha = fidx - (double)idx_lo;
            }
        }

        x_out.resize(nx);
        y_out.resize(nx);
        for (size_t ix = 0; ix < nx; ix++) {
            const double xi = (nx > 1) ? ((double)ix / (double)(nx - 1)) : 0.0;
            switch (x_mode) {
            case ProfileXAxis::normalized_0_1:
                x_out[ix] = xi;
                break;
            case ProfileXAxis::physical_0_L:
                x_out[ix] = xi * L;
                break;
            case ProfileXAxis::centered_half_L:
                x_out[ix] = (xi - 0.5) * L;
                break;
            }
            const double v0 = sol.kymo_u[(idx_lo * nx + ix) * sol.node + comp];
            const double v1 = sol.kymo_u[(idx_hi * nx + ix) * sol.node + comp];
            double val = (1.0 - alpha) * v0 + alpha * v1;
            if (apply_transforms) {
                val = val * scale - shift;
            }
            y_out[ix] = val;
        }
        return true;
    }
} // namespace TWIST::Gui
