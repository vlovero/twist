#include "h5_archive.h"
#include "GL/gl.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "cli/model_generation.h"
#include "fmt/core.h"
#include "magic_enum.hpp"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace TWIST
{
    namespace
    {
        herr_t collect_subgroup_names_cb(hid_t, const char *name, const H5L_info_t *, void *op_data)
        {
            if (name && name[0] != '\0') {
                ((std::vector<std::string> *)op_data)->emplace_back(name);
            }
            return 0;
        }

        std::vector<std::string> list_group_children(const H5::Group &grp)
        {
            std::vector<std::string> names;
            H5Literate(grp.getId(), H5_INDEX_NAME, H5_ITER_INC, NULL, collect_subgroup_names_cb, &names);
            return names;
        }

        std::string read_v1_char_dataset(const H5::Group &grp, const std::string &name)
        {
            if (!grp.nameExists(name)) {
                return "";
            }
            char *buf = nullptr;
            H5::Group g = grp;
            ::deserialize(g, name, buf);
            std::string res = buf ? std::string(buf) : "";
            free(buf);
            return res;
        }

        std::string infer_param_name_from_index(const std::vector<std::string> &param_names, int idx, size_t np)
        {
            if (idx >= 0 && (size_t)idx < param_names.size()) {
                return param_names[(size_t)idx];
            }
            if (idx == 0) {
                return "c";
            }
            if (np > 1 && idx == (int)(np - 1)) {
                return "sps";
            }
            return fmt::format("param{}", idx);
        }

        void populate_default_state_names(size_t node, const diffusion_t &diffusion, std::vector<std::string> &ode_names, std::vector<std::string> &state_names, std::vector<int> &ode_indices)
        {
            const size_t n_ode = (node >= diffusion.size()) ? (node - diffusion.size()) : node;
            if (ode_names.size() != n_ode) {
                ode_names.clear();
                ode_names.reserve(n_ode);
                for (size_t i = 0; i < n_ode; i++) {
                    ode_names.push_back(fmt::format("u{}", i));
                }
            }
            state_names.clear();
            ode_indices.clear();
            state_names.reserve(node);
            ode_indices.reserve(n_ode);
            for (size_t i = 0; i < n_ode; i++) {
                ode_indices.push_back((int)state_names.size());
                state_names.push_back(ode_names[i]);
                for (const auto &[loc, _] : diffusion) {
                    if ((size_t)loc == i) {
                        state_names.push_back(fmt::format("d{}/dxi", ode_names[i]));
                        break;
                    }
                }
            }
        }

        void create_v2_summary_datasets(H5::Group &summary, BranchType btype, size_t np)
        {
            create_extendable_1d<double>(summary, "parameter");
            create_extendable_1d<double>(summary, "wave_speed");
            create_extendable_1d<double>(summary, "domain_length");
            create_extendable_1d<double>(summary, "norm_l2");
            create_extendable_1d<int>(summary, "solution_type");
            create_extendable_1d<int>(summary, "n_unstable");
            if (np > 0) {
                create_extendable_2d<double>(summary, "p", (hsize_t)np);
            }
            if (btype == BranchType::pulse) {
                create_extendable_1d<double>(summary, "eps0");
                create_extendable_1d<double>(summary, "eps1");
            }
            else if (btype == BranchType::modulating) {
                create_extendable_1d<double>(summary, "period");
                create_extendable_1d<double>(summary, "amplitude");
                create_extendable_1d<size_t>(summary, "nt");
            }
            else if (btype == BranchType::bifurcation_2p) {
                create_extendable_1d<double>(summary, "parameter2");
                create_extendable_1d<double>(summary, "omega");
                create_extendable_1d<double>(summary, "g_abs");
            }
        }

        void copy_v1_solution_to_v2(const H5::Group &src_sol, H5::Group &dst_sol, BranchType btype, size_t node, size_t nstages, int cont_param_idx, double full_L0)
        {
            double *p = nullptr;
            size_t np = 0;
            {
                H5::Group s = src_sol;
                ::deserialize(s, "p", p, np);
            }
            ::serialize<double, 1>(dst_sol, "p", p, { (hsize_t)np });

            uint64_t stype_raw = 0;
            if (src_sol.nameExists("stype")) {
                H5::Group s = src_sol;
                ::deserialize(s, "stype", stype_raw);
            }
            const SolutionTypes stype = (SolutionTypes)stype_raw;
            write_attr_str(dst_sol, "solution_type", solution_type_name(stype));
            write_attr<uint64_t>(dst_sol, "solution_type_id", stype_raw);

            const double wave_speed = (np > 0) ? p[0] : 0.0;
            const double param_val = (cont_param_idx >= 0 && (size_t)cont_param_idx < np) ? p[cont_param_idx] : 0.0;
            write_attr<double>(dst_sol, "wave_speed", wave_speed);
            write_attr<double>(dst_sol, "parameter", param_val);

            if (btype == BranchType::modulating) {
                double T = 0.0, amp = 0.0, norm_l2 = 0.0;
                size_t nt = 0;
                H5::Group s = src_sol;
                if (s.nameExists("T")) {
                    ::deserialize(s, "T", T);
                }
                if (s.nameExists("amplitude")) {
                    ::deserialize(s, "amplitude", amp);
                }
                if (s.nameExists("norm_l2")) {
                    ::deserialize(s, "norm_l2", norm_l2);
                }
                if (s.nameExists("nt")) {
                    ::deserialize(s, "nt", nt);
                }
                const double L = (np > 0) ? (full_L0 * p[np - 1]) : full_L0;
                write_attr<double>(dst_sol, "domain_length", L);
                write_attr<double>(dst_sol, "norm_l2", norm_l2);
                write_attr<double>(dst_sol, "T", T);
                write_attr<double>(dst_sol, "amplitude", amp);
                write_attr<size_t>(dst_sol, "nt", nt);

                if (s.nameExists("tau")) {
                    double *tau = nullptr;
                    size_t ntau = 0;
                    ::deserialize(s, "tau", tau, ntau);
                    ::serialize<double, 1>(dst_sol, "tau", tau, { (hsize_t)ntau });
                    std::vector<double> t_kymo(ntau);
                    for (size_t k = 0; k < ntau; k++) {
                        t_kymo[k] = tau[k] * T;
                    }
                    ::serialize<double, 1>(dst_sol, "t_kymo", t_kymo.data(), { (hsize_t)ntau });
                    free(tau);
                }
                if (s.nameExists("kymograph")) {
                    H5::DataSet ds = s.openDataSet("kymograph");
                    H5::DataSpace sp = ds.getSpace();
                    hsize_t dims[3] = { 0, 0, 0 };
                    if (sp.getSimpleExtentNdims() == 3) {
                        sp.getSimpleExtentDims(dims);
                        std::vector<double> x_kymo((size_t)dims[1]);
                        for (size_t j = 0; j < (size_t)dims[1]; j++) {
                            x_kymo[j] = (dims[1] > 1) ? (L * (double)j / (double)(dims[1] - 1)) : 0.0;
                        }
                        ::serialize<double, 1>(dst_sol, "x_kymo", x_kymo.data(), { dims[1] });
                    }
                    H5Ocopy(src_sol.getId(), "kymograph", dst_sol.getId(), "kymograph", H5P_DEFAULT, H5P_DEFAULT);
                }
                if (s.nameExists("floquet")) {
                    H5Ocopy(src_sol.getId(), "floquet", dst_sol.getId(), "floquet", H5P_DEFAULT, H5P_DEFAULT);
                    H5::Group fg = dst_sol.openGroup("floquet");
                    int nu_f = 0;
                    double terr = 0.0;
                    if (fg.nameExists("n_unstable")) {
                        ::deserialize(fg, "n_unstable", nu_f);
                        write_attr<int>(fg, "n_unstable", nu_f);
                    }
                    if (fg.nameExists("trivial_err")) {
                        ::deserialize(fg, "trivial_err", terr);
                        write_attr<double>(fg, "trivial_err", terr);
                    }
                }
                if (s.nameExists("elements")) {
                    H5::Group solver_grp = dst_sol.createGroup("solver");
                    H5Ocopy(src_sol.getId(), "elements", solver_grp.getId(), "elements", H5P_DEFAULT, H5P_DEFAULT);
                }
            }
            else {
                H5::Group s = src_sol;
                size_t nnodes = 0;
                double *t = nullptr, *h = nullptr, *state_curr = nullptr;
                double *state_prev = nullptr, *state_next = nullptr, *nullspacev = nullptr, *ypold = nullptr;
                size_t n_sc = 0, n_sp = 0, n_sn = 0, n_nv = 0, n_yp = 0;

                ::deserialize(s, "nnodes", nnodes);
                ::deserialize(s, "t", t);
                ::deserialize(s, "h", h);
                ::deserialize(s, "state_curr", state_curr, n_sc);
                if (s.nameExists("state_prev")) {
                    ::deserialize(s, "state_prev", state_prev, n_sp);
                }
                if (s.nameExists("state_next")) {
                    ::deserialize(s, "state_next", state_next, n_sn);
                }
                if (s.nameExists("nullspacev")) {
                    ::deserialize(s, "nullspacev", nullspacev, n_nv);
                }
                if (s.nameExists("ypold")) {
                    ::deserialize(s, "ypold", ypold, n_yp);
                }

                double dom_len = (np > 0) ? (full_L0 * p[np - 1]) : full_L0;
                if (s.nameExists("domain_length")) {
                    ::deserialize(s, "domain_length", dom_len);
                }
                double norm_nv = 0.0, norm_wv = 0.0;
                if (s.nameExists("norm_nv")) {
                    ::deserialize(s, "norm_nv", norm_nv);
                }
                if (s.nameExists("norm_wv")) {
                    ::deserialize(s, "norm_wv", norm_wv);
                }

                write_attr<double>(dst_sol, "domain_length", dom_len);
                write_attr<double>(dst_sol, "norm_l2", norm_nv);
                write_attr<double>(dst_sol, "norm_l2_with_deriv", norm_wv);
                write_attr<size_t>(dst_sol, "nnodes", nnodes);

                const size_t npts = (nnodes > 0) ? ((nnodes - 1) * (nstages + 1) + 1) : 0;
                std::vector<double> x_grid;
                reconstruct_collocation_grid(t, nnodes, nstages, dom_len, x_grid);
                ::serialize<double, 1>(dst_sol, "x", x_grid.data(), { (hsize_t)x_grid.size() });
                ::serialize<double, 2>(dst_sol, "u", state_curr, { (hsize_t)npts, (hsize_t)node });

                if (btype == BranchType::pulse) {
                    if (s.nameExists("yhat")) {
                        double *yhat = nullptr;
                        size_t nyhat = 0;
                        ::deserialize(s, "yhat", yhat, nyhat);
                        ::serialize<double, 1>(dst_sol, "yhat", yhat, { (hsize_t)nyhat });
                        free(yhat);
                    }
                    double eps0 = 0.0, eps1 = 0.0;
                    int ns = 0, nu = 0;
                    if (s.nameExists("eps0")) {
                        ::deserialize(s, "eps0", eps0);
                    }
                    if (s.nameExists("eps1")) {
                        ::deserialize(s, "eps1", eps1);
                    }
                    if (s.nameExists("ns")) {
                        ::deserialize(s, "ns", ns);
                    }
                    if (s.nameExists("nu")) {
                        ::deserialize(s, "nu", nu);
                    }
                    write_attr<double>(dst_sol, "eps0", eps0);
                    write_attr<double>(dst_sol, "eps1", eps1);
                    write_attr<int>(dst_sol, "ns", ns);
                    write_attr<int>(dst_sol, "nu", nu);
                }

                if (s.nameExists("spectrum")) {
                    H5::Group sp_src = s.openGroup("spectrum");
                    H5::Group sp_dst = dst_sol.createGroup("spectrum");
                    double *ar = nullptr, *ai = nullptr, *bt = nullptr;
                    size_t n_eig = 0;
                    ::deserialize(sp_src, "alphar", ar, n_eig);
                    ::deserialize(sp_src, "alphai", ai, n_eig);
                    ::deserialize(sp_src, "beta", bt, n_eig);
                    ::serialize<double, 1>(sp_dst, "alphar", ar, { (hsize_t)n_eig });
                    ::serialize<double, 1>(sp_dst, "alphai", ai, { (hsize_t)n_eig });
                    ::serialize<double, 1>(sp_dst, "beta", bt, { (hsize_t)n_eig });

                    std::vector<double> lr, li;
                    int n_unst = 0;
                    double min_abs = 0.0;
                    compute_filtered_shifted_spectrum(ar, ai, bt, n_eig, lr, li, n_unst, min_abs);
                    ::serialize<double, 1>(sp_dst, "lambda_real", lr.data(), { (hsize_t)lr.size() });
                    ::serialize<double, 1>(sp_dst, "lambda_imag", li.data(), { (hsize_t)li.size() });
                    write_attr<int>(sp_dst, "n_unstable", n_unst);
                    write_attr<double>(sp_dst, "min_abs_lambda", min_abs);
                    free(ar);
                    free(ai);
                    free(bt);
                }

                if (s.nameExists("hopf_info")) {
                    H5::Group h_src = s.openGroup("hopf_info");
                    H5::Group h_dst = dst_sol.createGroup("hopf_info");
                    double omega = 0.0;
                    if (h_src.nameExists("omega")) {
                        ::deserialize(h_src, "omega", omega);
                        write_attr<double>(h_dst, "omega", omega);
                        write_attr<double>(h_dst, "period_0", (omega > 0.0) ? (2.0 * M_PI / omega) : 0.0);
                        ::serialize<double>(h_dst, "omega", omega);
                    }
                    if (h_src.nameExists("psi_real")) {
                        H5Ocopy(h_src.getId(), "psi_real", h_dst.getId(), "psi_real", H5P_DEFAULT, H5P_DEFAULT);
                    }
                    if (h_src.nameExists("psi_imag")) {
                        H5Ocopy(h_src.getId(), "psi_imag", h_dst.getId(), "psi_imag", H5P_DEFAULT, H5P_DEFAULT);
                    }
                }

                H5::Group solver_grp = dst_sol.createGroup("solver");
                ::serialize<double, 1>(solver_grp, "t", t, { (hsize_t)nnodes });
                if (nnodes > 1) {
                    ::serialize<double, 1>(solver_grp, "h", h, { (hsize_t)(nnodes - 1) });
                }
                if (state_prev) {
                    ::serialize<double, 1>(solver_grp, "state_prev", state_prev, { (hsize_t)n_sp });
                }
                if (state_next) {
                    ::serialize<double, 1>(solver_grp, "state_next", state_next, { (hsize_t)n_sn });
                }
                if (nullspacev) {
                    ::serialize<double, 1>(solver_grp, "nullspacev", nullspacev, { (hsize_t)n_nv });
                }
                if (ypold) {
                    ::serialize<double, 1>(solver_grp, "ypold", ypold, { (hsize_t)n_yp });
                }

                free(t);
                free(h);
                free(state_curr);
                free(state_prev);
                free(state_next);
                free(nullspacev);
                free(ypold);
            }

            free(p);
        }
    } // namespace

    const char *branch_type_name(BranchType type)
    {
        switch (type) {
        case BranchType::periodic:
            return "periodic";
        case BranchType::standing:
            return "standing";
        case BranchType::pulse:
            return "pulse";
        case BranchType::modulating:
            return "modulating";
        case BranchType::bifurcation_2p:
            return "bifurcation_2p";
        }
        return "periodic";
    }

    BranchType branch_type_from_name(std::string_view name)
    {
        if (name == "standing") {
            return BranchType::standing;
        }
        if (name == "pulse") {
            return BranchType::pulse;
        }
        if (name == "modulating" || name == "hopf") {
            return BranchType::modulating;
        }
        if (name == "bifurcation_2p" || name == "two_param") {
            return BranchType::bifurcation_2p;
        }
        return BranchType::periodic;
    }

    const char *solution_type_name(SolutionTypes stype)
    {
        auto sv = magic_enum::enum_name(stype);
        return sv.empty() ? "regular" : sv.data();
    }

    std::string solution_type_legend()
    {
        return "0:regular,1:saddleNode,2:branchPoint,3:torusPoint,4:foldPeriodic,5:periodDoubling,6:neimarkSacker,7:standingWave,8:cusp,9:bogdanovTakens,10:generalizedHopf,11:zeroHopf,12:doubleHopf,13:foldFlip";
    }

    std::string find_spec_file_from_v1_meta(const H5::Group &meta_group)
    {
        if (!meta_group.nameExists("cmdline")) {
            return "";
        }
        const std::string cmdline_s = read_v1_char_dataset(meta_group, "cmdline");
        const std::string dir_s = read_v1_char_dataset(meta_group, "directory");
        const auto tokens = split(cmdline_s, " ");

        auto try_candidate = [&](std::string_view sv) -> std::string {
            if (sv.empty()) {
                return "";
            }
            std::string cand(sv);
            if (std::filesystem::exists(cand)) {
                return cand;
            }
            if (!dir_s.empty()) {
                std::filesystem::path p = std::filesystem::path(dir_s) / cand;
                if (std::filesystem::exists(p)) {
                    return p.string();
                }
            }
            return "";
        };

        for (const auto &tok : tokens) {
            if (tok.size() >= 5 && tok.substr(tok.size() - 5) == ".json") {
                std::string found = try_candidate(tok);
                if (!found.empty()) {
                    return found;
                }
            }
        }
        if (tokens.size() > 2) {
            return try_candidate(tokens[2]);
        }
        return "";
    }

    ModelMetadata load_model_metadata_from_spec(const std::string &spec_path, const std::string &parameter_set, const std::string &continuation_parameter, const diffusion_t &diffusion, size_t np)
    {
        ModelMetadata meta;
        meta.parameter_set = parameter_set;
        meta.continuation_parameter = continuation_parameter;
        meta.spec_path = spec_path;

        if (spec_path.empty() || !std::filesystem::exists(spec_path)) {
            return meta;
        }

        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        verified_json_load(spec_path, doc, parser);
        meta.name = std::string(get_json_string(doc, "name"));

        const auto system = entry_to_map("system", doc);
        const auto params = entry_to_list<std::string>("params", doc, false);
        const auto transforms = load_transforms(doc);

        meta.ode_state_names.reserve(system.size());
        meta.state_names.reserve(system.size() + diffusion.size());
        meta.ode_state_indices.reserve(system.size());

        size_t ode_i = 0;
        for (const auto &[var_name, _] : system) {
            meta.ode_state_names.push_back(var_name);
            meta.ode_state_indices.push_back((int)meta.state_names.size());
            meta.state_names.push_back(var_name);
            for (const auto &[loc, __] : diffusion) {
                if ((size_t)loc == ode_i) {
                    meta.state_names.push_back(fmt::format("d{}/dxi", var_name));
                    break;
                }
            }
            ode_i++;
        }

        for (const auto &[var_name, shift_scale] : transforms) {
            auto it = std::find(meta.ode_state_names.begin(), meta.ode_state_names.end(), var_name);
            if (it != meta.ode_state_names.end()) {
                StateTransform tr;
                tr.state_index = (int)(it - meta.ode_state_names.begin());
                tr.shift = shift_scale.first;
                tr.scale = shift_scale.second;
                meta.transforms.push_back(tr);
            }
        }

        meta.param_names.reserve(np > 0 ? np : (params.size() + 2));
        meta.param_names.push_back("c");
        for (const auto &pn : params) {
            meta.param_names.push_back(pn);
        }
        meta.param_names.push_back("sps");
        if (np > meta.param_names.size()) {
            meta.param_names.push_back("wave_number");
            while (meta.param_names.size() < np) {
                meta.param_names.push_back(fmt::format("param{}", meta.param_names.size()));
            }
        }
        return meta;
    }

    ModelMetadata complete_model_metadata(const ModelMetadata &meta, const std::string &name, const std::string &parameter_set, const std::string &continuation_parameter, size_t node, size_t np, const diffusion_t &diffusion)
    {
        ModelMetadata out = meta;
        if (out.name.empty()) {
            out.name = name;
        }
        if (out.parameter_set.empty()) {
            out.parameter_set = parameter_set;
        }
        if (out.continuation_parameter.empty()) {
            out.continuation_parameter = continuation_parameter;
        }
        if (out.state_names.size() != node || out.ode_state_indices.size() + diffusion.size() != node) {
            populate_default_state_names(node, diffusion, out.ode_state_names, out.state_names, out.ode_state_indices);
        }
        if (out.param_names.size() != np) {
            out.param_names.clear();
            out.param_names.reserve(np);
            for (size_t i = 0; i < np; i++) {
                if (i == 0) {
                    out.param_names.push_back("c");
                }
                else if (i + 1 == np) {
                    out.param_names.push_back("sps");
                }
                else {
                    out.param_names.push_back(fmt::format("param{}", i));
                }
            }
        }
        return out;
    }

    ArchiveFormat detect_archive_format(const H5::H5File &file)
    {
        H5::Group root = file.openGroup("/");
        if (root.attrExists("format_version")) {
            int ver = 1;
            read_attr<int>(root, "format_version", ver);
            if (ver >= 2) {
                return ArchiveFormat::multi_branch_v2;
            }
        }
        if (file.nameExists("branches") && file.nameExists("model")) {
            return ArchiveFormat::multi_branch_v2;
        }
        return ArchiveFormat::legacy_v1;
    }

    ArchiveInfo read_archive_info(const H5::H5File &file)
    {
        ArchiveInfo info;
        info.format = detect_archive_format(file);

        if (info.format == ArchiveFormat::multi_branch_v2) {
            H5::Group root = file.openGroup("/");
            if (root.attrExists("model")) {
                info.model_name = read_attr_str(root, "model");
            }
            if (root.attrExists("parameter_set")) {
                info.parameter_set = read_attr_str(root, "parameter_set");
            }
            if (root.attrExists("continuation_parameter")) {
                info.continuation_parameter = read_attr_str(root, "continuation_parameter");
            }
            if (root.attrExists("continuation_param_idx")) {
                read_attr<int>(root, "continuation_param_idx", info.continuation_param_idx);
            }
            if (root.attrExists("base_spatial_period")) {
                read_attr<double>(root, "base_spatial_period", info.base_spatial_period);
            }

            if (file.nameExists("meta_data")) {
                H5::Group meta = file.openGroup("meta_data");
                if (meta.attrExists("file_type")) {
                    int ft = 0;
                    read_attr<int>(meta, "file_type", ft);
                    info.file_type = (FileType)ft;
                }
                else if (meta.nameExists("file_type")) {
                    int ft = 0;
                    ::deserialize(meta, "file_type", ft);
                    info.file_type = (FileType)ft;
                }
                if (meta.attrExists("spec_path")) {
                    info.spec_path = read_attr_str(meta, "spec_path");
                }
                if (meta.attrExists("directory")) {
                    info.directory = read_attr_str(meta, "directory");
                }
                if (meta.attrExists("cmdline")) {
                    info.cmdline = read_attr_str(meta, "cmdline");
                }
                if (meta.nameExists("history")) {
                    H5::Group hgrp = meta.openGroup("history");
                    const std::vector<std::string> cmds = read_string_array(hgrp, "cmdline");
                    const std::vector<std::string> dirs = read_string_array(hgrp, "directory");
                    const std::vector<std::string> times = read_string_array(hgrp, "timestamp");
                    info.history.reserve(cmds.size());
                    for (size_t i = 0; i < cmds.size(); i++) {
                        HistoryEntry e;
                        e.cmdline = cmds[i];
                        if (i < dirs.size()) {
                            e.directory = dirs[i];
                        }
                        if (i < times.size()) {
                            e.timestamp = times[i];
                        }
                        info.history.push_back(std::move(e));
                    }
                }
            }

            if (file.nameExists("model")) {
                H5::Group mg = file.openGroup("model");
                if (mg.attrExists("name") && info.model_name.empty()) {
                    info.model_name = read_attr_str(mg, "name");
                }
                if (mg.attrExists("parameter_set") && info.parameter_set.empty()) {
                    info.parameter_set = read_attr_str(mg, "parameter_set");
                }
                if (mg.attrExists("node")) {
                    read_attr<size_t>(mg, "node", info.node);
                }
                if (mg.attrExists("n_ode")) {
                    read_attr<size_t>(mg, "n_ode", info.n_ode);
                }
                if (mg.attrExists("np")) {
                    read_attr<size_t>(mg, "np", info.np);
                }
                if (mg.attrExists("base_spatial_period") && info.base_spatial_period == 0.0) {
                    read_attr<double>(mg, "base_spatial_period", info.base_spatial_period);
                }
                if (mg.attrExists("continuation_param_idx")) {
                    read_attr<int>(mg, "continuation_param_idx", info.continuation_param_idx);
                }
                int ndiff = 0;
                if (mg.attrExists("ndiff")) {
                    read_attr<int>(mg, "ndiff", ndiff);
                }
                if (ndiff > 0 && mg.nameExists("diffusion_indices") && mg.nameExists("diffusion_coeffs")) {
                    int *didx = nullptr;
                    double *dcoef = nullptr;
                    ::deserialize(mg, "diffusion_indices", didx);
                    ::deserialize(mg, "diffusion_coeffs", dcoef);
                    for (int i = 0; i < ndiff; i++) {
                        info.diffusion.emplace_back(didx[i], dcoef[i]);
                    }
                    free(didx);
                    free(dcoef);
                }
                info.state_names = read_string_array(mg, "state_names");
                info.ode_state_names = read_string_array(mg, "ode_state_names");
                info.param_names = read_string_array(mg, "param_names");
                if (mg.nameExists("ode_state_indices")) {
                    int *oidx = nullptr;
                    size_t n_oi = 0;
                    ::deserialize(mg, "ode_state_indices", oidx, n_oi);
                    info.ode_state_indices.assign(oidx, oidx + n_oi);
                    free(oidx);
                }
                if (mg.nameExists("transforms")) {
                    H5::Group tg = mg.openGroup("transforms");
                    int *sidx = nullptr;
                    double *sh = nullptr, *sc = nullptr;
                    size_t n_tr = 0;
                    ::deserialize(tg, "state_indices", sidx, n_tr);
                    ::deserialize(tg, "shifts", sh);
                    ::deserialize(tg, "scales", sc);
                    for (size_t i = 0; i < n_tr; i++) {
                        info.transforms.push_back({ sidx[i], sh[i], sc[i] });
                    }
                    free(sidx);
                    free(sh);
                    free(sc);
                }
            }
            return info;
        }

        // Legacy v1 layout
        if (file.nameExists("meta_data")) {
            H5::Group meta = file.openGroup("meta_data");
            if (meta.nameExists("file_type")) {
                int ft = 0;
                ::deserialize(meta, "file_type", ft);
                info.file_type = (FileType)ft;
            }
            info.directory = read_v1_char_dataset(meta, "directory");
            info.cmdline = read_v1_char_dataset(meta, "cmdline");
            info.spec_path = find_spec_file_from_v1_meta(meta);
        }

        if (file.nameExists("basic_info")) {
            H5::Group basic = file.openGroup("basic_info");
            info.model_name = read_v1_char_dataset(basic, "name");
            if (basic.nameExists("node")) {
                ::deserialize(basic, "node", info.node);
            }
            if (basic.nameExists("np")) {
                ::deserialize(basic, "np", info.np);
            }
            if (basic.nameExists("spatial_period")) {
                double half_L = 0.0;
                ::deserialize(basic, "spatial_period", half_L);
                info.base_spatial_period = 2.0 * half_L;
            }
            if (basic.nameExists("pmask")) {
                int pmask[2] = { 0, 1 };
                ::deserialize(basic, "pmask", pmask);
                info.continuation_param_idx = pmask[1];
            }
            int ndiff = 0;
            if (basic.nameExists("ndiff")) {
                ::deserialize(basic, "ndiff", ndiff);
            }
            if (ndiff > 0 && basic.nameExists("diffusion_indices") && basic.nameExists("diffusion_coeffs")) {
                int *didx = nullptr;
                double *dcoef = nullptr;
                ::deserialize(basic, "diffusion_indices", didx);
                ::deserialize(basic, "diffusion_coeffs", dcoef);
                for (int i = 0; i < ndiff; i++) {
                    info.diffusion.emplace_back(didx[i], dcoef[i]);
                }
                free(didx);
                free(dcoef);
            }
            info.n_ode = (info.node >= info.diffusion.size()) ? (info.node - info.diffusion.size()) : info.node;
        }

        // Enrich v1 metadata from JSON spec if accessible
        if (!info.spec_path.empty() && std::filesystem::exists(info.spec_path)) {
            try {
                ModelMetadata m = load_model_metadata_from_spec(info.spec_path, "", "", info.diffusion, info.np);
                info.state_names = std::move(m.state_names);
                info.ode_state_names = std::move(m.ode_state_names);
                info.ode_state_indices = std::move(m.ode_state_indices);
                info.param_names = std::move(m.param_names);
                info.transforms = std::move(m.transforms);
            }
            catch (...) {
            }
        }
        if (info.state_names.empty() && info.node > 0) {
            populate_default_state_names(info.node, info.diffusion, info.ode_state_names, info.state_names, info.ode_state_indices);
        }
        info.continuation_parameter = infer_param_name_from_index(info.param_names, info.continuation_param_idx, info.np);
        return info;
    }

    std::vector<BranchInfo> list_branches(const H5::H5File &file)
    {
        std::vector<BranchInfo> out;
        const ArchiveFormat fmt_ver = detect_archive_format(file);

        if (fmt_ver == ArchiveFormat::multi_branch_v2) {
            if (!file.nameExists("branches")) {
                return out;
            }
            H5::Group bgrp = file.openGroup("branches");
            std::vector<std::string> bnames = list_group_children(bgrp);
            std::sort(bnames.begin(), bnames.end());

            for (const auto &bn : bnames) {
                H5::Group bg = bgrp.openGroup(bn);
                BranchInfo bi;
                bi.name = bn;
                bi.group_path = fmt::format("branches/{}", bn);
                bi.solutions_group_path = fmt::format("branches/{}/solutions", bn);
                bi.format = ArchiveFormat::multi_branch_v2;

                if (bg.attrExists("branch_type_id")) {
                    int tid = 0;
                    read_attr<int>(bg, "branch_type_id", tid);
                    bi.type = (BranchType)tid;
                }
                else if (bg.attrExists("branch_type")) {
                    bi.type = branch_type_from_name(read_attr_str(bg, "branch_type"));
                }
                if (bg.attrExists("nstages")) {
                    read_attr<size_t>(bg, "nstages", bi.nstages);
                }
                if (bg.attrExists("ncol_time")) {
                    read_attr<size_t>(bg, "ncol_time", bi.ncol_time);
                }
                if (bg.attrExists("standing_wave")) {
                    int sw = 0;
                    read_attr<int>(bg, "standing_wave", sw);
                    bi.standing_wave = (sw != 0);
                }
                if (bg.attrExists("free_length")) {
                    int fl = 0;
                    read_attr<int>(bg, "free_length", fl);
                    bi.free_length = (fl != 0);
                }
                if (bg.attrExists("sps_idx")) {
                    read_attr<int>(bg, "sps_idx", bi.sps_idx);
                }
                if (bg.attrExists("eps0_target")) {
                    read_attr<double>(bg, "eps0_target", bi.eps0_target);
                }
                if (bg.attrExists("eps1_target")) {
                    read_attr<double>(bg, "eps1_target", bi.eps1_target);
                }
                if (bg.attrExists("boundary_type")) {
                    bi.boundary_type = read_attr_str(bg, "boundary_type");
                }
                if (bg.attrExists("parent_branch")) {
                    bi.parent_branch = read_attr_str(bg, "parent_branch");
                }
                if (bg.attrExists("parent_index")) {
                    read_attr<int>(bg, "parent_index", bi.parent_index);
                }
                if (bg.attrExists("directory")) {
                    bi.directory = read_attr_str(bg, "directory");
                }
                if (bg.attrExists("cmdline")) {
                    bi.cmdline = read_attr_str(bg, "cmdline");
                }
                if (bg.attrExists("bifurcation_type")) {
                    bi.bifurcation_type = read_attr_str(bg, "bifurcation_type");
                }
                if (bg.attrExists("parameter1_name")) {
                    bi.parameter1_name = read_attr_str(bg, "parameter1_name");
                }
                if (bg.attrExists("parameter2_name")) {
                    bi.parameter2_name = read_attr_str(bg, "parameter2_name");
                }
                if (bg.attrExists("parameter1_idx")) {
                    read_attr<int>(bg, "parameter1_idx", bi.parameter1_idx);
                }
                if (bg.attrExists("parameter2_idx")) {
                    read_attr<int>(bg, "parameter2_idx", bi.parameter2_idx);
                }
                if (bg.attrExists("bloch_gamma")) {
                    read_attr<double>(bg, "bloch_gamma", bi.bloch_gamma);
                }
                if (bg.attrExists("source_file")) {
                    bi.source_file = read_attr_str(bg, "source_file");
                }
                if (bg.nameExists("discretization")) {
                    H5::Group dg = bg.openGroup("discretization");
                    if (dg.nameExists("pmask")) {
                        ::deserialize(dg, "pmask", bi.pmask);
                    }
                    if (dg.nameExists("pulse_pmask")) {
                        ::deserialize(dg, "pulse_pmask", bi.pulse_pmask);
                    }
                }
                if (bg.nameExists("solutions")) {
                    H5::Group sg = bg.openGroup("solutions");
                    bi.nsolutions = (size_t)get_number_of_solutions(sg);
                }
                else if (bg.attrExists("nsolutions")) {
                    read_attr<size_t>(bg, "nsolutions", bi.nsolutions);
                }
                out.push_back(std::move(bi));
            }
            return out;
        }

        // Legacy v1 layout
        H5::Group root = file.openGroup("/");
        const size_t root_nsol = (size_t)get_number_of_solutions(root);
        if (root_nsol > 0 || file.nameExists("basic_info")) {
            BranchInfo bi;
            bi.name = "(root)";
            bi.group_path = "";
            bi.solutions_group_path = "";
            bi.format = ArchiveFormat::legacy_v1;
            bi.nsolutions = root_nsol;

            FileType ftype = FileType::continuation;
            if (file.nameExists("meta_data")) {
                H5::Group meta = file.openGroup("meta_data");
                if (meta.nameExists("file_type")) {
                    int ft = 0;
                    ::deserialize(meta, "file_type", ft);
                    ftype = (FileType)ft;
                }
                bi.directory = read_v1_char_dataset(meta, "directory");
                bi.cmdline = read_v1_char_dataset(meta, "cmdline");
            }
            if (file.nameExists("basic_info")) {
                H5::Group basic = file.openGroup("basic_info");
                if (basic.nameExists("nstages")) {
                    ::deserialize(basic, "nstages", bi.nstages);
                }
                if (basic.nameExists("ncol_time")) {
                    ::deserialize(basic, "ncol_time", bi.ncol_time);
                }
                if (basic.nameExists("pmask")) {
                    ::deserialize(basic, "pmask", bi.pmask);
                }
                if (basic.nameExists("pulse_pmask")) {
                    ::deserialize(basic, "pulse_pmask", bi.pulse_pmask);
                }
                if (basic.nameExists("sps_idx")) {
                    ::deserialize(basic, "sps_idx", bi.sps_idx);
                }
                if (basic.nameExists("standing_wave")) {
                    int sw = 0;
                    ::deserialize(basic, "standing_wave", sw);
                    bi.standing_wave = (sw != 0);
                }
                if (basic.nameExists("free_length")) {
                    int fl = 0;
                    ::deserialize(basic, "free_length", fl);
                    bi.free_length = (fl != 0);
                }
                if (basic.nameExists("eps0_target")) {
                    ::deserialize(basic, "eps0_target", bi.eps0_target);
                }
                if (basic.nameExists("eps1_target")) {
                    ::deserialize(basic, "eps1_target", bi.eps1_target);
                }
                bi.boundary_type = read_v1_char_dataset(basic, "boundary_type");
            }
            if (ftype == FileType::hopf_continuation) {
                bi.type = BranchType::modulating;
            }
            else if (ftype == FileType::pulse_continuation) {
                bi.type = BranchType::pulse;
            }
            else if (bi.standing_wave) {
                bi.type = BranchType::standing;
            }
            else {
                bi.type = BranchType::periodic;
            }
            if (root_nsol > 0) {
                out.push_back(std::move(bi));
            }
        }

        if (file.nameExists("hopf_branches")) {
            H5::Group hb = file.openGroup("hopf_branches");
            std::vector<std::string> hnames = list_group_children(hb);
            std::sort(hnames.begin(), hnames.end());
            for (const auto &hn : hnames) {
                H5::Group bg = hb.openGroup(hn);
                BranchInfo bi;
                bi.name = hn;
                bi.group_path = fmt::format("hopf_branches/{}", hn);
                bi.solutions_group_path = bi.group_path;
                bi.type = BranchType::modulating;
                bi.format = ArchiveFormat::legacy_v1;
                bi.nsolutions = (size_t)get_number_of_solutions(bg);
                bi.parent_branch = "(root)";
                if (bg.nameExists("meta_data")) {
                    H5::Group meta = bg.openGroup("meta_data");
                    if (meta.nameExists("source_index")) {
                        ::deserialize(meta, "source_index", bi.parent_index);
                    }
                    bi.directory = read_v1_char_dataset(meta, "directory");
                    bi.cmdline = read_v1_char_dataset(meta, "cmdline");
                }
                if (bg.nameExists("basic_info")) {
                    H5::Group basic = bg.openGroup("basic_info");
                    if (basic.nameExists("nstages")) {
                        ::deserialize(basic, "nstages", bi.nstages);
                    }
                    if (basic.nameExists("ncol_time")) {
                        ::deserialize(basic, "ncol_time", bi.ncol_time);
                    }
                    if (basic.nameExists("pmask")) {
                        ::deserialize(basic, "pmask", bi.pmask);
                    }
                }
                out.push_back(std::move(bi));
            }
        }
        return out;
    }

    BranchInfo resolve_branch(const H5::H5File &file, const std::optional<std::string> &requested)
    {
        const std::vector<BranchInfo> branches = list_branches(file);
        if (branches.empty()) {
            throw std::runtime_error(fmt::format("No solution branches found in '{}'", file.getFileName()));
        }

        if (!requested.has_value() || requested.value().empty()) {
            if (branches.size() == 1) {
                return branches[0];
            }
            // For legacy v1 files with a root branch + /hopf_branches, default to the root branch
            if (branches[0].format == ArchiveFormat::legacy_v1 && branches[0].group_path.empty()) {
                return branches[0];
            }
            std::string avail;
            for (const auto &b : branches) {
                avail += fmt::format("\n  - {} ({}, {} solutions)", b.name, branch_type_name(b.type), b.nsolutions);
            }
            throw std::runtime_error(fmt::format("Multiple branches found in '{}'; specify one with --branch <name>. Available branches:{}", file.getFileName(), avail));
        }

        const std::string &req = requested.value();
        for (const auto &b : branches) {
            if (b.name == req || b.group_path == req) {
                return b;
            }
        }
        // Convenience: numeric <source_idx> shorthand for Hopf branches ("from_<idx>" or "hopf_from_*_<idx>")
        const std::string from_req = fmt::format("from_{}", req);
        for (const auto &b : branches) {
            if (b.name == from_req) {
                return b;
            }
        }
        std::string avail;
        for (const auto &b : branches) {
            avail += fmt::format("\n  - {} ({}, {} solutions)", b.name, branch_type_name(b.type), b.nsolutions);
        }
        throw std::runtime_error(fmt::format("Branch '{}' not found in '{}'. Available branches:{}", req, file.getFileName(), avail));
    }

    void resolve_branch_and_index(const H5::H5File &file, const std::vector<std::string> &args, bool index_optional, int default_index, BranchInfo &out_branch, int &out_index)
    {
        // args[0] is the file path. Remaining elements:
        //   []                     -> default branch, default_index (if index_optional)
        //   [<idx>]                -> default branch, idx (if integer)
        //   [<branch>:<idx>]       -> named branch, idx
        //   [<branch>]             -> named branch, default_index (if index_optional)
        //   [<branch>, <idx>]      -> named branch, idx
        std::optional<std::string> req_branch;
        bool has_index = false;
        int parsed_idx = default_index;

        auto try_parse_int = [](const std::string &s, int &val) -> bool {
            if (s.empty()) {
                return false;
            }
            char *end = nullptr;
            long v = strtol(s.c_str(), &end, 10);
            if (end == s.c_str() || *end != '\0') {
                return false;
            }
            val = (int)v;
            return true;
        };

        if (args.size() == 1) {
            if (!index_optional) {
                throw std::runtime_error("Expected '<file.h5> [branch] <index>' or '<file.h5> <branch>:<index>'");
            }
        }
        else if (args.size() == 2) {
            const std::string &tok = args[1];
            const size_t colon = tok.rfind(':');
            if (colon != std::string::npos) {
                req_branch = tok.substr(0, colon);
                if (!try_parse_int(tok.substr(colon + 1), parsed_idx)) {
                    throw std::runtime_error(fmt::format("Invalid solution index in '{}'", tok));
                }
                has_index = true;
            }
            else if (try_parse_int(tok, parsed_idx)) {
                has_index = true;
            }
            else {
                req_branch = tok;
                if (!index_optional) {
                    throw std::runtime_error(fmt::format("Expected a solution index after branch '{}'", tok));
                }
            }
        }
        else if (args.size() == 3) {
            req_branch = args[1];
            if (!try_parse_int(args[2], parsed_idx)) {
                throw std::runtime_error(fmt::format("Invalid solution index '{}'", args[2]));
            }
            has_index = true;
        }
        else {
            throw std::runtime_error("Too many arguments for --from-data (expected '<file.h5> [branch] [index]')");
        }

        out_branch = resolve_branch(file, req_branch);
        if (out_branch.nsolutions == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' in '{}' contains 0 solutions", out_branch.name, file.getFileName()));
        }
        const int nsol = (int)out_branch.nsolutions;
        const int raw = has_index ? parsed_idx : default_index;
        out_index = ((raw % nsol) + nsol) % nsol;
    }

    H5::Group open_solutions_group(const H5::H5File &file, const BranchInfo &br)
    {
        if (br.solutions_group_path.empty()) {
            return file.openGroup("/");
        }
        return file.openGroup(br.solutions_group_path);
    }

    H5::Group open_branch_group(const H5::H5File &file, const BranchInfo &br)
    {
        if (br.group_path.empty()) {
            return file.openGroup("/");
        }
        return file.openGroup(br.group_path);
    }

    std::string current_utc_timestamp()
    {
        const std::time_t now = std::time(nullptr);
        std::tm utc_tm{};
#if defined(_WIN32)
        gmtime_s(&utc_tm, &now);
#else
        gmtime_r(&now, &utc_tm);
#endif
        char buf[32];
        const size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
        return (n > 0) ? std::string(buf, n) : std::string();
    }

    void append_v2_history(H5::H5File &file, const std::string &cmdline, const std::string &directory, const std::string &timestamp)
    {
        if (detect_archive_format(file) != ArchiveFormat::multi_branch_v2) {
            return;
        }
        if (!file.nameExists("meta_data")) {
            return;
        }
        H5::Group mgrp = file.openGroup("meta_data");
        H5::Group hgrp = mgrp.nameExists("history") ? mgrp.openGroup("history") : mgrp.createGroup("history");

        const std::string use_cmd = cmdline.empty() ? get_program_argv() : cmdline;
        const std::string use_dir = directory.empty() ? std::filesystem::current_path().string() : directory;
        const std::string use_ts = timestamp.empty() ? current_utc_timestamp() : timestamp;

        append_extendable_string_1d(hgrp, "cmdline", use_cmd);
        append_extendable_string_1d(hgrp, "directory", use_dir);
        append_extendable_string_1d(hgrp, "timestamp", use_ts);
    }

    void append_v2_history(const std::string &filepath, const std::string &cmdline, const std::string &directory, const std::string &timestamp)
    {
        H5::H5File f(filepath, H5F_ACC_RDWR);
        append_v2_history(f, cmdline, directory, timestamp);
        f.flush(H5F_SCOPE_GLOBAL);
    }

    void init_v2_file_header(H5::H5File &file, const ModelMetadata &meta_in, FileType file_type, size_t node, size_t np, const diffusion_t &diffusion, double full_L0, int cont_param_idx)
    {
        const ModelMetadata meta = complete_model_metadata(meta_in, meta_in.name, meta_in.parameter_set, meta_in.continuation_parameter, node, np, diffusion);
        const std::string cont_param_name = meta.continuation_parameter.empty() ? infer_param_name_from_index(meta.param_names, cont_param_idx, np) : meta.continuation_parameter;
        const std::string program_argv = get_program_argv();
        const std::string cwd = std::filesystem::current_path().string();

        // Root attributes
        {
            H5::Group root = file.openGroup("/");
            write_attr<int>(root, "format_version", (int)ArchiveFormat::multi_branch_v2);
            write_attr_str(root, "schema", "twist_continuation_v2");
            write_attr_str(root, "model", meta.name);
            write_attr_str(root, "parameter_set", meta.parameter_set);
            write_attr_str(root, "continuation_parameter", cont_param_name);
            write_attr<int>(root, "continuation_param_idx", cont_param_idx);
            write_attr<double>(root, "base_spatial_period", full_L0);
        }

        // /meta_data
        {
            H5::Group mgrp = file.createGroup("meta_data");
            write_attr<int>(mgrp, "format_version", (int)ArchiveFormat::multi_branch_v2);
            write_attr_str(mgrp, "schema", "twist_continuation_v2");
            write_attr<int>(mgrp, "file_type", (int)file_type);
            write_attr_str(mgrp, "spec_path", meta.spec_path);
            write_attr_str(mgrp, "directory", cwd);
            write_attr_str(mgrp, "cmdline", program_argv);
            ::serialize<int>(mgrp, "file_type", (int)file_type);
            H5::Group hgrp = mgrp.createGroup("history");
            append_extendable_string_1d(hgrp, "cmdline", program_argv);
            append_extendable_string_1d(hgrp, "directory", cwd);
            append_extendable_string_1d(hgrp, "timestamp", current_utc_timestamp());
        }

        // /model
        {
            H5::Group mod = file.createGroup("model");
            const size_t n_ode = (node >= diffusion.size()) ? (node - diffusion.size()) : node;
            const int ndiff = (int)diffusion.size();
            write_attr_str(mod, "name", meta.name);
            write_attr_str(mod, "parameter_set", meta.parameter_set);
            write_attr<size_t>(mod, "node", node);
            write_attr<size_t>(mod, "n_ode", n_ode);
            write_attr<size_t>(mod, "np", np);
            write_attr<int>(mod, "ndiff", ndiff);
            write_attr<double>(mod, "base_spatial_period", full_L0);
            write_attr<int>(mod, "continuation_param_idx", cont_param_idx);

            write_string_array(mod, "state_names", meta.state_names);
            write_string_array(mod, "ode_state_names", meta.ode_state_names);
            if (!meta.ode_state_indices.empty()) {
                ::serialize<int, 1>(mod, "ode_state_indices", meta.ode_state_indices.data(), { (hsize_t)meta.ode_state_indices.size() });
            }
            write_string_array(mod, "param_names", meta.param_names);

            std::vector<int> didx;
            std::vector<double> dcoef;
            didx.reserve((size_t)ndiff);
            dcoef.reserve((size_t)ndiff);
            for (const auto &[idx, coef] : diffusion) {
                didx.push_back(idx);
                dcoef.push_back(coef);
            }
            ::serialize<int, 1>(mod, "diffusion_indices", didx.data(), { (hsize_t)ndiff });
            ::serialize<double, 1>(mod, "diffusion_coeffs", dcoef.data(), { (hsize_t)ndiff });

            if (!meta.transforms.empty()) {
                H5::Group tg = mod.createGroup("transforms");
                const size_t ntr = meta.transforms.size();
                std::vector<int> sidx(ntr);
                std::vector<double> sh(ntr), sc(ntr);
                for (size_t i = 0; i < ntr; i++) {
                    sidx[i] = meta.transforms[i].state_index;
                    sh[i] = meta.transforms[i].shift;
                    sc[i] = meta.transforms[i].scale;
                }
                ::serialize<int, 1>(tg, "state_indices", sidx.data(), { (hsize_t)ntr });
                ::serialize<double, 1>(tg, "shifts", sh.data(), { (hsize_t)ntr });
                ::serialize<double, 1>(tg, "scales", sc.data(), { (hsize_t)ntr });
            }
        }

        if (!file.nameExists("branches")) {
            file.createGroup("branches");
        }
    }

    H5::Group init_v2_branch_group(H5::H5File &file, const std::string &branch_name, BranchType btype, size_t nstages, const double *P, const int *pmask, size_t np, const std::string &parent_branch, int parent_index, size_t ncol_time, bool standing_wave, bool free_length, const int *pulse_pmask, int sps_idx, double eps0_target, double eps1_target, const std::string &boundary_type)
    {
        if (!file.nameExists("branches")) {
            file.createGroup("branches");
        }
        H5::Group branches = file.openGroup("branches");
        if (branches.nameExists(branch_name)) {
            branches.unlink(branch_name);
        }
        H5::Group bg = branches.createGroup(branch_name);

        write_attr_str(bg, "branch_type", branch_type_name(btype));
        write_attr<int>(bg, "branch_type_id", (int)btype);
        write_attr<size_t>(bg, "nsolutions", 0);
        write_attr<size_t>(bg, "nstages", nstages);
        write_attr<int>(bg, "standing_wave", standing_wave ? 1 : 0);
        write_attr_str(bg, "parent_branch", parent_branch);
        write_attr<int>(bg, "parent_index", parent_index);
        write_attr_str(bg, "directory", std::filesystem::current_path().string());
        write_attr_str(bg, "cmdline", get_program_argv());
        write_attr_str(bg, "solution_type_legend", solution_type_legend());

        if (btype == BranchType::pulse) {
            write_attr_str(bg, "boundary_type", boundary_type.empty() ? "projection" : boundary_type);
            write_attr<int>(bg, "free_length", free_length ? 1 : 0);
            write_attr<int>(bg, "sps_idx", sps_idx);
            write_attr<double>(bg, "eps0_target", eps0_target);
            write_attr<double>(bg, "eps1_target", eps1_target);
        }
        else if (btype == BranchType::modulating) {
            write_attr<size_t>(bg, "ncol_time", ncol_time);
        }

        H5::Group disc = bg.createGroup("discretization");
        if (P != nullptr && nstages > 0) {
            ::serialize<double, 2>(disc, "P", P, { (hsize_t)nstages, (hsize_t)nstages });
        }
        if (pmask != nullptr) {
            ::serialize<int, 1>(disc, "pmask", pmask, { (hsize_t)max_nparam });
        }
        if (btype == BranchType::pulse && pulse_pmask != nullptr) {
            ::serialize<int, 1>(disc, "pulse_pmask", pulse_pmask, { (hsize_t)pulse_max_nparam });
        }

        H5::Group summary = bg.createGroup("summary");
        create_v2_summary_datasets(summary, btype, np);
        bg.createGroup("solutions");
        return bg;
    }

    void append_v2_branch_summary(H5::Group &branch_grp, BranchType btype, const BranchSummaryStep &step, size_t np)
    {
        H5::Group summary = branch_grp.openGroup("summary");
        append_extendable_1d<double>(summary, "parameter", step.parameter);
        append_extendable_1d<double>(summary, "wave_speed", step.wave_speed);
        append_extendable_1d<double>(summary, "domain_length", step.domain_length);
        append_extendable_1d<double>(summary, "norm_l2", step.norm_l2);
        append_extendable_1d<int>(summary, "solution_type", step.solution_type);
        append_extendable_1d<int>(summary, "n_unstable", step.n_unstable);
        if (np > 0 && step.p != nullptr && summary.nameExists("p")) {
            append_extendable_2d<double>(summary, "p", step.p, (hsize_t)np);
        }
        if (btype == BranchType::pulse) {
            append_extendable_1d<double>(summary, "eps0", step.eps0);
            append_extendable_1d<double>(summary, "eps1", step.eps1);
        }
        else if (btype == BranchType::modulating) {
            append_extendable_1d<double>(summary, "period", step.period);
            append_extendable_1d<double>(summary, "amplitude", step.amplitude);
            append_extendable_1d<size_t>(summary, "nt", step.nt);
        }
        else if (btype == BranchType::bifurcation_2p) {
            append_extendable_1d<double>(summary, "parameter2", step.parameter2);
            append_extendable_1d<double>(summary, "omega", step.omega);
            append_extendable_1d<double>(summary, "g_abs", step.g_abs);
        }

        size_t nsol = 0;
        if (branch_grp.attrExists("nsolutions")) {
            read_attr<size_t>(branch_grp, "nsolutions", nsol);
        }
        write_attr<size_t>(branch_grp, "nsolutions", nsol + 1);
    }

    void rebuild_branch_summary(H5::Group &branch_grp, int cont_param_idx, size_t np)
    {
        int tid = 0;
        if (branch_grp.attrExists("branch_type_id")) {
            read_attr<int>(branch_grp, "branch_type_id", tid);
        }
        const BranchType btype = (BranchType)tid;

        if (branch_grp.nameExists("summary")) {
            branch_grp.unlink("summary");
        }
        H5::Group summary = branch_grp.createGroup("summary");
        create_v2_summary_datasets(summary, btype, np);

        if (!branch_grp.nameExists("solutions")) {
            write_attr<size_t>(branch_grp, "nsolutions", 0);
            return;
        }

        H5::Group sols = branch_grp.openGroup("solutions");
        const size_t nsol = (size_t)get_number_of_solutions(sols);
        write_attr<size_t>(branch_grp, "nsolutions", 0);

        double *p_buf = nullptr;
        size_t p_len = 0;
        for (size_t k = 0; k < nsol; k++) {
            H5::Group sg = sols.openGroup(fmt::format("{}", k));
            BranchSummaryStep step;

            ::deserialize(sg, "p", p_buf, p_len);
            step.p = p_buf;
            step.wave_speed = (p_len > 0) ? p_buf[0] : 0.0;
            step.parameter = (cont_param_idx >= 0 && (size_t)cont_param_idx < p_len) ? p_buf[cont_param_idx] : 0.0;

            if (sg.attrExists("domain_length")) {
                read_attr<double>(sg, "domain_length", step.domain_length);
            }
            if (sg.attrExists("norm_l2")) {
                read_attr<double>(sg, "norm_l2", step.norm_l2);
            }
            if (sg.attrExists("solution_type_id")) {
                uint64_t sid = 0;
                read_attr<uint64_t>(sg, "solution_type_id", sid);
                step.solution_type = (int)sid;
            }
            else if (sg.nameExists("stype")) {
                uint64_t sid = 0;
                ::deserialize(sg, "stype", sid);
                step.solution_type = (int)sid;
            }

            // Stability count from spectrum or floquet
            step.n_unstable = -1;
            if (btype == BranchType::modulating) {
                if (sg.nameExists("floquet")) {
                    H5::Group fg = sg.openGroup("floquet");
                    if (fg.attrExists("n_unstable")) {
                        read_attr<int>(fg, "n_unstable", step.n_unstable);
                    }
                    else if (fg.nameExists("n_unstable")) {
                        ::deserialize(fg, "n_unstable", step.n_unstable);
                    }
                }
                if (sg.attrExists("T")) {
                    read_attr<double>(sg, "T", step.period);
                }
                if (sg.attrExists("amplitude")) {
                    read_attr<double>(sg, "amplitude", step.amplitude);
                }
                if (sg.attrExists("nt")) {
                    read_attr<size_t>(sg, "nt", step.nt);
                }
            }
            else {
                if (sg.nameExists("spectrum")) {
                    H5::Group spg = sg.openGroup("spectrum");
                    if (spg.attrExists("n_unstable")) {
                        read_attr<int>(spg, "n_unstable", step.n_unstable);
                    }
                    else if (spg.nameExists("alphar")) {
                        double *ar = nullptr, *ai = nullptr, *bt = nullptr;
                        size_t ne = 0;
                        ::deserialize(spg, "alphar", ar, ne);
                        ::deserialize(spg, "alphai", ai, ne);
                        ::deserialize(spg, "beta", bt, ne);
                        std::vector<double> lr, li;
                        double min_abs = 0.0;
                        compute_filtered_shifted_spectrum(ar, ai, bt, ne, lr, li, step.n_unstable, min_abs);
                        free(ar);
                        free(ai);
                        free(bt);
                    }
                }
                if (btype == BranchType::pulse) {
                    if (sg.attrExists("eps0")) {
                        read_attr<double>(sg, "eps0", step.eps0);
                    }
                    if (sg.attrExists("eps1")) {
                        read_attr<double>(sg, "eps1", step.eps1);
                    }
                }
                else if (btype == BranchType::bifurcation_2p) {
                    if (sg.attrExists("parameter2")) {
                        read_attr<double>(sg, "parameter2", step.parameter2);
                    }
                    if (sg.attrExists("omega")) {
                        read_attr<double>(sg, "omega", step.omega);
                    }
                    if (sg.nameExists("bif_info")) {
                        H5::Group bifg = sg.openGroup("bif_info");
                        if (bifg.attrExists("g_abs")) {
                            read_attr<double>(bifg, "g_abs", step.g_abs);
                        }
                    }
                }
            }

            append_v2_branch_summary(branch_grp, btype, step, (np > 0 ? np : p_len));
        }
        free(p_buf);
    }

    void verify_model_and_param_compatibility(const ArchiveInfo &dst, const ArchiveInfo &src, bool warn_param_set)
    {
        if (dst.model_name != src.model_name) {
            throw std::runtime_error(fmt::format("model name mismatch ('{}' vs '{}')", dst.model_name, src.model_name));
        }
        if (dst.node != src.node) {
            throw std::runtime_error(fmt::format("state dimension mismatch ({} vs {})", dst.node, src.node));
        }
        if (dst.np != src.np) {
            throw std::runtime_error(fmt::format("parameter count mismatch ({} vs {})", dst.np, src.np));
        }
        if (dst.diffusion != src.diffusion) {
            throw std::runtime_error("diffusion matrix mismatch");
        }
        if (dst.continuation_param_idx != src.continuation_param_idx) {
            throw std::runtime_error(fmt::format("continuation parameter mismatch ('{}' [idx {}] vs '{}' [idx {}])", dst.continuation_parameter, dst.continuation_param_idx, src.continuation_parameter, src.continuation_param_idx));
        }
        if (!dst.continuation_parameter.empty() && !src.continuation_parameter.empty() && dst.continuation_parameter != src.continuation_parameter) {
            throw std::runtime_error(fmt::format("continuation parameter name mismatch ('{}' vs '{}')", dst.continuation_parameter, src.continuation_parameter));
        }
        // When continuing in spatial period scale (sps), L0 must match so the x-axis has identical units
        const bool is_sps = (dst.continuation_parameter == "sps") || (dst.np > 1 && dst.continuation_param_idx == (int)(dst.np - 1));
        if (is_sps && std::abs(dst.base_spatial_period - src.base_spatial_period) > 1e-12 * std::max(1.0, std::abs(dst.base_spatial_period))) {
            throw std::runtime_error(fmt::format("base spatial period L0 mismatch ({:.12g} vs {:.12g}) while continuing in sps", dst.base_spatial_period, src.base_spatial_period));
        }
        if (warn_param_set && !dst.parameter_set.empty() && !src.parameter_set.empty() && dst.parameter_set != src.parameter_set) {
            fmt::println(COLOR_YELLOW "[WARNING]: Adding branch from parameter set '{}' into archive with parameter set '{}' (models and continuation parameter match)." COLOR_RESET, src.parameter_set, dst.parameter_set);
        }
    }

    std::string allocate_unique_branch_name(const H5::H5File &file, const std::string &preferred, BranchType btype)
    {
        auto exists_in_branches = [&](const std::string &cand) -> bool { return file.nameExists("branches") && file.openGroup("branches").nameExists(cand); };

        if (!preferred.empty() && preferred != "(root)" && preferred != "branch_0" && !exists_in_branches(preferred)) {
            return preferred;
        }
        const char *prefix = (btype == BranchType::modulating) ? "hopf" : ((btype == BranchType::pulse) ? "pulse" : "branch");
        for (int k = 0; k < 100000; k++) {
            const std::string cand = fmt::format("{}_{}", prefix, k);
            if (!exists_in_branches(cand)) {
                return cand;
            }
        }
        throw std::runtime_error("Could not allocate a unique branch name");
    }

    void copy_branch_to_v2(const H5::H5File &src_file, const BranchInfo &src_br, H5::H5File &dst_file, const std::string &dst_branch_name)
    {
        if (!dst_file.nameExists("branches")) {
            dst_file.createGroup("branches");
        }
        H5::Group dst_branches = dst_file.openGroup("branches");
        if (dst_branches.nameExists(dst_branch_name)) {
            throw std::runtime_error(fmt::format("Branch '{}' already exists in '{}'", dst_branch_name, dst_file.getFileName()));
        }

        if (src_br.format == ArchiveFormat::multi_branch_v2) {
            const std::string dst_path = fmt::format("branches/{}", dst_branch_name);
            herr_t st = H5Ocopy(src_file.getId(), src_br.group_path.c_str(), dst_file.getId(), dst_path.c_str(), H5P_DEFAULT, H5P_DEFAULT);
            if (st < 0) {
                throw std::runtime_error(fmt::format("H5Ocopy failed while copying '{}' to '{}'", src_br.group_path, dst_path));
            }
            return;
        }

        // Convert legacy v1 branch into v2 branch group
        const ArchiveInfo src_info = read_archive_info(src_file);
        const double *P_ptr = (src_br.nstages >= 1 && src_br.nstages < GL_methods.size()) ? std::get<4>(GL_methods[src_br.nstages]) : nullptr;

        const std::string parent_br = (src_br.parent_branch == "(root)") ? "branch_0" : src_br.parent_branch;
        H5::Group dst_bg = init_v2_branch_group(dst_file, dst_branch_name, src_br.type, src_br.nstages, P_ptr, src_br.pmask, src_info.np, parent_br, src_br.parent_index, src_br.ncol_time, src_br.standing_wave, src_br.free_length, (src_br.type == BranchType::pulse) ? src_br.pulse_pmask : nullptr, src_br.sps_idx, src_br.eps0_target, src_br.eps1_target, src_br.boundary_type);

        if (!src_br.directory.empty()) {
            write_attr_str(dst_bg, "directory", src_br.directory);
        }
        if (!src_br.cmdline.empty()) {
            write_attr_str(dst_bg, "cmdline", src_br.cmdline);
        }

        H5::Group src_sols = open_solutions_group(src_file, src_br);
        H5::Group dst_sols = dst_bg.openGroup("solutions");
        for (size_t k = 0; k < src_br.nsolutions; k++) {
            H5::Group sg_src = src_sols.openGroup(fmt::format("{}", k));
            H5::Group sg_dst = dst_sols.createGroup(fmt::format("{}", k));
            copy_v1_solution_to_v2(sg_src, sg_dst, src_br.type, src_info.node, src_br.nstages, src_info.continuation_param_idx, src_info.base_spatial_period);
        }
        rebuild_branch_summary(dst_bg, src_info.continuation_param_idx, src_info.np);
    }

    void upgrade_v1_to_v2(const std::string &filepath, bool quiet)
    {
        {
            H5::H5File probe(filepath, H5F_ACC_RDONLY);
            if (detect_archive_format(probe) == ArchiveFormat::multi_branch_v2) {
                return;
            }
        }

        const std::string tmp_path = filepath + ".v2_upgrade.tmp";
        try {
            H5::H5File src(filepath, H5F_ACC_RDONLY);
            const ArchiveInfo info = read_archive_info(src);
            if (info.file_type != FileType::continuation && info.file_type != FileType::bifurcation_points) {
                throw std::runtime_error(fmt::format("Cannot upgrade '{}' to v2 branch layout: unsupported file type (only continuation archives can be upgraded)", filepath));
            }
            const std::vector<BranchInfo> branches = list_branches(src);
            if (branches.empty()) {
                throw std::runtime_error(fmt::format("Cannot upgrade '{}': no solution branches found in archive", filepath));
            }

            ModelMetadata meta;
            meta.name = info.model_name;
            meta.parameter_set = info.parameter_set.empty() ? "default" : info.parameter_set;
            meta.continuation_parameter = info.continuation_parameter;
            meta.spec_path = info.spec_path;
            meta.state_names = info.state_names;
            meta.ode_state_names = info.ode_state_names;
            meta.ode_state_indices = info.ode_state_indices;
            meta.param_names = info.param_names;
            meta.transforms = info.transforms;

            H5::H5File dst(tmp_path, H5F_ACC_TRUNC);
            init_v2_file_header(dst, meta, info.file_type, info.node, info.np, info.diffusion, info.base_spatial_period, info.continuation_param_idx);
            if (!info.directory.empty() || !info.cmdline.empty()) {
                H5::Group mgrp = dst.openGroup("meta_data");
                if (!info.directory.empty()) {
                    write_attr_str(mgrp, "directory", info.directory);
                }
                if (!info.cmdline.empty()) {
                    write_attr_str(mgrp, "cmdline", info.cmdline);
                }
                // Replace initial history with original v1 creation command (if present) followed by this upgrade command
                if (mgrp.nameExists("history")) {
                    mgrp.unlink("history");
                }
                H5::Group hgrp = mgrp.createGroup("history");
                if (!info.cmdline.empty()) {
                    append_extendable_string_1d(hgrp, "cmdline", info.cmdline);
                    append_extendable_string_1d(hgrp, "directory", info.directory);
                    append_extendable_string_1d(hgrp, "timestamp", "");
                }
                append_extendable_string_1d(hgrp, "cmdline", get_program_argv());
                append_extendable_string_1d(hgrp, "directory", std::filesystem::current_path().string());
                append_extendable_string_1d(hgrp, "timestamp", current_utc_timestamp());
            }

            for (const auto &br : branches) {
                const std::string dst_name = (br.name == "(root)") ? "branch_0" : allocate_unique_branch_name(dst, br.name, br.type);
                copy_branch_to_v2(src, br, dst, dst_name);
            }

            dst.flush(H5F_SCOPE_GLOBAL);
            dst.close();
            src.close();

            std::filesystem::rename(tmp_path, filepath);
            if (!quiet) {
                fmt::println(COLOR_CYAN "[upgrade] Converted '{}' from legacy v1 to branch-based v2 layout ({} branch(es))." COLOR_RESET, filepath, branches.size());
            }
        }
        catch (...) {
            if (std::filesystem::exists(tmp_path)) {
                std::filesystem::remove(tmp_path);
            }
            throw;
        }
    }

    void compute_filtered_shifted_spectrum(const double *alphar, const double *alphai, const double *beta, size_t n, std::vector<double> &lambda_real, std::vector<double> &lambda_imag, int &n_unstable, double &min_abs_lambda)
    {
        lambda_real.clear();
        lambda_imag.clear();
        n_unstable = 0;
        min_abs_lambda = 0.0;
        if (n == 0 || !alphar || !alphai || !beta) {
            return;
        }

        const double cutoff = (double)n * std::numeric_limits<double>::epsilon();
        lambda_real.reserve(n);
        lambda_imag.reserve(n);

        size_t imin = 0;
        double dmin = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; i++) {
            if (std::abs(beta[i]) < cutoff) {
                continue;
            }
            const double re = alphar[i] / beta[i];
            const double im = alphai[i] / beta[i];
            if (!std::isfinite(re) || !std::isfinite(im)) {
                continue;
            }
            const double mag = std::hypot(re, im);
            if (mag < dmin) {
                dmin = mag;
                imin = lambda_real.size();
            }
            lambda_real.push_back(re);
            lambda_imag.push_back(im);
        }

        if (lambda_real.empty()) {
            return;
        }

        min_abs_lambda = dmin;
        const double shift_re = lambda_real[imin];
        const double shift_im = lambda_imag[imin];
        for (size_t i = 0; i < lambda_real.size(); i++) {
            if (i == imin) {
                lambda_real[i] = 0.0;
                lambda_imag[i] = 0.0;
            }
            else {
                lambda_real[i] -= shift_re;
                lambda_imag[i] -= shift_im;
            }
            if (lambda_real[i] > 0.0) {
                n_unstable++;
            }
        }
    }

    void reconstruct_collocation_grid(const double *t, size_t nnodes, size_t nstages, double L, std::vector<double> &x_out)
    {
        x_out.clear();
        if (nnodes == 0 || !t || nstages < 1 || nstages >= GL_methods.size()) {
            return;
        }
        const double *c_c = std::get<3>(GL_methods[nstages]);
        const size_t npts = (nnodes - 1) * (nstages + 1) + 1;
        x_out.resize(npts);
        size_t pos = 0;
        for (size_t k = 0; k + 1 < nnodes; k++) {
            const double hk = t[k + 1] - t[k];
            x_out[pos++] = L * t[k];
            for (size_t s = 0; s < nstages; s++) {
                x_out[pos++] = L * (t[k] + hk * c_c[s]);
            }
        }
        x_out[pos] = L * t[nnodes - 1];
    }

    void update_child_parent_indices(H5::H5File &file, const std::string &parent_branch, int inserted_index)
    {
        if (detect_archive_format(file) != ArchiveFormat::multi_branch_v2 || !file.nameExists("branches")) {
            return;
        }
        H5::Group bgrp = file.openGroup("branches");
        for (const auto &bn : list_group_children(bgrp)) {
            H5::Group bg = bgrp.openGroup(bn);
            if (!bg.attrExists("parent_branch") || !bg.attrExists("parent_index")) {
                continue;
            }
            if (read_attr_str(bg, "parent_branch") == parent_branch) {
                int pidx = -1;
                read_attr<int>(bg, "parent_index", pidx);
                if (pidx >= inserted_index) {
                    write_attr<int>(bg, "parent_index", pidx + 1);
                }
            }
        }
    }
} // namespace TWIST
