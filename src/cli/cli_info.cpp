#include "cli/cli_info.h"
#include "cli/colors.h"
#include "h5_archive.h"
#include "magic_enum.hpp"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <filesystem>
#include <numeric>

namespace
{
    std::vector<int> compute_selected_indices(const std::vector<std::string> &which_indices, size_t ngroups)
    {
        std::vector<int> indices;
        if (which_indices.empty()) {
            indices.resize(ngroups);
            std::iota(indices.begin(), indices.end(), 0);
        }
        else {
            indices = parse_indices_and_slices(which_indices, (int)ngroups);
        }
        return indices;
    }

    int count_subgroup(const H5::Group &sols, size_t ngroups, const char *sub)
    {
        int count = 0;
        for (size_t k = 0; k < ngroups; k++) {
            if (sols.nameExists(fmt::format("{}/{}", k, sub))) {
                count++;
            }
        }
        return count;
    }

    TWIST::SolutionTypes read_stype(const H5::Group &sg)
    {
        uint64_t st = 0;
        if (sg.attrExists("solution_type_id")) {
            read_attr<uint64_t>(sg, "solution_type_id", st);
        }
        else if (sg.nameExists("stype")) {
            H5::Group g = sg;
            deserialize(g, "stype", st);
        }
        return (TWIST::SolutionTypes)st;
    }

    bool is_hopf_scalar_field(const std::string &name)
    {
        return (name == "T") || (name == "amplitude") || (name == "norm_l2") || (name == "nt") || (name == "spatial_nodes");
    }

    void resolve_query_params(const TWIST::ArchiveInfo &ainfo, const TWIST::BranchInfo &br, const std::vector<std::string> &requested_params, std::vector<std::string> &out_param_names, std::vector<int> &out_param_indices, std::vector<std::string> &out_hopf_fields)
    {
        out_param_names.clear();
        out_param_indices.clear();
        out_hopf_fields.clear();

        const bool is_hopf = (br.type == TWIST::BranchType::modulating);
        const std::vector<std::string> &pnames = ainfo.param_names;

        std::vector<std::string> query = requested_params;
        if (query.empty()) {
            if (!pnames.empty()) {
                query = pnames;
            }
            else {
                query.emplace_back("c");
                if (br.pmask[1] > 0 && (size_t)br.pmask[1] + 1 < ainfo.np) {
                    query.emplace_back(fmt::format("param{}", br.pmask[1]));
                }
                query.emplace_back("sps");
            }
            if (is_hopf) {
                query.emplace_back("T");
                query.emplace_back("amplitude");
                query.emplace_back("norm_l2");
                query.emplace_back("nt");
                query.emplace_back("spatial_nodes");
            }
        }

        for (const auto &pname : query) {
            if (is_hopf && is_hopf_scalar_field(pname)) {
                out_hopf_fields.emplace_back(pname);
                continue;
            }
            if (pname == "c") {
                out_param_names.emplace_back("c");
                out_param_indices.emplace_back(0);
                continue;
            }
            if (pname == "sps" || pname == "spatial_period_scale") {
                if (ainfo.np > 1) {
                    out_param_names.emplace_back(pname);
                    out_param_indices.emplace_back((int)ainfo.np - 1);
                    continue;
                }
            }
            auto it = std::find(pnames.begin(), pnames.end(), pname);
            if (it != pnames.end()) {
                out_param_names.emplace_back(pname);
                out_param_indices.emplace_back((int)(it - pnames.begin()));
                continue;
            }
            if (pname == fmt::format("param{}", br.pmask[1])) {
                out_param_names.emplace_back(pname);
                out_param_indices.emplace_back(br.pmask[1]);
                continue;
            }
            throw std::runtime_error(fmt::format("'{}' is not a valid parameter name for model '{}'", pname, ainfo.model_name));
        }
    }

    void print_branch_table(const H5::H5File &h5_file, const TWIST::ArchiveInfo &ainfo, const std::vector<TWIST::BranchInfo> &branches)
    {
        fmt::println("\n{:<22s} | {:<10s} | {:>6s} | {:>23s} | {:<11s} | {:<16s} | {}", "Branch", "Type", "Points", "Parameter Range", "Stability", "Parent", "Bifurcations");
        fmt::println("{:-<112s}", "");

        for (const auto &br : branches) {
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            const char *stab_sub = (br.type == TWIST::BranchType::modulating) ? "floquet" : "spectrum";
            const int n_stab = count_subgroup(sols, br.nsolutions, stab_sub);
            const std::string stab_str = fmt::format("{}/{}", n_stab, br.nsolutions);
            const std::string parent_str = br.parent_branch.empty() ? "-" : (br.parent_index >= 0 ? fmt::format("{}[{}]", br.parent_branch, br.parent_index) : br.parent_branch);

            std::string prange = "-";
            std::string bifs;
            if (br.nsolutions > 0) {
                double pmin = std::numeric_limits<double>::infinity();
                double pmax = -std::numeric_limits<double>::infinity();
                int bcount = 0;

                if (br.format == TWIST::ArchiveFormat::multi_branch_v2) {
                    H5::Group bg = TWIST::open_branch_group(h5_file, br);
                    if (bg.nameExists("summary") && bg.openGroup("summary").nameExists("parameter") && bg.openGroup("summary").nameExists("solution_type")) {
                        H5::Group sg = bg.openGroup("summary");
                        double *pvals = nullptr;
                        int *stypes = nullptr;
                        size_t n_p = 0, n_s = 0;
                        deserialize(sg, "parameter", pvals, n_p);
                        deserialize(sg, "solution_type", stypes, n_s);
                        for (size_t i = 0; i < n_p; i++) {
                            pmin = std::min(pmin, pvals[i]);
                            pmax = std::max(pmax, pvals[i]);
                            if (i < n_s && stypes[i] != 0) {
                                if (!bifs.empty()) {
                                    bifs += ", ";
                                }
                                if (bcount < 4) {
                                    bifs += fmt::format("{}@{}", magic_enum::enum_name((TWIST::SolutionTypes)stypes[i]), i);
                                }
                                bcount++;
                            }
                        }
                        free(pvals);
                        free(stypes);
                    }
                }
                else {
                    double *p_arr = nullptr;
                    size_t plen = 0;
                    for (size_t i = 0; i < br.nsolutions; i++) {
                        H5::Group sg = sols.openGroup(fmt::format("{}", i));
                        deserialize(sg, "p", p_arr, plen);
                        if (br.pmask[1] >= 0 && (size_t)br.pmask[1] < plen) {
                            const double pv = p_arr[br.pmask[1]];
                            pmin = std::min(pmin, pv);
                            pmax = std::max(pmax, pv);
                        }
                        const auto st = read_stype(sg);
                        if (st != TWIST::SolutionTypes::regular) {
                            if (!bifs.empty()) {
                                bifs += ", ";
                            }
                            if (bcount < 4) {
                                bifs += fmt::format("{}@{}", magic_enum::enum_name(st), i);
                            }
                            bcount++;
                        }
                    }
                    free(p_arr);
                }
                if (std::isfinite(pmin) && std::isfinite(pmax)) {
                    prange = fmt::format("[{:.4g}, {:.4g}]", pmin, pmax);
                }
                if (bcount > 4) {
                    bifs += fmt::format(" (+{} more)", bcount - 4);
                }
            }
            if (bifs.empty()) {
                bifs = "-";
            }
            fmt::println("{:<22s} | {:<10s} | {:>6d} | {:>23s} | {:<11s} | {:<16s} | {}", br.name, TWIST::branch_type_name(br.type), (int)br.nsolutions, prange, stab_str, parent_str, bifs);
        }
        (void)ainfo;
    }

    void print_archive_metadata(const H5::H5File &h5_file, const TWIST::ArchiveInfo &ainfo, const std::vector<TWIST::BranchInfo> &branches, const std::vector<int> &sample_indices)
    {
        fmt::println(COLOR_CYAN "=== TWIST Archive Metadata ===" COLOR_RESET);
        fmt::println("format           : v{} ({})", (int)ainfo.format, (ainfo.format == TWIST::ArchiveFormat::multi_branch_v2) ? "multi-branch" : "legacy flat");
        fmt::println("file type        : {}", magic_enum::enum_name(ainfo.file_type));
        if (!ainfo.model_name.empty()) {
            fmt::println("model            : {} (set: '{}', node={}, np={})", ainfo.model_name, ainfo.parameter_set.empty() ? "-" : ainfo.parameter_set, ainfo.node, ainfo.np);
        }
        if (!ainfo.continuation_parameter.empty()) {
            fmt::println("cont. parameter  : {} (index {})", ainfo.continuation_parameter, ainfo.continuation_param_idx);
        }
        if (ainfo.base_spatial_period > 0.0) {
            fmt::println("base period L0   : {:.6g}", ainfo.base_spatial_period);
        }
        if (!ainfo.spec_path.empty()) {
            fmt::println("spec file        : {}", ainfo.spec_path);
        }
        if (!ainfo.directory.empty()) {
            fmt::println("ran in           : {}", ainfo.directory);
        }
        if (!ainfo.cmdline.empty()) {
            fmt::println("command line     : {}", ainfo.cmdline);
        }
        if (!ainfo.history.empty()) {
            fmt::println("history ({})      :", ainfo.history.size());
            for (size_t i = 0; i < ainfo.history.size(); i++) {
                const auto &e = ainfo.history[i];
                const bool diff_dir = !e.directory.empty() && e.directory != ainfo.directory;
                const std::string dir_suffix = diff_dir ? fmt::format("  (in {})", e.directory) : "";
                if (!e.timestamp.empty()) {
                    fmt::println("  [{}] {}  {}{}", i + 1, e.timestamp, e.cmdline, dir_suffix);
                }
                else {
                    fmt::println("  [{}] {}{}", i + 1, e.cmdline, dir_suffix);
                }
            }
        }

        if (!branches.empty()) {
            print_branch_table(h5_file, ainfo, branches);
            for (const auto &br : branches) {
                if (br.type == TWIST::BranchType::bifurcation_2p) {
                    std::string p2range = "-";
                    if (br.format == TWIST::ArchiveFormat::multi_branch_v2 && br.nsolutions > 0) {
                        H5::Group bg = TWIST::open_branch_group(h5_file, br);
                        if (bg.nameExists("summary") && bg.openGroup("summary").nameExists("parameter2")) {
                            H5::Group sg = bg.openGroup("summary");
                            double *p2v = nullptr;
                            size_t n2 = 0;
                            deserialize(sg, "parameter2", p2v, n2);
                            double lo = std::numeric_limits<double>::infinity();
                            double hi = -std::numeric_limits<double>::infinity();
                            for (size_t i = 0; i < n2; i++) {
                                lo = std::min(lo, p2v[i]);
                                hi = std::max(hi, p2v[i]);
                            }
                            free(p2v);
                            if (std::isfinite(lo) && std::isfinite(hi)) {
                                p2range = fmt::format("[{:.4g}, {:.4g}]", lo, hi);
                            }
                        }
                    }
                    fmt::println("\n2-Param '{}' ({}): {} vs {} ({}), gamma={:.4g}", br.name, br.bifurcation_type.empty() ? "fold" : br.bifurcation_type, br.parameter1_name, br.parameter2_name, p2range, br.bloch_gamma);
                }
                if (br.type == TWIST::BranchType::pulse) {
                    fmt::println("\nPulse branch '{}': boundary={} ({}), target eps=({:.6g}, {:.6g})", br.name, br.boundary_type.empty() ? "projection" : br.boundary_type, br.free_length ? "Free-L" : "Fixed-L", br.eps0_target, br.eps1_target);
                    if (br.nsolutions > 0) {
                        const int sidx = sample_indices.empty() ? 0 : std::clamp(sample_indices[0], 0, (int)br.nsolutions - 1);
                        H5::Group sols = TWIST::open_solutions_group(h5_file, br);
                        H5::Group sg = sols.openGroup(fmt::format("{}", sidx));
                        double dom_len = 0.0, d0 = 0.0, d1 = 0.0;
                        int ns = 0, nu = 0;
                        auto get_dbl = [&](const char *k, double &v) {
                            if (sg.attrExists(k)) {
                                read_attr<double>(sg, k, v);
                            }
                            else if (sg.nameExists(k)) {
                                deserialize(sg, k, v);
                            }
                        };
                        auto get_int = [&](const char *k, int &v) {
                            if (sg.attrExists(k)) {
                                read_attr<int>(sg, k, v);
                            }
                            else if (sg.nameExists(k)) {
                                deserialize(sg, k, v);
                            }
                        };
                        get_dbl("domain_length", dom_len);
                        get_dbl("eps0", d0);
                        get_dbl("eps1", d1);
                        get_int("ns", ns);
                        get_int("nu", nu);
                        fmt::println("  sol [{}]        : L={:.6g}, eps0={:.6g}, eps1={:.6g}, ns={}, nu={}", sidx, dom_len, d0, d1, ns, nu);
                    }
                }
            }
        }
    }
} // namespace

int InfoArgs::run()
{
    this->validate(true);
    verify_hdf5_file(file);

    H5::H5File h5_file(file, H5F_ACC_RDONLY);
    const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5_file);

    // Handle non-continuation legacy file types (spectrum, bifurcation_points, preprocess)
    if (ainfo.format == TWIST::ArchiveFormat::legacy_v1 && (ainfo.file_type == TWIST::FileType::spectrum || ainfo.file_type == TWIST::FileType::preprocess)) {
        const size_t ngroups = (size_t)get_number_of_solutions(h5_file);
        if (get_length) {
            fmt::println(COLOR_MAGENTA "There are {} entries in '{}'" COLOR_RESET, ngroups, file);
        }
        if (print_meta_data || !get_length) {
            print_archive_metadata(h5_file, ainfo, {}, {});
        }
        return 0;
    }

    const std::vector<TWIST::BranchInfo> all_branches = TWIST::list_branches(h5_file);
    std::optional<std::string> req_branch = branch.has_value() ? branch : hopf_branch;

    std::vector<TWIST::BranchInfo> selected;
    if (req_branch.has_value() && req_branch.value() != "all") {
        selected.push_back(TWIST::resolve_branch(h5_file, req_branch));
    }
    else {
        selected = all_branches;
    }

    const bool any_action = get_length || spectrum_info || floquet_info || show_params || print_meta_data;
    if (!any_action) {
        print_archive_metadata(h5_file, ainfo, selected, {});
        return 0;
    }

    if (get_length) {
        size_t total = 0;
        for (const auto &br : selected) {
            total += br.nsolutions;
        }
        fmt::println(COLOR_MAGENTA "'{}': {} branch(es), {} total solution(s)" COLOR_RESET, file, selected.size(), total);
        for (const auto &br : selected) {
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            const char *sub = (br.type == TWIST::BranchType::modulating) ? "floquet" : "spectrum";
            const int n_stab = count_subgroup(sols, br.nsolutions, sub);
            fmt::println(COLOR_MAGENTA "  {:<22s} ({:<10s}): {} solutions ({}: {}/{})" COLOR_RESET, br.name, TWIST::branch_type_name(br.type), br.nsolutions, sub, n_stab, br.nsolutions);
        }
    }

    if (spectrum_info) {
        for (const auto &br : selected) {
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            const std::vector<int> indices = compute_selected_indices(which_indices, br.nsolutions);
            if (selected.size() > 1) {
                fmt::println(COLOR_CYAN "=== Branch: {} ({}) ===" COLOR_RESET, br.name, TWIST::branch_type_name(br.type));
            }
            if (br.type == TWIST::BranchType::modulating) {
                print_floquet_info(sols, indices, (int)br.nsolutions, stype_filter, file);
            }
            else {
                print_spectrum_info(sols, indices, (int)br.nsolutions, stype_filter);
            }
        }
    }

    if (floquet_info && !spectrum_info) {
        bool any_mod = false;
        for (const auto &br : selected) {
            if (br.type != TWIST::BranchType::modulating) {
                continue;
            }
            any_mod = true;
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            const std::vector<int> indices = compute_selected_indices(which_indices, br.nsolutions);
            fmt::println(COLOR_CYAN "=== Modulating branch: {} ===" COLOR_RESET, br.name);
            print_floquet_info(sols, indices, (int)br.nsolutions, stype_filter, file);
        }
        if (!any_mod) {
            fmt::println(COLOR_YELLOW "No modulating/Hopf branches found in '{}'." COLOR_RESET, file);
        }
    }

    if (show_params) {
        for (const auto &br : selected) {
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            const std::vector<int> indices = compute_selected_indices(which_indices, br.nsolutions);
            if (selected.size() > 1) {
                fmt::println(COLOR_CYAN "=== Branch: {} ({}) ===" COLOR_RESET, br.name, TWIST::branch_type_name(br.type));
            }
            std::vector<std::string> param_names, hopf_fields;
            std::vector<int> param_indices;
            resolve_query_params(ainfo, br, which_params, param_names, param_indices, hopf_fields);
            if (br.type == TWIST::BranchType::modulating) {
                print_hopf_parameter_values(sols, indices, (int)br.nsolutions, param_names, param_indices, hopf_fields, stype_filter);
            }
            else {
                print_parameter_values(sols, indices, (int)br.nsolutions, param_names, param_indices, stype_filter);
            }
        }
    }

    if (print_meta_data) {
        const std::vector<int> sample_indices = (!selected.empty()) ? compute_selected_indices(which_indices, selected[0].nsolutions) : std::vector<int>{};
        print_archive_metadata(h5_file, ainfo, selected, sample_indices);
    }

    return 0;
}


void InfoArgs::welcome()
{
    fmt::println("Print info and branch summaries for a file generated by TWIST");
}
