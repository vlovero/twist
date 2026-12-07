#include "cli/cli_info.h"
#include "cli/colors.h"
#include "magic_enum.hpp"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <filesystem>
#include <numeric>

namespace
{
    std::string find_spec_file_from_meta(H5::Group &meta_group)
    {
        if (!meta_group.nameExists("cmdline")) {
            return "";
        }
        char *cmdline = nullptr;
        char *directory = nullptr;
        deserialize(meta_group, "cmdline", cmdline);
        if (meta_group.nameExists("directory")) {
            deserialize(meta_group, "directory", directory);
        }

        std::string found;
        const std::string cmdline_s = cmdline ? std::string(cmdline) : std::string();
        const std::string dir_s = directory ? std::string(directory) : std::string();
        free(cmdline);
        free(directory);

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
                found = try_candidate(tok);
                if (!found.empty()) {
                    return found;
                }
            }
        }
        if (tokens.size() > 2) {
            found = try_candidate(tokens[2]);
        }
        return found;
    }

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

    int count_floquet_computed(const H5::Group &root, size_t ngroups)
    {
        int count = 0;
        for (size_t k = 0; k < ngroups; k++) {
            if (root.nameExists(fmt::format("{}/floquet", k))) {
                count++;
            }
        }
        return count;
    }

    void count_hopf_solution_types(const H5::Group &root, size_t ngroups, int &n_torus, int &n_fold, int &n_pd, int &n_ns)
    {
        n_torus = 0;
        n_fold = 0;
        n_pd = 0;
        n_ns = 0;
        for (size_t k = 0; k < ngroups; k++) {
            H5::Group sg = root.openGroup(fmt::format("{}", k));
            if (!sg.nameExists("stype")) {
                continue;
            }
            uint64_t st = 0;
            deserialize(sg, "stype", st);
            switch ((TWIST::SolutionTypes)st) {
            case TWIST::SolutionTypes::torusPoint:
                n_torus++;
                break;
            case TWIST::SolutionTypes::foldPeriodic:
                n_fold++;
                break;
            case TWIST::SolutionTypes::periodDoubling:
                n_pd++;
                break;
            case TWIST::SolutionTypes::neimarkSacker:
                n_ns++;
                break;
            default:
                break;
            }
        }
    }

    void print_hopf_target_metadata(const H5::Group &root, const std::string &branch_name)
    {
        H5::Group meta = root.openGroup("meta_data");
        char *cmdline = nullptr;
        char *directory = nullptr;
        if (meta.nameExists("cmdline")) {
            deserialize(meta, "cmdline", cmdline);
        }
        if (meta.nameExists("directory")) {
            deserialize(meta, "directory", directory);
        }
        int source_index = -1;
        if (meta.nameExists("source_index")) {
            deserialize(meta, "source_index", source_index);
        }

        const size_t nsol = (size_t)get_number_of_solutions(root);
        const int n_floquet = count_floquet_computed(root, nsol);
        int n_torus = 0, n_fold = 0, n_pd = 0, n_ns = 0;
        count_hopf_solution_types(root, nsol, n_torus, n_fold, n_pd, n_ns);

        fmt::println("file type        : hopf_continuation");
        if (!branch_name.empty()) {
            fmt::println("branch           : {}", branch_name);
        }
        if (source_index >= 0) {
            fmt::println("source index     : {}", source_index);
        }
        if (directory) {
            fmt::println("ran in           : {}", directory);
        }
        if (cmdline) {
            fmt::println("command line     : {}", cmdline);
        }

        if (root.nameExists("basic_info")) {
            H5::Group basic = root.openGroup("basic_info");
            char *model_name = nullptr;
            size_t node = 0, np = 0, nstages = 0, ncol_time = 0;
            double half_L = 0.0;
            int pmask[2] = { 0, 1 };
            if (basic.nameExists("name")) {
                deserialize(basic, "name", model_name);
            }
            if (basic.nameExists("node")) {
                deserialize(basic, "node", node);
            }
            if (basic.nameExists("np")) {
                deserialize(basic, "np", np);
            }
            if (basic.nameExists("nstages")) {
                deserialize(basic, "nstages", nstages);
            }
            if (basic.nameExists("ncol_time")) {
                deserialize(basic, "ncol_time", ncol_time);
            }
            if (basic.nameExists("spatial_period")) {
                deserialize(basic, "spatial_period", half_L);
            }
            if (basic.nameExists("pmask")) {
                deserialize(basic, "pmask", pmask);
            }

            if (model_name) {
                fmt::println("model            : {}", model_name);
                free(model_name);
            }
            fmt::println("state dim (node) : {}", node);
            fmt::println("spatial stages   : {}", nstages);
            fmt::println("temporal stages  : {}", ncol_time);
            fmt::println("spatial period L : {}", 2.0 * half_L);
            fmt::println("pmask            : [c=0, alpha={}] (np={})", pmask[1], np);
        }

        fmt::println("solutions        : {}", nsol);
        fmt::println("floquet spectra  : {}/{}", n_floquet, nsol);
        if (n_torus || n_fold || n_pd || n_ns) {
            fmt::println("bifurcations     : torusPoint={}, foldPeriodic={}, periodDoubling={}, neimarkSacker={}", n_torus, n_fold, n_pd, n_ns);
        }

        free(cmdline);
        free(directory);
    }

    bool is_hopf_scalar_field(const std::string &name)
    {
        return (name == "T") || (name == "amplitude") || (name == "norm_l2") || (name == "nt") || (name == "spatial_nodes");
    }

    void resolve_hopf_params(H5::Group &root, const std::vector<std::string> &requested_params, std::vector<std::string> &out_param_names, std::vector<int> &out_param_indices, std::vector<std::string> &out_hopf_fields)
    {
        out_param_names.clear();
        out_param_indices.clear();
        out_hopf_fields.clear();

        H5::Group meta = root.openGroup("meta_data");
        const std::string spec_file = find_spec_file_from_meta(meta);
        std::vector<std::string> params;
        if (!spec_file.empty()) {
            fmt::println("spec file: {}", spec_file);
            simdjson::dom::parser parser;
            simdjson::dom::element doc = parser.load(spec_file);
            params = entry_to_list<std::string>("params", doc, false);
        }

        int pmask[2] = { 0, 1 };
        size_t np = 0;
        if (root.nameExists("basic_info")) {
            H5::Group basic = root.openGroup("basic_info");
            if (basic.nameExists("pmask")) {
                deserialize(basic, "pmask", pmask);
            }
            if (basic.nameExists("np")) {
                deserialize(basic, "np", np);
            }
        }

        std::vector<std::string> query = requested_params;
        if (query.empty()) {
            query.emplace_back("c");
            if (!params.empty()) {
                for (const auto &pname : params) {
                    query.emplace_back(pname);
                }
            }
            else if (pmask[1] > 0 && (size_t)pmask[1] + 1 < np) {
                query.emplace_back(fmt::format("param{}", pmask[1]));
            }
            query.emplace_back("sps");
            query.emplace_back("T");
            query.emplace_back("amplitude");
            query.emplace_back("norm_l2");
            query.emplace_back("nt");
            query.emplace_back("spatial_nodes");
        }

        for (const auto &pname : query) {
            if (is_hopf_scalar_field(pname)) {
                out_hopf_fields.emplace_back(pname);
                continue;
            }
            if (pname == "c") {
                out_param_names.emplace_back("c");
                out_param_indices.emplace_back(0);
                continue;
            }
            if (pname == "sps" || pname == "spatial_period_scale") {
                if (!params.empty()) {
                    out_param_names.emplace_back(pname);
                    out_param_indices.emplace_back((int)params.size() + 1);
                }
                else if (np > 1) {
                    out_param_names.emplace_back(pname);
                    out_param_indices.emplace_back((int)np - 1);
                }
                else {
                    throw std::runtime_error("cannot determine parameter index for 'sps'");
                }
                continue;
            }
            if (!params.empty()) {
                auto loc = std::find(params.begin(), params.end(), pname);
                if (loc == params.end()) {
                    throw std::runtime_error(fmt::format("'{}' is not a valid parameter or Hopf field name", pname));
                }
                out_param_names.emplace_back(pname);
                out_param_indices.emplace_back(1 + (int)(loc - params.begin()));
            }
            else if (pname == fmt::format("param{}", pmask[1])) {
                out_param_names.emplace_back(pname);
                out_param_indices.emplace_back(pmask[1]);
            }
            else {
                throw std::runtime_error(fmt::format("spec file not found to resolve parameter '{}'", pname));
            }
        }
    }

    void run_hopf_target_info(H5::Group &root, const std::string &display_label, const std::string &branch_name, const std::string &file_path, const InfoArgs &args)
    {
        const size_t ngroups = (size_t)get_number_of_solutions(root);
        const std::vector<int> indices = compute_selected_indices(args.which_indices, ngroups);

        if (args.get_length) {
            const int n_floq = count_floquet_computed(root, ngroups);
            fmt::println(COLOR_MAGENTA "There are {} modulating wave solutions in '{}' (floquet: {}/{})" COLOR_RESET, ngroups, display_label, n_floq, ngroups);
        }
        if (args.floquet_info || args.spectrum_info) {
            print_floquet_info(root, indices, (int)ngroups, args.stype_filter, file_path);
        }
        if (args.show_params) {
            std::vector<std::string> param_names, hopf_fields;
            std::vector<int> param_indices;
            resolve_hopf_params(root, args.which_params, param_names, param_indices, hopf_fields);
            print_hopf_parameter_values(root, indices, (int)ngroups, param_names, param_indices, hopf_fields, args.stype_filter);
        }
        if (args.print_meta_data) {
            print_hopf_target_metadata(root, branch_name);
        }
    }
} // namespace

int InfoArgs::run()
{
    this->validate(true);

    verify_hdf5_file(file);

    H5::H5File h5_file(file, H5F_ACC_RDONLY);
    TWIST::FileType file_type;
    H5::Group group = h5_file.openGroup("meta_data");
    deserialize(group, "file_type", file_type);

    if (file_type == TWIST::FileType::hopf_continuation) {
        H5::Group root = h5_file.openGroup("/");
        run_hopf_target_info(root, file, "", file, *this);
        return 0;
    }

    if (hopf_branch) {
        std::vector<std::string> all_branches = get_hopf_branch_names(h5_file);
        if (all_branches.empty()) {
            fmt::println(COLOR_RED "No Hopf branches found in '{}' under /hopf_branches." COLOR_RESET, file);
            return 1;
        }
        std::vector<std::string> selected;
        const std::string &req = hopf_branch.value();
        if (req == "all") {
            selected = all_branches;
        }
        else if (std::find(all_branches.begin(), all_branches.end(), req) != all_branches.end()) {
            selected.push_back(req);
        }
        else if (std::find(all_branches.begin(), all_branches.end(), fmt::format("from_{}", req)) != all_branches.end()) {
            selected.push_back(fmt::format("from_{}", req));
        }
        else {
            fmt::println(COLOR_RED "Hopf branch '{}' not found in '{}'. Available branches:" COLOR_RESET, req, file);
            for (const auto &bname : all_branches) {
                H5::Group bg = h5_file.openGroup(fmt::format("hopf_branches/{}", bname));
                fmt::println("  {} ({} solutions)", bname, get_number_of_solutions(bg));
            }
            return 1;
        }

        for (size_t bi = 0; bi < selected.size(); bi++) {
            const std::string &bname = selected[bi];
            const std::string bpath = fmt::format("hopf_branches/{}", bname);
            H5::Group bg = h5_file.openGroup(bpath);
            if (selected.size() > 1) {
                fmt::println(COLOR_CYAN "=== Hopf branch: {} ===" COLOR_RESET, bname);
            }
            run_hopf_target_info(bg, fmt::format("{}:/{}", file, bpath), bname, file, *this);
        }
        return 0;
    }

    size_t ngroups = get_number_of_solutions(h5_file);
    std::vector<int> indices = compute_selected_indices(which_indices, ngroups);

    if (get_length) {
        if (file_type == TWIST::FileType::continuation || file_type == TWIST::FileType::pulse_continuation) {
            fmt::println(COLOR_MAGENTA "There are {} solutions in '{}'" COLOR_RESET, ngroups, file);
            for (const auto &bname : get_hopf_branch_names(h5_file)) {
                H5::Group bg = h5_file.openGroup(fmt::format("hopf_branches/{}", bname));
                const size_t nb = (size_t)get_number_of_solutions(bg);
                const int n_floq = count_floquet_computed(bg, nb);
                fmt::println(COLOR_MAGENTA "  hopf branch '{}': {} solutions (floquet: {}/{})" COLOR_RESET, bname, nb, n_floq, nb);
            }
        }
        else if (file_type == TWIST::FileType::spectrum) {
            fmt::println(COLOR_MAGENTA "There are {} spectra in '{}'" COLOR_RESET, ngroups, file);
        }
        else if (file_type == TWIST::FileType::bifurcation_points) {
            fmt::println(COLOR_MAGENTA "There are {} bifurcation points in '{}'" COLOR_RESET, ngroups, file);
        }
    }
    if (spectrum_info && (file_type == TWIST::FileType::continuation)) {
        print_spectrum_info(h5_file, indices, (int)ngroups, stype_filter);
    }
    if (floquet_info) {
        const auto branches = get_hopf_branch_names(h5_file);
        if (branches.empty()) {
            fmt::println(COLOR_YELLOW "No Hopf branches found in '{}' under /hopf_branches." COLOR_RESET, file);
        }
        else {
            for (const auto &bname : branches) {
                const std::string bpath = fmt::format("hopf_branches/{}", bname);
                H5::Group bg = h5_file.openGroup(bpath);
                const size_t nb = (size_t)get_number_of_solutions(bg);
                const std::vector<int> b_indices = compute_selected_indices(which_indices, nb);
                fmt::println(COLOR_CYAN "=== Hopf branch: {} ===" COLOR_RESET, bname);
                print_floquet_info(bg, b_indices, (int)nb, stype_filter, file);
            }
        }
    }
    if (show_params && (file_type == TWIST::FileType::continuation || file_type == TWIST::FileType::pulse_continuation || file_type == TWIST::FileType::bifurcation_points)) {
        int parnum;
        std::vector<int> pindices;
        const std::string spec_file = find_spec_file_from_meta(group);
        if (spec_file.empty()) {
            throw std::runtime_error(fmt::format("could not locate JSON model spec file from metadata in '{}'", file));
        }
        fmt::println("spec file: {}", spec_file);

        // extract parameter names
        simdjson::dom::parser parser;
        simdjson::dom::element doc = parser.load(spec_file);
        auto params = entry_to_list<std::string>("params", doc, false);

        if (which_params.empty()) {
            which_params = { "c" };
            for (const auto &pname : params) {
                which_params.emplace_back(pname);
            }
            which_params.emplace_back("sps");
#if TEST_WAVE_NUMBER_PARAM
            which_params.emplace_back("wave_number");
#endif
        }

        // get indices of parameters
        for (const auto &parameter : which_params) {
            auto loc = std::find(params.begin(), params.end(), parameter);
            if ((parameter == "sps") || (parameter == "spatial_period_scale")) {
                parnum = params.size() + 1;
            }
            else if (parameter == "c") {
                parnum = 0;
            }
#if TEST_WAVE_NUMBER_PARAM
            else if (parameter == "wave_number") {
                parnum = params.size() + 2;
            }
#endif
            else if (loc == params.end()) {
                throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", parameter));
            }
            else {
                parnum = 1 + (loc - params.begin());
            }
            pindices.emplace_back(parnum);
        }
        print_parameter_values(h5_file, indices, (int)ngroups, which_params, pindices, stype_filter);
    }

    if (print_meta_data) {
        // TWIST::FileType::continuation, TWIST::FileType::preprocess, TWIST::FileType::bifurcation_points, TWIST::FileType::spectrum
        char *cmdline = nullptr;
        char *directory = nullptr;
        deserialize(group, "cmdline", cmdline);
        deserialize(group, "directory", directory);
        if (file_type == TWIST::FileType::continuation) {
            fmt::println("file type    : continuation");
            fmt::println("ran in       : {}", directory);
            fmt::println("command line : {}", cmdline);
            const auto branches = get_hopf_branch_names(h5_file);
            if (!branches.empty()) {
                fmt::println("hopf branches: {}", branches.size());
                for (const auto &bname : branches) {
                    H5::Group bg = h5_file.openGroup(fmt::format("hopf_branches/{}", bname));
                    const size_t nb = (size_t)get_number_of_solutions(bg);
                    const int n_floq = count_floquet_computed(bg, nb);
                    int n_torus = 0, n_fold = 0, n_pd = 0, n_ns = 0;
                    count_hopf_solution_types(bg, nb, n_torus, n_fold, n_pd, n_ns);
                    fmt::println("  - {}: {} solutions, floquet={}/{}, bifs(fold={}, pd={}, ns={})", bname, nb, n_floq, nb, n_fold, n_pd, n_ns);
                }
            }
        }
        else if (file_type == TWIST::FileType::pulse_continuation) {
            fmt::println("file type    : pulse continuation");
            fmt::println("ran in       : {}", directory);
            fmt::println("command line : {}", cmdline);
            if (h5_file.nameExists("basic_info")) {
                H5::Group basic = h5_file.openGroup("basic_info");
                char *btype = nullptr;
                int free_len_flag = 1;
                double eps0_target = 0.0, eps1_target = 0.0;
                if (basic.nameExists("boundary_type")) {
                    deserialize(basic, "boundary_type", btype);
                }
                if (basic.nameExists("free_length")) {
                    deserialize(basic, "free_length", free_len_flag);
                }
                if (basic.nameExists("eps0_target")) {
                    deserialize(basic, "eps0_target", eps0_target);
                }
                if (basic.nameExists("eps1_target")) {
                    deserialize(basic, "eps1_target", eps1_target);
                }
                fmt::println("boundary     : {} ({})", btype ? btype : "projection", free_len_flag ? "Free-L" : "Fixed-L");
                if (free_len_flag) {
                    fmt::println("target eps   : eps0={:.6g}, eps1={:.6g}", eps0_target, eps1_target);
                }
                free(btype);
            }
            if (ngroups > 0 && h5_file.nameExists("0")) {
                const int sidx = indices.empty() ? 0 : std::clamp(indices[0], 0, (int)ngroups - 1);
                H5::Group sg = h5_file.openGroup(fmt::format("{}", sidx));
                double dom_len = 0.0, d0 = 0.0, d1 = 0.0;
                int ns = 0, nu = 0;
                if (sg.nameExists("domain_length")) {
                    deserialize(sg, "domain_length", dom_len);
                }
                if (sg.nameExists("eps0")) {
                    deserialize(sg, "eps0", d0);
                }
                if (sg.nameExists("eps1")) {
                    deserialize(sg, "eps1", d1);
                }
                if (sg.nameExists("ns")) {
                    deserialize(sg, "ns", ns);
                }
                if (sg.nameExists("nu")) {
                    deserialize(sg, "nu", nu);
                }
                fmt::println("sol [{}]     : L={:.6g}, eps0={:.6g}, eps1={:.6g}, ns={}, nu={}", sidx, dom_len, d0, d1, ns, nu);
            }
        }
        else if (file_type == TWIST::FileType::spectrum) {
            fmt::println("file type    : spectrum");
            fmt::println("command line : {}", cmdline);
        }
        else if (file_type == TWIST::FileType::bifurcation_points) {
            fmt::println("file type    : bifurcation points");
            fmt::println("command line : {}", cmdline);
        }
        else if (file_type == TWIST::FileType::preprocess) {
            fmt::println("file type    : preprocess");
            fmt::println("ran in       : {}", directory);
            fmt::println("command line : {}", cmdline);
        }
        free(cmdline);
        free(directory);
    }
    return 0;
}


void InfoArgs::welcome()
{
    fmt::println("Print info about a file generated by TWIST");
}