#include "cli/cli_tools.h"
#include "cli/colors.h"
#include "collocator.h"
#include "fmt/core.h"
#include "fmt/ranges.h"
#include "h5_archive.h"
#include "serialize.h"
#include "tools/helpers.h"
#include "tools/insert.h"
#include "tools/refine.h"

#include <algorithm>
#include <filesystem>
#include <numeric>
#include <set>

namespace
{
    std::pair<std::string, std::optional<std::string>> split_path_and_branch(const std::string &spec)
    {
        if (std::filesystem::exists(spec)) {
            return { spec, std::nullopt };
        }
        const size_t colon = spec.rfind(':');
        if (colon != std::string::npos) {
            const std::string p = spec.substr(0, colon);
            const std::string b = spec.substr(colon + 1);
            if (!p.empty() && !b.empty() && std::filesystem::exists(p)) {
                return { p, b };
            }
        }
        return { spec, std::nullopt };
    }

    template <const char delimiter>
    void export_branch_solution_to_delimited(const H5::H5File &file, const TWIST::BranchInfo &br, const int raw_index, const std::filesystem::path &path)
    {
        if (br.nsolutions == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' has 0 solutions to export", br.name));
        }
        const int nsol = (int)br.nsolutions;
        const int index = ((raw_index % nsol) + nsol) % nsol;
        const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(file);
        const size_t node = ainfo.node;
        const char delim_str[2] = { delimiter, '\0' };

        H5::Group sols = TWIST::open_solutions_group(file, br);
        H5::Group sg = sols.openGroup(fmt::format("{}", index));

        std::vector<double> x_vec;
        std::vector<double> u_vec;
        size_t npts = 0;

        if (br.type == TWIST::BranchType::modulating) {
            double *kymo = nullptr;
            size_t kymo_total = 0;
            deserialize(sg, "kymograph", kymo, kymo_total);
            H5::DataSet ds = sg.openDataSet("kymograph");
            hsize_t dims[3] = { 0, 0, 0 };
            ds.getSpace().getSimpleExtentDims(dims);
            const size_t nx = (size_t)dims[1];
            const size_t ncomp = (size_t)dims[2];
            npts = nx;
            u_vec.assign(kymo, kymo + nx * ncomp);
            free(kymo);

            if (sg.nameExists("x_kymo")) {
                double *xk = nullptr;
                size_t nxk = 0;
                deserialize(sg, "x_kymo", xk, nxk);
                x_vec.assign(xk, xk + nxk);
                free(xk);
            }
            else {
                double *p_arr = nullptr;
                size_t np_len = 0;
                deserialize(sg, "p", p_arr, np_len);
                const double L = (np_len > 0) ? (ainfo.base_spatial_period * p_arr[np_len - 1]) : ainfo.base_spatial_period;
                free(p_arr);
                x_vec.resize(nx);
                for (size_t j = 0; j < nx; j++) {
                    x_vec[j] = (nx > 1) ? (L * (double)j / (double)(nx - 1)) : 0.0;
                }
            }
            fmt::println(COLOR_CYAN "[export] Exporting tau=0 spatial slice ({} points, {} components) of modulating wave {}[{}] to '{}'" COLOR_RESET, npts, ncomp, br.name, index, path.string());
        }
        else if (br.format == TWIST::ArchiveFormat::multi_branch_v2) {
            double *x_buf = nullptr;
            double *u_buf = nullptr;
            size_t nx_len = 0, nu_len = 0;
            deserialize(sg, "x", x_buf, nx_len);
            deserialize(sg, "u", u_buf, nu_len);
            npts = nx_len;
            x_vec.assign(x_buf, x_buf + nx_len);
            u_vec.assign(u_buf, u_buf + nu_len);
            free(x_buf);
            free(u_buf);
        }
        else {
            // Legacy v1 periodic, standing, or pulse branch — reconstruct physical x and u without needing compiled .so
            size_t nnodes = 0;
            double *t = nullptr;
            double *state_curr = nullptr;
            double *p_arr = nullptr;
            size_t np_len = 0;
            deserialize(sg, "nnodes", nnodes);
            deserialize(sg, "t", t);
            deserialize(sg, "state_curr", state_curr);
            deserialize(sg, "p", p_arr, np_len);

            double L = (np_len > 0) ? (ainfo.base_spatial_period * p_arr[np_len - 1]) : ainfo.base_spatial_period;
            if (sg.nameExists("domain_length")) {
                deserialize(sg, "domain_length", L);
            }
            TWIST::reconstruct_collocation_grid(t, nnodes, br.nstages, L, x_vec);
            npts = x_vec.size();
            u_vec.assign(state_curr, state_curr + npts * node);

            free(t);
            free(state_curr);
            free(p_arr);
        }

        check_export_path(path);
        FILE *out_file = fopen(path.string().c_str(), "w");
        if (!out_file) {
            throw std::runtime_error(fmt::format("Could not open '{}' for writing", path.string()));
        }

        const size_t ncols = (npts > 0) ? (u_vec.size() / npts) : node;
        for (size_t i = 0; i < npts; i++) {
            fmt::println(out_file, "{:.15e}{}{:.15e}", x_vec[i], delimiter, fmt::join(&u_vec[i * ncols], &u_vec[(i + 1) * ncols], delim_str));
        }
        fclose(out_file);
        fmt::println(COLOR_GREEN "Exported {}[{}] ({} points, {} columns) to '{}'" COLOR_RESET, br.name, index, npts, ncols + 1, path.string());
    }

    auto export_to_csv = export_branch_solution_to_delimited<','>;
    auto export_to_tsv = export_branch_solution_to_delimited<'\t'>;
    auto export_to_dat = export_branch_solution_to_delimited<' '>;
} // namespace


int ToolsArgs::run()
{
    this->validate(true);
    verify_hdf5_file(file);

    bool recorded_history = false;
    bool mutated_file = false;

    // 1. Explicit or automatic v1 -> v2 upgrade when needed
    if (upgrade || !branches_to_add.empty() || rename_branch.has_value()) {
        bool was_v1 = false;
        {
            H5::H5File h5_chk(file, H5F_ACC_RDONLY);
            was_v1 = (TWIST::detect_archive_format(h5_chk) == TWIST::ArchiveFormat::legacy_v1);
        }
        TWIST::upgrade_v1_to_v2(file, false);
        if (was_v1) {
            recorded_history = true;
        }
    }

    // 2. Archive-level branch management operations (--add-branch, --remove-branch, --rename-branch)
    if (!branches_to_add.empty()) {
        H5::H5File h5_dst(file, H5F_ACC_RDWR);
        const TWIST::ArchiveInfo dst_info = TWIST::read_archive_info(h5_dst);

        if (branch_name.has_value() && branches_to_add.size() > 1) {
            throw std::runtime_error("--branch-name can only be used when adding a single branch with --add-branch");
        }

        for (const auto &raw_spec : branches_to_add) {
            const auto [src_path, src_branch_req] = split_path_and_branch(raw_spec);
            verify_hdf5_file(src_path);
            H5::H5File h5_src(src_path, H5F_ACC_RDONLY);
            const TWIST::ArchiveInfo src_info = TWIST::read_archive_info(h5_src);

            try {
                TWIST::verify_model_and_param_compatibility(dst_info, src_info, true);
            }
            catch (const std::runtime_error &e) {
                throw std::runtime_error(fmt::format("Could not add branch from '{}' to '{}': {}", src_path, file, e.what()));
            }

            std::vector<TWIST::BranchInfo> src_branches;
            if (src_branch_req.has_value()) {
                src_branches.push_back(TWIST::resolve_branch(h5_src, src_branch_req));
            }
            else {
                src_branches = TWIST::list_branches(h5_src);
            }
            if (src_branches.empty()) {
                throw std::runtime_error(fmt::format("No branches found in '{}'", src_path));
            }
            if (branch_name.has_value() && src_branches.size() > 1) {
                throw std::runtime_error(fmt::format("Source '{}' has {} branches; specify '<path>:<src_branch>' when using --branch-name", src_path, src_branches.size()));
            }

            for (const auto &sbr : src_branches) {
                std::string dst_bname;
                if (branch_name.has_value()) {
                    dst_bname = branch_name.value();
                    if (h5_dst.nameExists("branches") && h5_dst.openGroup("branches").nameExists(dst_bname)) {
                        throw std::runtime_error(fmt::format("Branch '{}' already exists in '{}'", dst_bname, file));
                    }
                }
                else {
                    dst_bname = TWIST::allocate_unique_branch_name(h5_dst, sbr.name, sbr.type);
                }

                TWIST::copy_branch_to_v2(h5_src, sbr, h5_dst, dst_bname);
                mutated_file = true;
                fmt::println(COLOR_GREEN "Added branch '{}' ({}, {} solutions) from '{}' into '{}'" COLOR_RESET, dst_bname, TWIST::branch_type_name(sbr.type), sbr.nsolutions, src_path, file);
            }
        }
        h5_dst.flush(H5F_SCOPE_GLOBAL);
        h5_dst.close();
    }

    if (!branches_to_remove.empty()) {
        H5::H5File h5_file(file, H5F_ACC_RDWR);
        const TWIST::ArchiveFormat fmt_ver = TWIST::detect_archive_format(h5_file);
        for (const auto &bname : branches_to_remove) {
            if (fmt_ver == TWIST::ArchiveFormat::multi_branch_v2) {
                if (!h5_file.nameExists("branches") || !h5_file.openGroup("branches").nameExists(bname)) {
                    fmt::println(COLOR_YELLOW "[WARNING]: Branch '{}' not found in '{}'" COLOR_RESET, bname, file);
                    continue;
                }
                h5_file.openGroup("branches").unlink(bname);
                mutated_file = true;
                fmt::println(COLOR_GREEN "Removed branch '{}' from '{}'" COLOR_RESET, bname, file);
            }
            else {
                if (h5_file.nameExists("hopf_branches") && h5_file.openGroup("hopf_branches").nameExists(bname)) {
                    h5_file.openGroup("hopf_branches").unlink(bname);
                    fmt::println(COLOR_GREEN "Removed Hopf branch '{}' from '{}'" COLOR_RESET, bname, file);
                }
                else {
                    fmt::println(COLOR_YELLOW "[WARNING]: Branch '{}' not found in legacy v1 file '{}'" COLOR_RESET, bname, file);
                }
            }
        }
        h5_file.flush(H5F_SCOPE_GLOBAL);
        h5_file.close();
    }

    if (rename_branch.has_value()) {
        if (rename_branch.value().size() != 2) {
            throw std::runtime_error("--rename-branch expects exactly two arguments: <old_name> <new_name>");
        }
        const std::string &old_name = rename_branch.value()[0];
        const std::string &new_name = rename_branch.value()[1];
        H5::H5File h5_file(file, H5F_ACC_RDWR);
        H5::Group bgrp = h5_file.openGroup("branches");
        if (!bgrp.nameExists(old_name)) {
            throw std::runtime_error(fmt::format("Branch '{}' not found in '{}'", old_name, file));
        }
        if (bgrp.nameExists(new_name)) {
            throw std::runtime_error(fmt::format("Branch '{}' already exists in '{}'", new_name, file));
        }
        bgrp.move(old_name, new_name);
        // Update parent_branch references in sibling branches
        for (const auto &bi : TWIST::list_branches(h5_file)) {
            if (bi.parent_branch == old_name) {
                H5::Group sib = h5_file.openGroup(bi.group_path);
                write_attr_str(sib, "parent_branch", new_name);
            }
        }
        fmt::println(COLOR_GREEN "Renamed branch '{}' -> '{}' in '{}'" COLOR_RESET, old_name, new_name, file);
        mutated_file = true;
        h5_file.flush(H5F_SCOPE_GLOBAL);
        h5_file.close();
    }

    const bool has_branch_scoped_op = prune || reverse || !files_to_append.empty() || file_to_insert.has_value() || flip_direction || refine_between.has_value() || export_solutions.has_value();
    if (!has_branch_scoped_op) {
        if (mutated_file && !recorded_history) {
            TWIST::append_v2_history(file);
        }
        return 0;
    }

    // 3. Branch-scoped operations
    H5::PropList object_copy_prop = H5::PropList::DEFAULT;
    H5::PropList link_creation_prop = H5::PropList::DEFAULT;

    const bool need_write = prune || reverse || !files_to_append.empty() || file_to_insert.has_value() || flip_direction || refine_between.has_value();
    H5::H5File h5_file(file, need_write ? H5F_ACC_RDWR : H5F_ACC_RDONLY);
    const TWIST::ArchiveInfo dst_info = TWIST::read_archive_info(h5_file);
    TWIST::BranchInfo br = TWIST::resolve_branch(h5_file, branch);
    H5::Group sols_grp = TWIST::open_solutions_group(h5_file, br);

    size_t ngroups = br.nsolutions;
    std::vector<int> indices{ parse_indices_and_slices(which_indices, (int)ngroups) };
    std::vector<int> all_indices(ngroups);
    std::iota(all_indices.begin(), all_indices.end(), 0);

    bool summary_dirty = false;

    if (prune) {
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        ptrdiff_t offset = 0;
        for (ptrdiff_t i = 0; i < (ptrdiff_t)indices.size(); i++) {
            if ((indices[i] < 0) || (ngroups <= (size_t)indices[i])) {
                fmt::println(COLOR_YELLOW "[WARNING]: Solution index {} is not present in {}:{} which only has {} solutions" COLOR_RESET, indices[i], file, br.name, ngroups);
                continue;
            }
            sols_grp.unlink(fmt::format("{}", indices[i]));
            fmt::println(COLOR_GREEN "Successfully removed solution {} from {}:{}" COLOR_RESET, indices[i], file, br.name);
            all_indices.erase(all_indices.begin() + indices[i] - offset);
            offset++;
        }

        for (ptrdiff_t i = 0; i < (ptrdiff_t)all_indices.size(); i++) {
            if (all_indices[i] != i) {
                sols_grp.move(fmt::format("{}", all_indices[i]), fmt::format("{}", i));
            }
        }
        ngroups = all_indices.size();
        br.nsolutions = ngroups;
        summary_dirty = true;
    }

    if (reverse) {
        for (ptrdiff_t i = 0; i < ((ptrdiff_t)all_indices.size() / 2); i++) {
            const auto name1 = fmt::format("{}", i);
            const auto name2 = fmt::format("{}", all_indices.size() - 1 - i);
            sols_grp.move(name1, "tmp");
            sols_grp.move(name2, name1);
            sols_grp.move("tmp", name2);
        }
        summary_dirty = true;
    }

    for (const auto &raw_append : files_to_append) {
        const auto [src_path, src_branch_req] = split_path_and_branch(raw_append);
        verify_hdf5_file(src_path);

        H5::H5File h5_file_other(src_path, H5F_ACC_RDONLY);
        const TWIST::ArchiveInfo src_info = TWIST::read_archive_info(h5_file_other);
        const TWIST::BranchInfo other_br = TWIST::resolve_branch(h5_file_other, src_branch_req);

        try {
            TWIST::verify_model_and_param_compatibility(dst_info, src_info, true);
            if (br.type != other_br.type) {
                throw std::runtime_error(fmt::format("branch type mismatch ('{}' vs '{}')", TWIST::branch_type_name(br.type), TWIST::branch_type_name(other_br.type)));
            }
            if (br.nstages != other_br.nstages) {
                throw std::runtime_error(fmt::format("collocation stages mismatch ({} vs {}) — use --add-branch to keep as a separate branch", br.nstages, other_br.nstages));
            }
            if (br.format != other_br.format) {
                throw std::runtime_error("archive format mismatch (upgrade legacy v1 file with --upgrade first)");
            }
        }
        catch (const std::runtime_error &e) {
            fmt::println(COLOR_YELLOW "[WARNING]: Could not append {} to {}:{}: {}" COLOR_RESET, src_path, file, br.name, e.what());
            continue;
        }

        H5::Group other_sols = TWIST::open_solutions_group(h5_file_other, other_br);
        for (size_t i = 0; i < other_br.nsolutions; i++) {
            const std::string name1 = fmt::format("{}", i);
            const std::string name2 = fmt::format("{}", i + ngroups);
            herr_t status = H5Ocopy(other_sols.getId(), name1.c_str(), sols_grp.getId(), name2.c_str(), object_copy_prop.getId(), link_creation_prop.getId());
            if (status < 0) {
                throw std::runtime_error(fmt::format("copying {}/{} to {}:{}/{} failed", src_path, i, file, br.name, i + ngroups));
            }
        }
        ngroups += other_br.nsolutions;
        br.nsolutions = ngroups;
        summary_dirty = true;
    }

    if (file_to_insert) {
        const auto [src_path, src_branch_req] = split_path_and_branch(file_to_insert.value());
        verify_hdf5_file(src_path);
        H5::H5File h5_file_other(src_path, H5F_ACC_RDONLY);
        const TWIST::ArchiveInfo src_info = TWIST::read_archive_info(h5_file_other);
        const TWIST::BranchInfo other_br = TWIST::resolve_branch(h5_file_other, src_branch_req);
        try {
            TWIST::verify_model_and_param_compatibility(dst_info, src_info, true);
        }
        catch (const std::runtime_error &e) {
            throw std::runtime_error(fmt::format("Could not insert {} into {}:{}: {}", src_path, file, br.name, e.what()));
        }
        insert_data(h5_file, br, h5_file_other, other_br);
        br.nsolutions = (size_t)get_number_of_solutions(sols_grp);
        ngroups = br.nsolutions;
    }

    if (flip_direction) {
        double *buffer = nullptr;
        size_t size = 0;
        for (ptrdiff_t i = 0; i < (ptrdiff_t)indices.size(); i++) {
            if ((indices[i] < 0) || (ngroups <= (size_t)indices[i])) {
                fmt::println(COLOR_YELLOW "[WARNING]: Solution index {} is not present in {}:{} which only has {} solutions" COLOR_RESET, indices[i], file, br.name, ngroups);
                continue;
            }
            H5::Group sg = sols_grp.openGroup(fmt::format("{}", indices[i]));
            H5::Group target_grp = (br.format == TWIST::ArchiveFormat::multi_branch_v2 && sg.nameExists("solver")) ? sg.openGroup("solver") : sg;
            deserialize(target_grp, "nullspacev", buffer, size);
            for (size_t k = 0; k < size; k++) {
                buffer[k] = -buffer[k];
            }
            target_grp.unlink("nullspacev");
            serialize<double, 1>(target_grp, "nullspacev", buffer, { size });
            fmt::println(COLOR_GREEN "Successfully flipped direction for solution {} in {}:{}" COLOR_RESET, indices[i], file, br.name);
        }
        free(buffer);
    }

    if (refine_between) {
        if (refine_between.value().size() != 2) {
            throw std::runtime_error("TWO solution indices must be provided to refine between");
        }
        const auto &ridx = refine_between.value();
        int index1 = ridx[0];
        int index2 = ridx[1];
        if (index2 < index1) {
            std::swap(index1, index2);
        }
        refine_between_solutions(h5_file, br, index1, index2, refine_ds);
        br.nsolutions = (size_t)get_number_of_solutions(sols_grp);
        ngroups = br.nsolutions;
    }

    if (summary_dirty && br.format == TWIST::ArchiveFormat::multi_branch_v2) {
        H5::Group bg = TWIST::open_branch_group(h5_file, br);
        TWIST::rebuild_branch_summary(bg, dst_info.continuation_param_idx, dst_info.np);
    }

    if ((need_write || mutated_file) && !recorded_history) {
        TWIST::append_v2_history(h5_file);
        h5_file.flush(H5F_SCOPE_GLOBAL);
    }

    if (export_solutions) {
        switch (export_solutions.value()) {
        case TWIST::TextFileTypes::csv:
            export_to_csv(h5_file, br, export_solution_index, export_path);
            break;
        case TWIST::TextFileTypes::tsv:
            export_to_tsv(h5_file, br, export_solution_index, export_path);
            break;
        case TWIST::TextFileTypes::dat:
            export_to_dat(h5_file, br, export_solution_index, export_path);
            break;
        default:
            throw std::runtime_error("Unsupported export format (supported: csv, tsv, dat)");
        }
    }

    return 0;
}

void ToolsArgs::welcome()
{
    fmt::println("Various tools for continuation data file manipulation, branch management, and solution exports");
}
