#include "tools/insert.h"
#include "collocator.h"
#include "fmt/core.h"
#include "h5_archive.h"
#include "postprocess.h"
#include "serialize.h"
#include "tools/helpers.h"

#include <algorithm>
#include <utility>
#include <vector>


/// @brief Find insertion slots in @p main_sols for each solution in @p other_sols.
/// @return Pairs of (main_insert_pos, other_sol_index) sorted stably by main_insert_pos.
static std::vector<std::pair<int, int>> get_insertion_pairs(const H5::Group &main_sols, const H5::Group &other_sols, const int pmask[2], const ptrdiff_t nsolutions_main, const ptrdiff_t nsolutions_other)
{
    extern bool is_between(double x, double a, double b);

    std::vector<std::pair<int, int>> pairs;
    std::vector<double> x_main, y_main, x_other, y_other;
    double *p = nullptr;

    for (ptrdiff_t i = 0; i < nsolutions_main; i++) {
        try {
            H5::Group group = main_sols.openGroup(fmt::format("{}", i));
            deserialize(group, "p", p);
            x_main.emplace_back(p[pmask[0]]);
            y_main.emplace_back(p[pmask[1]]);
        }
        catch (...) {
            fmt::println("failed to open group {}", i);
        }
    }

    for (ptrdiff_t i = 0; i < nsolutions_other; i++) {
        H5::Group group = other_sols.openGroup(fmt::format("{}", i));
        deserialize(group, "p", p);
        x_other.emplace_back(p[pmask[0]]);
        y_other.emplace_back(p[pmask[1]]);
    }
    free(p);

    for (ptrdiff_t i = 0; i < nsolutions_other; i++) {
        const double x = x_other[i];
        const double y = y_other[i];
        for (ptrdiff_t j = 0; j < (ptrdiff_t)x_main.size() - 1; j++) {
            const double x0 = x_main[j];
            const double y0 = y_main[j];
            const double x1 = x_main[j + 1];
            const double y1 = y_main[j + 1];
            if (is_between(x, x0, x1) && is_between(y, y0, y1)) {
                pairs.emplace_back((int)(j + 1), (int)i);
                break;
            }
        }
    }

    // Preserve relative order among solutions inserted into the same interval
    std::stable_sort(pairs.begin(), pairs.end(), [](const std::pair<int, int> &a, const std::pair<int, int> &b) { return a.first < b.first; });

    return pairs;
}

/// @brief Build the merged ordering of (source_index, source_file_id) entries where 0 = main, 1 = other.
static std::vector<std::pair<int, int>> create_ordering(const int noriginal, const std::vector<std::pair<int, int>> &insertions)
{
    std::vector<std::pair<int, int>> modified;
    const ptrdiff_t total = noriginal + (ptrdiff_t)insertions.size();
    modified.reserve((size_t)total);

    ptrdiff_t j = 0, k = 0;
    for (ptrdiff_t i = 0; i < total; i++) {
        if ((k == (ptrdiff_t)insertions.size()) || (j < insertions[k].first)) {
            modified.emplace_back((int)j++, 0);
        }
        else {
            modified.emplace_back(insertions[k++].second, 1);
        }
    }

    return modified;
}

/// @brief Compute and write the spectrum group directly inside @p main_file for a newly inserted solution.
static void compute_and_write_inserted_spectrum(H5::H5File &main_file, const TWIST::BranchInfo &main_br, H5::Group &sol_group, const int sol_idx)
{
    std::vector<double> alphar, alphai, beta;
    TWIST::Collocator collocator(main_file, main_br.group_path, sol_idx);
    collocator.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, NULL);

    if (sol_group.nameExists("spectrum")) {
        sol_group.unlink("spectrum");
    }
    H5::Group spg = sol_group.createGroup("spectrum");
    serialize<double, 1>(spg, "alphar", alphar.data(), { alphar.size() });
    serialize<double, 1>(spg, "alphai", alphai.data(), { alphai.size() });
    serialize<double, 1>(spg, "beta", beta.data(), { beta.size() });

    if (main_br.format == TWIST::ArchiveFormat::multi_branch_v2) {
        std::vector<double> lambda_real, lambda_imag;
        int n_unstable = 0;
        double min_abs_lambda = 0.0;
        TWIST::compute_filtered_shifted_spectrum(alphar.data(), alphai.data(), beta.data(), alphar.size(), lambda_real, lambda_imag, n_unstable, min_abs_lambda);
        serialize<double, 1>(spg, "lambda_real", lambda_real.data(), { lambda_real.size() });
        serialize<double, 1>(spg, "lambda_imag", lambda_imag.data(), { lambda_imag.size() });
        write_attr<int>(spg, "n_unstable", n_unstable);
        write_attr<double>(spg, "min_abs_lambda", min_abs_lambda);
    }
}

void insert_data(H5::H5File &main_file, const TWIST::BranchInfo &main_br, H5::H5File &other_file, const TWIST::BranchInfo &other_br)
{
    if (main_br.format != other_br.format) {
        throw std::runtime_error("Cannot insert solutions across different archive formats (upgrade legacy v1 file with `twist tools <file> --upgrade` first)");
    }

    H5::Group main_sols = TWIST::open_solutions_group(main_file, main_br);
    H5::Group other_sols = TWIST::open_solutions_group(other_file, other_br);

    const ptrdiff_t nsolutions_main = (ptrdiff_t)main_br.nsolutions;
    const ptrdiff_t nsolutions_other = (ptrdiff_t)other_br.nsolutions;

    const auto insertions = get_insertion_pairs(main_sols, other_sols, main_br.pmask, nsolutions_main, nsolutions_other);
    if (insertions.empty()) {
        return;
    }

    H5::PropList object_copy_prop = H5::PropList::DEFAULT;
    H5::PropList link_creation_prop = H5::PropList::DEFAULT;
    const bool main_has_spec = main_sols.nameExists("0") && main_sols.openGroup("0").nameExists("spectrum");

    const auto ordering = create_ordering((int)nsolutions_main, insertions);

    // Move existing groups in reverse order to avoid name collisions
    for (ptrdiff_t i = (ptrdiff_t)ordering.size() - 1; i >= 0; i--) {
        const auto [index, which] = ordering[i];
        if ((which == 0) && (index != i)) {
            main_sols.move(fmt::format("{}", index), fmt::format("{}", i));
        }
    }

    // Copy newly inserted groups into the vacated slots (never mutating other_file)
    std::vector<int> inserted_slots;
    inserted_slots.reserve(insertions.size());
    for (ptrdiff_t i = 0; i < (ptrdiff_t)ordering.size(); i++) {
        const auto [index, which] = ordering[i];
        if (which == 1) {
            const std::string name1 = fmt::format("{}", index);
            const std::string name2 = fmt::format("{}", i);
            herr_t status = H5Ocopy(other_sols.getId(), name1.c_str(), main_sols.getId(), name2.c_str(), object_copy_prop.getId(), link_creation_prop.getId());
            if (status < 0) {
                throw std::runtime_error(fmt::format("twist tools insert: H5Ocopy failed ({} -> {})", index, i));
            }
            inserted_slots.push_back((int)i);
        }
    }

    // Compute spectra in-place on main_file for newly inserted solutions that lack spectra
    if (main_has_spec) {
        for (const int slot : inserted_slots) {
            H5::Group sg = main_sols.openGroup(fmt::format("{}", slot));
            if (!sg.nameExists("spectrum")) {
                compute_and_write_inserted_spectrum(main_file, main_br, sg, slot);
            }
        }
    }

    if (main_br.format == TWIST::ArchiveFormat::multi_branch_v2) {
        // Shift child branches' parent_index for each inserted slot (in ascending slot order)
        for (const int slot : inserted_slots) {
            TWIST::update_child_parent_indices(main_file, main_br.name, slot);
        }
        const TWIST::ArchiveInfo info = TWIST::read_archive_info(main_file);
        H5::Group bg = TWIST::open_branch_group(main_file, main_br);
        TWIST::rebuild_branch_summary(bg, info.continuation_param_idx, info.np);
    }
}

void insert_data(H5::H5File &main_file, H5::H5File &other_file)
{
    const TWIST::BranchInfo main_br = TWIST::resolve_branch(main_file, std::nullopt);
    const TWIST::BranchInfo other_br = TWIST::resolve_branch(other_file, std::nullopt);
    insert_data(main_file, main_br, other_file, other_br);
}
