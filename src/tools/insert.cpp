#include "tools/insert.h"
#include "collocator.h"
#include "fmt/core.h"
#include "h5_archive.h"
#include "postprocess.h"
#include "serialize.h"
#include "tools/helpers.h"

#include <utility>
#include <vector>


static std::vector<int> get_insertion_indices(const H5::Group &main_sols, const H5::Group &other_sols, const int pmask[2], const ptrdiff_t nsolutions_main, const ptrdiff_t nsolutions_other)
{
    extern bool is_between(double x, double a, double b);

    std::vector<int> indices;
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
                indices.emplace_back((int)(j + 1));
                break;
            }
        }
    }

    return indices;
}

static std::vector<std::pair<int, int>> create_ordering(const int noriginal, const std::vector<int> &where)
{
    std::vector<std::pair<int, int>> modified;
    const ptrdiff_t total = noriginal + (ptrdiff_t)where.size();
    modified.reserve((size_t)total);

    ptrdiff_t j = 0, k = 0;
    for (ptrdiff_t i = 0; i < total; i++) {
        if ((k == (ptrdiff_t)where.size()) || (j < where[k])) {
            modified.emplace_back((int)j++, 0);
        }
        else {
            modified.emplace_back((int)k++, 1);
        }
    }

    return modified;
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

    const auto indices = get_insertion_indices(main_sols, other_sols, main_br.pmask, nsolutions_main, nsolutions_other);
    if (indices.empty()) {
        return;
    }

    H5::PropList object_copy_prop = H5::PropList::DEFAULT;
    H5::PropList link_creation_prop = H5::PropList::DEFAULT;
    const bool main_has_spec = main_sols.nameExists("0") && main_sols.openGroup("0").nameExists("spectrum");
    const bool other_has_spec = other_sols.nameExists("0") && other_sols.openGroup("0").nameExists("spectrum");
    const bool get_spectrum = main_has_spec && (!other_has_spec);

    if (get_spectrum) {
        evaluate_spectrum_for_each_solution_inplace_distributed(std::vector<std::string>{ other_file.getFileName() }, TWIST::SpectrumStrategy::shiftAndInvert);
    }

    const auto ordering = create_ordering((int)nsolutions_main, indices);

    // Move existing groups in reverse order to avoid name collisions
    for (ptrdiff_t i = (ptrdiff_t)ordering.size() - 1; i >= 0; i--) {
        const auto [index, which] = ordering[i];
        if ((which == 0) && (index != i)) {
            main_sols.move(fmt::format("{}", index), fmt::format("{}", i));
        }
    }

    // Copy newly inserted groups into the vacated slots
    for (ptrdiff_t i = 0; i < (ptrdiff_t)ordering.size(); i++) {
        const auto [index, which] = ordering[i];
        if (which == 1) {
            const std::string name1 = fmt::format("{}", index);
            const std::string name2 = fmt::format("{}", i);
            herr_t status = H5Ocopy(other_sols.getId(), name1.c_str(), main_sols.getId(), name2.c_str(), object_copy_prop.getId(), link_creation_prop.getId());
            if (status < 0) {
                throw std::runtime_error(fmt::format("twist tools insert: H5Ocopy failed ({} -> {})", index, i));
            }
        }
    }

    if (main_br.format == TWIST::ArchiveFormat::multi_branch_v2) {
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
