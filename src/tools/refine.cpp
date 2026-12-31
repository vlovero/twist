#include "tools/refine.h"
#include "collocator.h"
#include "continuation.h"
#include "h5_archive.h"
#include "serialize.h"
#include "tools/insert.h"

#include <algorithm>
#include <filesystem>
#include <vector>


static void do_refine(H5::H5File &data, const TWIST::BranchInfo &branch, const int index1, const int index2, const double dsabs, const std::filesystem::path &tmp_dir, const std::string &name)
{
    TWIST::ContinuationBounds bounds;
    TWIST::Collocator collocator1(data, branch.group_path, index1);
    TWIST::Collocator collocator2(data, branch.group_path, index2);

    const double par1 = collocator1.getContinuationParameterValue();
    const double par2 = collocator2.getContinuationParameterValue();
    const double dpar = par2 - par1;
    // Direct continuation from index1 toward index2 (works across folds)
    const double sgn = (dpar != 0.0) ? TWIST::sign(dpar) : ((index2 >= index1) ? 1.0 : -1.0);

    bounds.ds = sgn * dsabs;
    bounds.dsmin = dsabs;
    bounds.dsmax = dsabs;
    bounds.parmin = std::min(par1, par2);
    bounds.parmax = std::max(par1, par2);
    bounds.geps = 1e-12;
    bounds.min_nodes_adapt = 20;
    bounds.max_nodes_adapt = 1 << 30;
    bounds.allow_mesh_adaptation = true;

    continuation_work_loop(collocator1, collocator1.getContinuationParameterIndex(), bounds, name, "delete", "delete", "delete", tmp_dir.string(), false);
}


void refine_between_solutions(H5::H5File &data, const TWIST::BranchInfo &branch, const int index1, const int index2, const double dsabs)
{
    if (branch.type != TWIST::BranchType::periodic) {
        throw std::runtime_error(fmt::format("refine_between_solutions only supports periodic branches (branch '{}' has type '{}')", branch.name, TWIST::branch_type_name(branch.type)));
    }
    if ((index1 < 0) || (index2 < 0) || ((size_t)index1 >= branch.nsolutions) || ((size_t)index2 >= branch.nsolutions)) {
        throw std::runtime_error(fmt::format("Solution indices ({}, {}) out of range for branch '{}' ({} solutions)", index1, index2, branch.name, branch.nsolutions));
    }
    if (index1 == index2) {
        throw std::runtime_error(fmt::format("Cannot refine between identical solution index {}", index1));
    }

    const TWIST::ArchiveInfo info = TWIST::read_archive_info(data);
    const std::string name = info.model_name;
    auto tmp_dir = std::filesystem::temp_directory_path();
    auto tmp_path = tmp_dir / fmt::format("{}-delete-delete-delete.h5", name);
    fmt::println("saved temporary data to {}", tmp_path.string());
    do_refine(data, branch, index1, index2, dsabs, tmp_dir, name);
    H5::H5File tmp_data(tmp_path.string(), H5F_ACC_RDONLY);

    try {
        const TWIST::BranchInfo tmp_br = TWIST::resolve_branch(tmp_data, std::nullopt);
        insert_data(data, branch, tmp_data, tmp_br);
    }
    catch (const std::exception &e) {
        tmp_data.close();
        std::filesystem::remove(tmp_path);
        throw std::runtime_error(fmt::format("insertion failed: {}", e.what()));
    }

    tmp_data.close();
    std::filesystem::remove(tmp_path);
}

void refine_between_solutions(H5::H5File &data, const int index1, const int index2, const double dsabs)
{
    const TWIST::BranchInfo br = TWIST::resolve_branch(data, std::nullopt);
    refine_between_solutions(data, br, index1, index2, dsabs);
}
