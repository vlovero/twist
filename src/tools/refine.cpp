#include "tools/refine.h"
#include "collocator.h"
#include "h5_archive.h"
#include "serialize.h"
#include "tools/insert.h"

#include <algorithm>
#include <filesystem>
#include <vector>


static void do_refine(H5::H5File &data, const TWIST::BranchInfo &branch, const int index1, const int index2, const double dsabs, const std::filesystem::path &tmp_dir, const std::string &name)
{
    void continuation_work_loop(TWIST::Collocator & collocator, int parnum, TWIST::ContinuationBounds &bounds, const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix, const bool get_nullspace = true);

    TWIST::ContinuationBounds bounds;
    const double sgn = TWIST::sign(TWIST::Collocator(data, branch.group_path, 1).getContinuationParameterValue() - TWIST::Collocator(data, branch.group_path, 0).getContinuationParameterValue());
    TWIST::Collocator collocator1(data, branch.group_path, index1);
    TWIST::Collocator collocator2(data, branch.group_path, index2);

    const double par1 = collocator1.getContinuationParameterValue();
    const double par2 = collocator2.getContinuationParameterValue();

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
    const TWIST::ArchiveInfo info = TWIST::read_archive_info(data);
    const std::string name = info.model_name;
    auto tmp_dir = std::filesystem::temp_directory_path();
    auto tmp_path = tmp_dir / fmt::format("{}-delete-delete-delete.h5", name);
    fmt::println("saved temporary data to {}", tmp_path.string());
    do_refine(data, branch, index1, index2, dsabs, tmp_dir, name);
    H5::H5File tmp_data(tmp_path.string(), H5F_ACC_RDWR);

    try {
        const TWIST::BranchInfo tmp_br = TWIST::resolve_branch(tmp_data, std::nullopt);
        insert_data(data, branch, tmp_data, tmp_br);
    }
    catch (const std::exception &e) {
        fmt::println("insertion failed: {}", e.what());
    }

    tmp_data.close();
    std::filesystem::remove(tmp_path);
}

void refine_between_solutions(H5::H5File &data, const int index1, const int index2, const double dsabs)
{
    const TWIST::BranchInfo br = TWIST::resolve_branch(data, std::nullopt);
    refine_between_solutions(data, br, index1, index2, dsabs);
}
