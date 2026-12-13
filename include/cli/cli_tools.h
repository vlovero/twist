#pragma once

#include "cli/cli_common.h"
#include <optional>
#include <string>
#include <vector>


struct ToolsArgs : public argparse::Args
{
    std::string &file = arg("file", "data file");
    std::optional<std::string> &branch = kwarg("b,branch", "target branch name in a multi-branch HDF5 archive (or /hopf_branches/<name>)");
    std::vector<std::string> &which_indices = kwarg("i,indices", "which indices to apply tools to").set_default(std::vector<std::string>{}).multi_argument();
    bool &prune = flag("p,prune", "Prune the specified solutions").set_default(false);
    bool &reverse = flag("r,reverse", "Reverse the order of solutions").set_default(false);
    std::vector<std::string> &files_to_append = kwarg("a,append", "append solutions from the specified file(s) into the target branch").set_default(std::vector<std::string>{}).multi_argument();
    std::optional<std::string> &file_to_insert = kwarg("n,insert", "insert solutions from the specified continuation file into the target branch");
    std::vector<std::string> &branches_to_add = kwarg("add-branch", "add solution branch(es) from other HDF5 file(s) (<path> or <path>:<src_branch>)").set_default(std::vector<std::string>{}).multi_argument();
    std::optional<std::string> &branch_name = kwarg("branch-name", "destination branch name when adding a single branch with --add-branch");
    std::vector<std::string> &branches_to_remove = kwarg("remove-branch", "remove branch(es) from the HDF5 archive").set_default(std::vector<std::string>{}).multi_argument();
    std::optional<std::vector<std::string>> &rename_branch = kwarg("rename-branch", "rename a branch in the HDF5 archive: <old_name> <new_name>").multi_argument();
    bool &upgrade = flag("upgrade", "upgrade a legacy v1 HDF5 file to the branch-based v2 layout").set_default(false);
    bool &flip_direction = flag("f,flip-direction", "flip the direction of the nullspace vector").set_default(false);
    std::optional<TWIST::TextFileTypes> &export_solutions = kwarg("x,export-to", "export the selected solution in specified format (csv, tsv, dat)");
    int &export_solution_index = kwarg("s,solution-to-export", "index of the desired solution to be exported").set_default(0);
    std::string &export_path = kwarg("o,export-path", "path to export the data generated using the -x/--export-to argument").set_default("");
    std::optional<std::vector<int>> &refine_between = kwarg("refine-between", "Take smaller continuation steps between the provided solutions").multi_argument();
    double &refine_ds = kwarg("refine-ds", "step size to use during refinement").set_default(1e-4);

    int run() override;
    void welcome() override;
};
