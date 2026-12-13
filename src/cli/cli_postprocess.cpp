#include "cli/cli_postprocess.h"
#include "h5_archive.h"
#include "postprocess.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <set>

int PostprocessArgs::run()
{
    if (force && skip_existing) {
        throw std::runtime_error("--force and --skip-existing are mutually exclusive");
    }
    const TWIST::ExistingDataPolicy existing_policy = force ? TWIST::ExistingDataPolicy::force : (skip_existing ? TWIST::ExistingDataPolicy::skip_existing : TWIST::ExistingDataPolicy::prompt);

    const std::string prefix = ".cache/spectrum_data";
    std::filesystem::create_directories(prefix);

    // Deduplicate input file list
    {
        std::set<std::string> unique_files(files.begin(), files.end());
        files.clear();
        for (const auto &item : unique_files) {
            verify_hdf5_file(item);
            files.emplace_back(item);
        }
    }

    auto branch_selected = [&](const TWIST::BranchInfo &br) -> bool {
        if (branches.empty()) {
            return true;
        }
        return (std::find(branches.begin(), branches.end(), br.name) != branches.end()) || (std::find(branches.begin(), branches.end(), br.group_path) != branches.end());
    };

    if (get_length) {
        for (const auto &file_name : files) {
            H5::H5File file(file_name, H5F_ACC_RDONLY);
            const auto all_br = TWIST::list_branches(file);
            fmt::println("'{}' ({} branch(es)):", file_name, all_br.size());
            for (const auto &br : all_br) {
                if (!branch_selected(br)) {
                    continue;
                }
                fmt::println("  {:<24s} ({:<10s}): {} solutions", br.name, TWIST::branch_type_name(br.type), br.nsolutions);
            }
        }
    }

    std::vector<std::pair<std::string, std::string>> steady_targets;
    std::vector<std::pair<std::string, std::string>> steady_bif_targets;
    std::vector<std::pair<std::string, std::string>> hopf_targets;

    for (const auto &file_name : files) {
        H5::H5File f(file_name, H5F_ACC_RDONLY);
        const auto all_br = TWIST::list_branches(f);
        bool matched_any = false;
        for (const auto &br : all_br) {
            if (!branch_selected(br)) {
                continue;
            }
            matched_any = true;
            if (br.type == TWIST::BranchType::modulating) {
                hopf_targets.emplace_back(file_name, br.group_path);
            }
            else {
                steady_targets.emplace_back(file_name, br.group_path);
                if (br.type != TWIST::BranchType::pulse) {
                    steady_bif_targets.emplace_back(file_name, br.group_path);
                }
            }
        }
        if (!branches.empty() && !matched_any) {
            fmt::println(COLOR_YELLOW "[WARNING]: None of the requested --branch name(s) matched any branch in '{}'" COLOR_RESET, file_name);
        }
    }

    if (spectrum) {
        if (!steady_targets.empty()) {
            if (use_less_memory) {
                evaluate_spectrum_for_each_solution_inplace(steady_targets, strategy, existing_policy);
            }
            else {
                OpenBLASThreadContext __openblas_context(1);
                evaluate_spectrum_for_each_solution_inplace_distributed(steady_targets, strategy, existing_policy);
            }
        }
    }

    if (floquet) {
        if (!hopf_targets.empty()) {
            if (use_less_memory) {
                evaluate_floquet_for_each_solution_inplace(hopf_targets, existing_policy);
            }
            else {
                OpenBLASThreadContext __openblas_context(1);
                evaluate_floquet_for_each_solution_inplace_distributed(hopf_targets, existing_policy);
            }
        }
    }

    if (bifurcations) {
        if (std::find(which.begin(), which.end(), WhichBifPoints::all) != which.end()) {
            which.clear();
            for (int32_t i = 0; i < WhichBifPoints::_numBifPoints; i++) {
                which.emplace_back((WhichBifPoints)i);
            }
        }
        for (const auto &[file, branch_path] : steady_bif_targets) {
            TWIST::Collocator collocator_cache(file, branch_path, 0);
            if (std::find(which.begin(), which.end(), WhichBifPoints::saddle) != which.end()) {
                locate_all_saddle_nodes_inplace(file, collocator_cache, branch_path);
            }
            if (std::find(which.begin(), which.end(), WhichBifPoints::hopf) != which.end()) {
                locate_all_hopf_points_inplace_new(file, branch_path);
            }
            if (std::find(which.begin(), which.end(), WhichBifPoints::branch) != which.end()) {
                detect_all_branch_points_inplace(file, true, branch_path);
            }
            if (std::find(which.begin(), which.end(), WhichBifPoints::periodDoubling) != which.end()) {
                detect_all_period_doubling_inplace(file, true, branch_path);
            }
            if (std::find(which.begin(), which.end(), WhichBifPoints::standingWave) != which.end()) {
                locate_all_standing_waves_inplace(file, branch_path);
            }
        }
        for (const auto &[file, branch_path] : hopf_targets) {
            locate_all_floquet_bifurcations_inplace(file, branch_path);
        }
    }

    // Record command provenance in v2 archives that were mutated by this invocation
    std::set<std::string> mutated_files;
    if (spectrum) {
        for (const auto &[f, bp] : steady_targets) {
            mutated_files.insert(f);
        }
    }
    if (floquet) {
        for (const auto &[f, bp] : hopf_targets) {
            mutated_files.insert(f);
        }
    }
    if (bifurcations) {
        for (const auto &[f, bp] : steady_bif_targets) {
            mutated_files.insert(f);
        }
        for (const auto &[f, bp] : hopf_targets) {
            mutated_files.insert(f);
        }
    }
    for (const auto &f : mutated_files) {
        TWIST::append_v2_history(f);
    }

    return 0;
}

void PostprocessArgs::welcome()
{
    fmt::println("Compute spectra, Floquet multipliers, and bifurcation points along continuation branches");
}
