#pragma once

#include "H5Cpp.h"
#include "collocator.h"
#include "fmt/core.h"
#include "observer.h"
#include <string>
#include <utility>
#include <vector>

namespace TWIST
{
    /// @brief Policy for handling pre-existing spectrum/Floquet datasets during postprocessing.
    enum class ExistingDataPolicy
    {
        prompt = 0,
        force,
        skip_existing
    };
} // namespace TWIST

struct StandardBifurcationBracket
{
    int index_left = -1;
    int index_right = -1;
    int tag_index = -1;
    double param_left = 0.0;
    double param_right = 0.0;
    double speed_left = 0.0;
    double speed_right = 0.0;
    double metric_left = 0.0;
    double metric_right = 0.0;
    TWIST::SolutionTypes type = TWIST::SolutionTypes::regular;
};

struct SpatialFloquetPDInfo
{
    bool valid = false;
    int n_neg_real_unstable = 0;
    int sigma_pd = 1;
    double trivial_log_err = 0.0;
    double closest_neg_mu = 0.0;
    double closest_neg_log_mag = 0.0;
};

void locate_all_branch_points(const std::string &file, TWIST::Collocator &collocator_cache);

// NEW
void evaluate_spectrum_for_each_solution_inplace(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt, TWIST::RunObserver *observer = nullptr);
void evaluate_spectrum_for_each_solution_inplace(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt, TWIST::RunObserver *observer = nullptr);
void evaluate_spectrum_for_each_solution_inplace_distributed(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt, TWIST::RunObserver *observer = nullptr);
void evaluate_spectrum_for_each_solution_inplace_distributed(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt, TWIST::RunObserver *observer = nullptr);
void locate_all_saddle_nodes_inplace(const std::string &file, TWIST::Collocator &collocator_cache, const std::string &branch_group_path = "");
void locate_all_hopf_points_inplace_new(const std::string &file, const std::string &branch_group_path = "");
void locate_all_branch_points_inplace_new(const std::string &file, const std::string &branch_group_path = "");

// Detection-only routines for standard traveling-wave Branch Points and Period-Doubling points
SpatialFloquetPDInfo evaluate_spatial_floquet_pd(TWIST::Collocator &col);
std::vector<StandardBifurcationBracket> detect_all_branch_points_inplace(const std::string &file, bool tag_stype = true, const std::string &branch_group_path = "");
std::vector<StandardBifurcationBracket> detect_all_period_doubling_inplace(const std::string &file, bool tag_stype = true, const std::string &branch_group_path = "");

// Standing wave (c = 0) detection and location along traveling-wave continuation branches
bool locate_standing_wave_from_pair(const TWIST::Collocator &col1, const TWIST::Collocator &col2, bool is_bracket, TWIST::Collocator &result_out);
std::vector<StandardBifurcationBracket> locate_all_standing_waves_inplace(const std::string &file, const std::string &branch_group_path = "");

// Modulating wave (Floquet) postprocessing
void evaluate_floquet_for_each_solution_inplace(const std::vector<std::string> &files, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt);
void evaluate_floquet_for_each_solution_inplace(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt);
void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::string> &files, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt);
void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::ExistingDataPolicy policy = TWIST::ExistingDataPolicy::prompt);
void locate_all_floquet_bifurcations_inplace(const std::string &file, const std::string &branch_group_path = "");
