#include "postprocess.h"
#include "bif_points/branch_point.h"
#include "bif_points/hopf_point.h"
#include "bif_points/postprocess_workspaces.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "fmt/base.h"
#include "fmt/core.h"
#include "h5_archive.h"
#include "indicators/multi_progress.hpp"
#include "indicators/progress_bar.hpp"
#include "indicators/setting.hpp"
#include "krylov/periodic_krylov_schur.h"
#include "linalg.h"
#include "modulating/hopf_branch_solver.h"
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
#include "pulse/pulse_collocator.h"
#endif
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>

namespace
{
    void write_spectrum_group(H5::Group &sol_group, const std::vector<double> &alphar, const std::vector<double> &alphai, const std::vector<double> &beta)
    {
        H5::Group spectrum_group = sol_group.createGroup("spectrum");
        serialize<double, 1>(spectrum_group, "alphar", alphar.data(), { alphar.size() });
        serialize<double, 1>(spectrum_group, "alphai", alphai.data(), { alphai.size() });
        serialize<double, 1>(spectrum_group, "beta", beta.data(), { beta.size() });

        std::vector<double> lr, li;
        int n_unst = 0;
        double min_abs = 0.0;
        TWIST::compute_filtered_shifted_spectrum(alphar.data(), alphai.data(), beta.data(), beta.size(), lr, li, n_unst, min_abs);
        serialize<double, 1>(spectrum_group, "lambda_real", lr.data(), { lr.size() });
        serialize<double, 1>(spectrum_group, "lambda_imag", li.data(), { li.size() });
        write_attr<int>(spectrum_group, "n_unstable", n_unst);
        write_attr<double>(spectrum_group, "min_abs_lambda", min_abs);
    }

    TWIST::SolutionTypes read_solution_stype(const H5::Group &sols_grp, const int index)
    {
        H5::Group sg = sols_grp.openGroup(fmt::format("{}", index));
        uint64_t sid = 0;
        if (sg.attrExists("solution_type_id")) {
            read_attr<uint64_t>(sg, "solution_type_id", sid);
        }
        else if (sg.nameExists("stype")) {
            deserialize(sg, "stype", sid);
        }
        return (TWIST::SolutionTypes)sid;
    }

    TWIST::BranchInfo resolve_postprocess_branch(const H5::H5File &file, const std::string &branch_group_path)
    {
        const std::optional<std::string> req = branch_group_path.empty() ? std::nullopt : std::optional<std::string>(branch_group_path);
        return TWIST::resolve_branch(file, req);
    }

    void sync_v2_branch_summary(H5::H5File &file, const TWIST::BranchInfo &br)
    {
        if (br.format != TWIST::ArchiveFormat::multi_branch_v2) {
            return;
        }
        const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(file);
        H5::Group bg = TWIST::open_branch_group(file, br);
        TWIST::rebuild_branch_summary(bg, ainfo.continuation_param_idx, ainfo.np);
    }
} // namespace

void insert_solution_at_index(H5::H5File &file, const TWIST::BranchInfo &br, const int index, const int nsolutions, TWIST::Collocator &collocator, TWIST::SolutionTypes solution_type)
{
    int i;
    bool do_spectra;
    std::vector<double> alphar, alphai, beta;
    H5::Group sols_grp = TWIST::open_solutions_group(file, br);

    do_spectra = sols_grp.nameExists("0") && sols_grp.openGroup("0").nameExists("spectrum");

    // Shift everything from index..nsolutions-1 up by one
    for (i = nsolutions - 1; index <= i; i--) {
        sols_grp.move(fmt::format("{}", i), fmt::format("{}", i + 1));
    }

    // Set target branch and index for collocator (no summary append; caller/sync rebuilds summary)
    collocator.setSerializationTarget(file, br.group_path, index, false);
    collocator.serialize("", "", "", "", "", solution_type);

    if (do_spectra) {
        H5::Group solution_group = sols_grp.openGroup(fmt::format("{}", index));
        collocator.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, NULL);
        write_spectrum_group(solution_group, alphar, alphai, beta);
    }

    if (br.format == TWIST::ArchiveFormat::multi_branch_v2) {
        TWIST::update_child_parent_indices(file, br.name, index);
    }
}

bool is_saddle_node_solution(const H5::Group &sols_grp, const int index)
{
    return read_solution_stype(sols_grp, index) == TWIST::SolutionTypes::saddleNode;
}

bool is_branch_point_solution(const H5::Group &sols_grp, const int index)
{
    return read_solution_stype(sols_grp, index) == TWIST::SolutionTypes::branchPoint;
}

bool is_period_doubling_solution(const H5::Group &sols_grp, const int index)
{
    return read_solution_stype(sols_grp, index) == TWIST::SolutionTypes::periodDoubling;
}

bool is_torus_point_solution(const H5::Group &sols_grp, const int index)
{
    return read_solution_stype(sols_grp, index) == TWIST::SolutionTypes::torusPoint;
}

bool is_standing_wave_solution(const H5::Group &sols_grp, const int index)
{
    return read_solution_stype(sols_grp, index) == TWIST::SolutionTypes::standingWave;
}


void locate_all_branch_points(const std::string &file, TWIST::Collocator &collocator_cache)
{
    using namespace indicators;

    size_t i;
    H5::H5File h5_file(file, H5F_ACC_RDWR);
    const TWIST::BranchInfo br = resolve_postprocess_branch(h5_file, "");
    H5::Group sols_grp = TWIST::open_solutions_group(h5_file, br);
    const size_t nsolutions = br.nsolutions;
    std::string file_no_ext{ file };
    replace(file_no_ext, ".h5", "");
    std::vector<std::string_view> split_res{ split(file_no_ext, "-") };
    std::string model_name = std::string{ split(std::string{ split_res[0] }, "/").back() };
    fmt::println("name = {}", model_name);
    TWIST::ColMat::Matrix A;

    ProgressBar pbar(option::MaxProgress{ nsolutions - 1 }, option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[checking] " }, option::ShowPercentage(true));
    const int ndigits = std::ceil(std::log10(nsolutions - 1));
    omp_set_max_active_levels(1);
    int count = 0;
    OpenBLASThreadContext __openblas_context(1);

#pragma omp parallel for private(i)
    for (i = 0; i < nsolutions - 1; i++) {
        TWIST::Collocator collocator1, collocator2;
        bool skip = false;
#pragma omp critical
        {
            if (is_saddle_node_solution(sols_grp, i) || is_saddle_node_solution(sols_grp, i + 1)) {
                skip = true;
            }
            collocator1 = TWIST::Collocator(h5_file, br.group_path, i + 0);
            collocator2 = TWIST::Collocator(h5_file, br.group_path, i + 1);
        }
        if (skip) {
            continue;
        }
        auto A1 = collocator1.getBaseJacobian();
        auto A2 = collocator2.getBaseJacobian();
        A1.factor();
        A2.factor();
        auto det1 = A1.det();
        auto det2 = A2.det();
        auto dir1 = collocator1.getDirection();
        auto dir2 = collocator2.getDirection();
        bool cond1 = TWIST::sign(det1.first) != TWIST::sign(det2.first);
        bool cond2 = dir1 == dir2;
        if (cond1 && cond2) {
            fmt::println("\nBranch point between solutions {} and {}", i, i + 1);
            // bool converged = locate_saddle_node_newton(&collocator1);
            bool converged = false;
            if (converged) {
                collocator_cache.copyCollocatorDataIntoSelf(collocator1);
#pragma omp critical
                {
                    collocator_cache.serialize(model_name, std::string{ split_res[1] }, std::string{ split_res[2] }, std::string{ split_res[3] } + "-bifpoints", ".cache/continuation_data", TWIST::SolutionTypes::branchPoint, TWIST::FileType::bifurcation_points);
                }
            }
            else {
                // converged = locate_saddle_node_newton(&collocator2);
                bool converged = false;
                if (converged) {
                    collocator_cache.copyCollocatorDataIntoSelf(collocator2);
#pragma omp critical
                    {
                        collocator_cache.serialize(model_name, std::string{ split_res[1] }, std::string{ split_res[2] }, std::string{ split_res[3] } + "-bifpoints", ".cache/continuation_data", TWIST::SolutionTypes::branchPoint, TWIST::FileType::bifurcation_points);
                    }
                }
            }
        }
#pragma omp critical
        {
            count += 1;
            pbar.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsolutions - 1, ndigits) });
            pbar.tick();
        }
    }
    puts("");
}


namespace
{
    std::string format_branch_target_label(const std::string &file, const std::string &branch_group_path)
    {
        return branch_group_path.empty() ? file : fmt::format("{}:/{}", file, branch_group_path);
    }

    std::vector<std::pair<std::string, std::string>> files_to_steady_targets(const std::vector<std::string> &files)
    {
        std::vector<std::pair<std::string, std::string>> targets;
        for (const auto &file_path : files) {
            H5::H5File f(file_path, H5F_ACC_RDONLY);
            for (const auto &br : TWIST::list_branches(f)) {
                if (br.type != TWIST::BranchType::modulating) {
                    targets.emplace_back(file_path, br.group_path);
                }
            }
        }
        return targets;
    }

    /// @brief Check each steady/pulse branch target for pre-existing spectra and apply @p policy.
    /// @return false if interactive prompting failed on EOF/invalid stdin.
    bool prepare_spectrum_targets(const std::vector<std::pair<std::string, std::string>> &targets, std::vector<bool> &computing_spectra, const TWIST::ExistingDataPolicy policy)
    {
        computing_spectra.assign(targets.size(), true);
        for (size_t i = 0; i < targets.size(); i++) {
            const auto &[file_path, branch_path] = targets[i];
            H5::H5File file(file_path, H5F_ACC_RDWR);
            const TWIST::BranchInfo br = resolve_postprocess_branch(file, branch_path);
            H5::Group sols = TWIST::open_solutions_group(file, br);
            if (!sols.nameExists("0") || !sols.openGroup("0").nameExists("spectrum")) {
                continue;
            }

            const std::string label = format_branch_target_label(file_path, branch_path);
            if (policy == TWIST::ExistingDataPolicy::skip_existing) {
                fmt::println("Skipping '{}' (spectra already computed)", label);
                computing_spectra[i] = false;
                continue;
            }

            if (policy == TWIST::ExistingDataPolicy::prompt) {
                fmt::println("The spectra have already been computed for '{}'", label);
                fflush(stdin);
                fmt::print("Recompute spectra? [y/n] ");
                fflush(stdout);
                char answer = 'n';
                if (scanf(" %c", &answer) != 1) {
                    fmt::println("invalid input...");
                    return false;
                }
                if ((answer != 'y') && (answer != 'Y')) {
                    computing_spectra[i] = false;
                    continue;
                }
            }

            for (size_t jj = 0; jj < br.nsolutions; jj++) {
                const auto dset = fmt::format("{}/spectrum", jj);
                if (sols.nameExists(dset)) {
                    sols.unlink(dset);
                }
            }
        }
        return true;
    }

    void compute_solution_spectrum(const H5::H5File &file, const TWIST::BranchInfo &br, const int sol_idx, const TWIST::SpectrumStrategy strategy, std::vector<double> &alphar, std::vector<double> &alphai, std::vector<double> &beta)
    {
        if (br.type == TWIST::BranchType::pulse) {
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
            TWIST::Pulse::PulseCollocator pulse(file, br.group_path, sol_idx);
            pulse.spectrum(alphar, alphai, beta, strategy, false, NULL);
#else
            throw std::runtime_error("Cannot compute pulse spectrum: TWIST was built without -DWITH_TRAVELING_PULSE=ON");
#endif
        }
        else {
            TWIST::Collocator collocator(file, br.group_path, sol_idx);
            collocator.spectrum(alphar, alphai, beta, strategy, false, NULL);
        }
    }
} // namespace

// NEW "INPLACE" versions of functions above
void evaluate_spectrum_for_each_solution_inplace(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy, TWIST::RunObserver *observer)
{
    using namespace indicators;
    ProgressBar pbar1{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[postprocessing] " }, option::ShowPercentage(true), option::ShowElapsedTime(true) };
    ProgressBar pbar2{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
    MultiProgress<ProgressBar, 2> pbars(pbar1, pbar2);

    std::vector<double> alphar, alphai, beta;
    std::vector<bool> computing_spectra;

    if (!prepare_spectrum_targets(targets, computing_spectra, policy)) {
        return;
    }

    for (size_t i = 0; i < targets.size(); i++) {
        if (observer && observer->shouldStop()) {
            observer->onLog("Spectrum postprocessing cancelled by user.", false);
            break;
        }
        const auto &[file_path, branch_path] = targets[i];
        if (!observer) {
            pbar1.set_option(option::PostfixText{ fmt::format(" '{}'", format_branch_target_label(file_path, branch_path)) });
        }
        if (!computing_spectra[i]) {
            continue;
        }
        H5::H5File file(file_path, H5F_ACC_RDWR);
        const TWIST::BranchInfo br = resolve_postprocess_branch(file, branch_path);
        H5::Group sols = TWIST::open_solutions_group(file, br);
        const ptrdiff_t nsolutions = (ptrdiff_t)br.nsolutions;

        for (ptrdiff_t j = 0; j < nsolutions; j++) {
            if (observer && observer->shouldStop()) {
                observer->onLog("Spectrum postprocessing cancelled by user.", false);
                break;
            }
            if (!observer) {
                pbar2.set_option(option::MaxProgress{ (size_t)std::max<ptrdiff_t>(1, nsolutions) });
                pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", j, nsolutions) });
            }

            compute_solution_spectrum(file, br, (int)j, strategy, alphar, alphai, beta);

            H5::Group solution_group = sols.openGroup(fmt::format("{}", j));
            write_spectrum_group(solution_group, alphar, alphai, beta);

            if (observer) {
                TWIST::ProgressEvent prog;
                prog.fraction = (nsolutions > 0) ? ((double)(j + 1) / (double)nsolutions) : 1.0;
                prog.current_step = (int)(j + 1);
                prog.total_steps = (int)nsolutions;
                prog.status_text = fmt::format("Spectrum {}/{} ({})", j + 1, nsolutions, br.name);
                observer->onProgress(prog);
            }
            else {
                pbars.set_progress<1lu>((size_t)j + 1);
            }
        }
        sync_v2_branch_summary(file, br);
        if (!observer) {
            pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", nsolutions, nsolutions) });
            pbars.set_progress<0lu>((size_t)(100 * (double)(i + 1) / targets.size()));
        }
    }
}

void evaluate_spectrum_for_each_solution_inplace(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy, TWIST::RunObserver *observer)
{
    evaluate_spectrum_for_each_solution_inplace(files_to_steady_targets(files), strategy, policy, observer);
}

void evaluate_spectrum_for_each_solution_inplace_distributed(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy, TWIST::RunObserver *observer)
{
    using namespace indicators;
    ProgressBar pbar1{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[postprocessing]    " }, option::ShowPercentage(true), option::ShowElapsedTime(true) };
    ProgressBar pbar2{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
    MultiProgress<ProgressBar, 2> pbars(pbar1, pbar2);

    std::vector<bool> computing_spectra;
    OpenBLASThreadContext __openblas_context(1);
    omp_set_max_active_levels(1);

    if (!prepare_spectrum_targets(targets, computing_spectra, policy)) {
        return;
    }

    if (!observer) {
        pbar1.set_option(option::MaxProgress{ targets.size() });
        pbar2.set_option(option::PrefixText{ "[computing spectra] " });
    }
    for (size_t i = 0; i < targets.size(); i++) {
        if (observer && observer->shouldStop()) {
            observer->onLog("Spectrum postprocessing cancelled by user.", false);
            break;
        }
        const auto &[file_path, branch_path] = targets[i];
        if (!observer) {
            pbar1.set_option(option::PostfixText{ fmt::format(" '{}'", format_branch_target_label(file_path, branch_path)) });
        }
        if (!computing_spectra[i]) {
            if (!observer) {
                pbars.tick<0lu>();
            }
            continue;
        }

        H5::H5File file(file_path, H5F_ACC_RDWR);
        const TWIST::BranchInfo br = resolve_postprocess_branch(file, branch_path);
        H5::Group sols = TWIST::open_solutions_group(file, br);
        const ptrdiff_t nsolutions = (ptrdiff_t)br.nsolutions;

        int count = 0;
        if (!observer) {
            pbar2.set_option(option::MaxProgress{ (size_t)std::max<ptrdiff_t>(1, nsolutions) });
        }
        const int ndigits = std::max(1, (int)std::ceil(std::log10(std::max<ptrdiff_t>(2, nsolutions))));
        ptrdiff_t j = 0;

#pragma omp parallel for private(j) schedule(dynamic, 1)
        for (j = 0; j < nsolutions; j++) {
            if (observer && observer->shouldStop()) {
                continue;
            }
            std::vector<double> alphar, alphai, beta;

            if (br.type == TWIST::BranchType::pulse) {
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
                std::optional<TWIST::Pulse::PulseCollocator> pulse;
#pragma omp critical
                {
                    pulse.emplace(file, br.group_path, (int)j);
                }
                pulse->spectrum(alphar, alphai, beta, strategy, false, NULL);
#pragma omp critical
                {
                    H5::Group sol_grp = sols.openGroup(fmt::format("{}", j));
                    write_spectrum_group(sol_grp, alphar, alphai, beta);
                    pulse.reset();
                    count += 1;
                    if (observer) {
                        TWIST::ProgressEvent prog;
                        prog.fraction = (nsolutions > 0) ? ((double)count / (double)nsolutions) : 1.0;
                        prog.current_step = count;
                        prog.total_steps = (int)nsolutions;
                        prog.status_text = fmt::format("Spectrum {}/{} ({})", count, nsolutions, br.name);
                        observer->onProgress(prog);
                    }
                    else {
                        pbar2.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsolutions, ndigits) });
                        pbars.tick<1lu>();
                    }
                }
#endif
            }
            else {
                std::optional<TWIST::Collocator> collocator;
#pragma omp critical
                {
                    collocator.emplace(file, br.group_path, (int)j);
                }
                collocator->spectrum(alphar, alphai, beta, strategy, false, NULL);
#pragma omp critical
                {
                    H5::Group sol_grp = sols.openGroup(fmt::format("{}", j));
                    write_spectrum_group(sol_grp, alphar, alphai, beta);
                    collocator.reset();
                    count += 1;
                    if (observer) {
                        TWIST::ProgressEvent prog;
                        prog.fraction = (nsolutions > 0) ? ((double)count / (double)nsolutions) : 1.0;
                        prog.current_step = count;
                        prog.total_steps = (int)nsolutions;
                        prog.status_text = fmt::format("Spectrum {}/{} ({})", count, nsolutions, br.name);
                        observer->onProgress(prog);
                    }
                    else {
                        pbar2.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsolutions, ndigits) });
                        pbars.tick<1lu>();
                    }
                }
            }
        }

        sync_v2_branch_summary(file, br);
        if (!observer) {
            pbars.tick<0lu>();
        }
    }
}

void evaluate_spectrum_for_each_solution_inplace_distributed(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy, const TWIST::ExistingDataPolicy policy, TWIST::RunObserver *observer)
{
    evaluate_spectrum_for_each_solution_inplace_distributed(files_to_steady_targets(files), strategy, policy, observer);
}


void locate_all_saddle_nodes_inplace(const std::string &file, TWIST::Collocator &, const std::string &branch_group_path)
{
    size_t i;
    bool converged;
    H5::H5File h5_file(file, H5F_ACC_RDWR);
    const TWIST::BranchInfo br = resolve_postprocess_branch(h5_file, branch_group_path);
    H5::Group sols = TWIST::open_solutions_group(h5_file, br);
    size_t nsolutions = br.nsolutions;
    bool modified = false;

    for (i = 0; i + 1 < nsolutions; i++) {
        if (is_saddle_node_solution(sols, (int)i) || is_saddle_node_solution(sols, (int)(i + 1))) {
            continue;
        }
        TWIST::Collocator collocator1(h5_file, br.group_path, (int)i);
        TWIST::Collocator collocator2(h5_file, br.group_path, (int)(i + 1));

        if (collocator1.getDirection() != collocator2.getDirection()) {
            fmt::println("Saddle node between solutions {} and {} in {}", i, i + 1, br.name);
            converged = collocator1.locateSaddleNode();
            if (converged) {
                insert_solution_at_index(h5_file, br, (int)(i + 1), (int)nsolutions, collocator1, TWIST::SolutionTypes::saddleNode);
                nsolutions++;
                i++;
                modified = true;
                continue;
            }
            converged = collocator2.locateSaddleNode();
            if (converged) {
                insert_solution_at_index(h5_file, br, (int)(i + 1), (int)nsolutions, collocator2, TWIST::SolutionTypes::saddleNode);
                nsolutions++;
                i++;
                modified = true;
                continue;
            }
        }
    }
    if (modified) {
        sync_v2_branch_summary(h5_file, br);
    }
}

bool is_between(double x, double a, double b)
{
    if (b < a) {
        std::swap(a, b);
    }
    return (a <= x) && (x <= b);
}


void locate_all_hopf_points_inplace_new(const std::string &file, const std::string &branch_group_path)
{
    size_t nsolutions, i, j, N;
    bool converged;
    int npairs1, npairs2, nunstable1, nunstable2, count;
    double parmin, parmax, tmp1, tmp2;
    double *alphar = nullptr, *alphai = nullptr, *beta = nullptr;
    std::vector<std::tuple<size_t, double, std::vector<std::complex<double>>, TWIST::Collocator>> all_computed;
    std::vector<std::complex<double>> unstable1, unstable2;

    TWIST::ContinuationBounds bounds = {
        .ds = 1e-3,
        .dsmin = 1e-12,
        .dsmax = 1,
        .parmin = -std::numeric_limits<double>::infinity(),
        .parmax = +std::numeric_limits<double>::infinity(),
        .geps = 1e-12,
        .min_nodes_adapt = 20,
        .max_nodes_adapt = 20,
        .allow_mesh_adaptation = 0,
    };

    H5::H5File solution_data(file, H5F_ACC_RDWR);
    const TWIST::BranchInfo br = resolve_postprocess_branch(solution_data, branch_group_path);
    H5::Group sols = TWIST::open_solutions_group(solution_data, br);
    nsolutions = br.nsolutions;
    bool modified = false;

    if (!sols.nameExists("0") || !sols.openGroup("0").nameExists("spectrum")) {
        fmt::println("skipping '{}' because no spectrum data was found\n"
                     "make sure to run `twist postprocess {} -s` before (or with) bifurcation detection",
        format_branch_target_label(file, branch_group_path), file);
        return;
    }

    for (i = 1; i < nsolutions; i++) {
        if (is_torus_point_solution(sols, (int)i) || is_torus_point_solution(sols, (int)(i - 1))) {
            continue;
        }
        H5::Group group1 = sols.openGroup(fmt::format("{}/spectrum", i - 0));
        H5::Group group2 = sols.openGroup(fmt::format("{}/spectrum", i - 1));

        deserialize(group1, "alphar", alphar, N);
        deserialize(group1, "alphai", alphai, N);
        deserialize(group1, "beta", beta, N);
        TWIST::Bifurcation::get_unstable_pairs(unstable1, alphar, alphai, beta, N);
        npairs1 = TWIST::Bifurcation::count_complex_pairs(alphar, alphai, beta, N);
        nunstable1 = TWIST::Bifurcation::count_unstable(alphar, alphai, beta, N);

        deserialize(group2, "alphar", alphar, N);
        deserialize(group2, "alphai", alphai, N);
        deserialize(group2, "beta", beta, N);
        TWIST::Bifurcation::get_unstable_pairs(unstable2, alphar, alphai, beta, N);
        npairs2 = TWIST::Bifurcation::count_complex_pairs(alphar, alphai, beta, N);
        nunstable2 = TWIST::Bifurcation::count_unstable(alphar, alphai, beta, N);

        bool cond1 = npairs1 != npairs2;
        bool cond2 = nunstable1 != nunstable2;
        bool cond3 = (nunstable1 & 1) == (nunstable2 & 1);
        bool hopf_occurred = cond1 && cond2 && cond3;

        if (hopf_occurred) {
            assert((unstable1.size() & 1) == 0);
            assert((unstable2.size() & 1) == 0);

            fmt::println("Hopf bifurcation detected between solutions {} and {} in {}", i - 1, i, br.name);
            fmt::println("went from {} to {} pairs", npairs2, npairs1);
            TWIST::Collocator collocator1(solution_data, br.group_path, (int)(i - 0));
            TWIST::Collocator collocator2(solution_data, br.group_path, (int)(i - 1));
            parmin = collocator1.getContinuationParameterValue();
            parmax = collocator2.getContinuationParameterValue();
            if (parmax < parmin) {
                std::swap(parmin, parmax);
            }
            bounds.parmin = parmin;
            bounds.parmax = parmax;
            std::sort(unstable1.begin(), unstable1.end(), [](const std::complex<double> &a, const std::complex<double> &b) { return a.real() < b.real(); });
            std::sort(unstable2.begin(), unstable2.end(), [](const std::complex<double> &a, const std::complex<double> &b) { return a.real() < b.real(); });
            count = 0;

            if (npairs2 < npairs1) {
                for (j = 0; j < unstable1.size(); j += 2) {
                    TWIST::Collocator collocator(solution_data, br.group_path, (int)i);
                    bounds.ds = 1e-3;
                    double omega_refined = 0.0;
                    size_t psi_len = collocator.NUnknowns();
                    std::vector<std::complex<double>> psi_buf(psi_len);
                    converged = collocator.locateTorusPoint(bounds, unstable1, j, &omega_refined, psi_buf.data(), &psi_len);
                    if (converged) {
                        if (is_between(collocator.getContinuationParameterValue(), parmin, parmax)) {
                            count++;
                            psi_buf.resize(psi_len);
                            all_computed.push_back({ i, omega_refined, std::move(psi_buf), collocator });
                        }
                    }
                    if ((npairs1 - npairs2) <= count) {
                        break;
                    }
                }
            }
            else {
                for (j = 0; j < unstable2.size(); j += 2) {
                    TWIST::Collocator collocator(solution_data, br.group_path, (int)(i - 1));
                    bounds.ds = 1e-3;
                    double omega_refined = 0.0;
                    size_t psi_len = collocator.NUnknowns();
                    std::vector<std::complex<double>> psi_buf(psi_len);
                    converged = collocator.locateTorusPoint(bounds, unstable2, j, &omega_refined, psi_buf.data(), &psi_len);
                    if (converged) {
                        if (is_between(collocator.getContinuationParameterValue(), parmin, parmax)) {
                            count++;
                            psi_buf.resize(psi_len);
                            all_computed.push_back({ i, omega_refined, std::move(psi_buf), collocator });
                        }
                    }
                    if ((npairs2 - npairs1) <= count) {
                        break;
                    }
                }
            }

            std::sort(all_computed.begin(), all_computed.end(), [](const auto &a, const auto &b) { return std::get<3>(a).getContinuationParameterValue() < std::get<3>(b).getContinuationParameterValue(); });
            tmp1 = collocator1.getContinuationParameterValue();
            tmp2 = collocator2.getContinuationParameterValue();
            if (tmp2 > tmp1) {
                std::reverse(all_computed.begin(), all_computed.end());
            }
            for (auto &[_1, omega_val, psi_vec, collocator] : all_computed) {
                insert_solution_at_index(solution_data, br, (int)i, (int)nsolutions, collocator, TWIST::SolutionTypes::torusPoint);
                H5::Group sol_group = sols.openGroup(fmt::format("{}", i));
                H5::Group hopf_group = sol_group.createGroup("hopf_info");
                std::vector<double> psi_real(psi_vec.size()), psi_imag(psi_vec.size());
                for (size_t q = 0; q < psi_vec.size(); q++) {
                    psi_real[q] = psi_vec[q].real();
                    psi_imag[q] = psi_vec[q].imag();
                }
                write_attr<double>(hopf_group, "omega", omega_val);
                write_attr<double>(hopf_group, "period_0", (omega_val > 0.0) ? (2.0 * M_PI / omega_val) : 0.0);
                serialize<double>(hopf_group, "omega", omega_val);
                serialize<double, 1>(hopf_group, "psi_real", psi_real.data(), { psi_real.size() });
                serialize<double, 1>(hopf_group, "psi_imag", psi_imag.data(), { psi_imag.size() });
                nsolutions++;
                i++;
                modified = true;
            }
            all_computed.clear();
            if (count < std::abs(npairs1 - npairs2)) {
                fmt::print(COLOR_YELLOW "[Warning]: Only {} of the {} bifurcation points were able to be found. " COLOR_RESET, count, std::abs(npairs1 - npairs2));
                fmt::print(COLOR_YELLOW "This is likely due to discretization errors between the two successive meshes. " COLOR_RESET);
                fmt::println(COLOR_YELLOW "A likely fix would be to use a smaller step size in this region during continuation. " COLOR_RESET);
            }
        }
    }

    if (modified) {
        sync_v2_branch_summary(solution_data, br);
    }

    if (alphar) {
        free(alphar);
    }
    if (alphai) {
        free(alphai);
    }
    if (beta) {
        free(beta);
    }
}


TWIST::Bifurcation::SpatialFloquetPDWorkspace::~SpatialFloquetPDWorkspace()
{
    free(m_buf_m);
    free(m_buf_z);
    free(m_buf_ar);
    free(m_wr);
    free(m_wi);
    free(m_schur_work);
    free(m_log_mag);
    free(m_ptrs_m);
    free(m_ptrs_z);
    free(m_ipiv);
    free(m_sgn);
    free(m_is_real);
}

void TWIST::Bifurcation::SpatialFloquetPDWorkspace::reserve(size_t n, size_t m)
{
    if (n <= m_cap_n && m <= m_cap_m) {
        return;
    }
    const size_t new_n = std::max(n, m_cap_n);
    const size_t new_m = std::max(m, m_cap_m);
    const size_t nm2 = new_n * new_m * new_m;
    const size_t sw_len = 4 * new_n * new_m * new_m + 32 * new_m + 64;

    m_buf_m = (double *)realloc(m_buf_m, nm2 * sizeof(double));
    m_buf_z = (double *)realloc(m_buf_z, nm2 * sizeof(double));
    m_buf_ar = (double *)realloc(m_buf_ar, new_m * new_m * sizeof(double));
    m_wr = (double *)realloc(m_wr, new_m * sizeof(double));
    m_wi = (double *)realloc(m_wi, new_m * sizeof(double));
    m_schur_work = (double *)realloc(m_schur_work, sw_len * sizeof(double));
    m_log_mag = (double *)realloc(m_log_mag, new_m * sizeof(double));
    m_ptrs_m = (double **)realloc(m_ptrs_m, new_n * sizeof(double *));
    m_ptrs_z = (double **)realloc(m_ptrs_z, new_n * sizeof(double *));
    m_ipiv = (int *)realloc(m_ipiv, new_m * sizeof(int));
    m_sgn = (int *)realloc(m_sgn, new_m * sizeof(int));
    m_is_real = (int *)realloc(m_is_real, new_m * sizeof(int));

    m_cap_n = new_n;
    m_cap_m = new_m;
}

TWIST::Bifurcation::BPDetectionWorkspace::~BPDetectionWorkspace()
{
    free(m_t_prev);
    free(m_h_prev);
    free(m_tan_prev);
    free(m_yp_prev);
    free(m_v_curr);
    free(m_e_last);
    free(m_t_raw);
    free(m_tan_interp);
    free(m_yp_interp);
}

void TWIST::Bifurcation::BPDetectionWorkspace::reserveNodes(size_t nnodes)
{
    if (nnodes <= m_cap_nodes) {
        return;
    }
    const size_t new_nodes = std::max(nnodes, m_cap_nodes);
    m_t_prev = (double *)realloc(m_t_prev, new_nodes * sizeof(double));
    m_h_prev = (double *)realloc(m_h_prev, (new_nodes > 1 ? new_nodes - 1 : 1) * sizeof(double));
    m_cap_nodes = new_nodes;
}

void TWIST::Bifurcation::BPDetectionWorkspace::reserveSpatial(size_t n_total)
{
    if (n_total <= m_cap_spatial) {
        return;
    }
    const size_t new_n = std::max(n_total, m_cap_spatial);
    m_tan_prev = (double *)realloc(m_tan_prev, (new_n + 2) * sizeof(double));
    m_yp_prev = (double *)realloc(m_yp_prev, new_n * sizeof(double));
    m_v_curr = (double *)realloc(m_v_curr, (new_n + 2) * sizeof(double));
    m_e_last = (double *)realloc(m_e_last, (new_n + 2) * sizeof(double));
    m_t_raw = (double *)realloc(m_t_raw, (new_n + 2) * sizeof(double));
    m_tan_interp = (double *)realloc(m_tan_interp, (new_n + 2) * sizeof(double));
    m_yp_interp = (double *)realloc(m_yp_interp, new_n * sizeof(double));
    m_cap_spatial = new_n;
}

namespace
{
    SpatialFloquetPDInfo evaluate_spatial_floquet_pd_impl(TWIST::Collocator &col, TWIST::Bifurcation::SpatialFloquetPDWorkspace &ws)
    {
        SpatialFloquetPDInfo info_out;
        const size_t nnodes = col.getNNodes();
        if (nnodes < 2) {
            return info_out;
        }
        const size_t n = nnodes - 1;
        const size_t m = col.getNode();
        const size_t s = col.getNStages();
        if (m == 0) {
            return info_out;
        }

        const bool is_sw = col.isStandingWave();
        const size_t nalg = is_sw ? col.standingWaveContext().nalg : 0;
        const size_t m_eff = m - nalg;
        if (m_eff == 0) {
            return info_out;
        }

        ws.reserve(n, m);
        ws.m_bc.makePeriodic((ptrdiff_t)m, 0);
        if (is_sw) {
            ws.m_mat.updateStandingWave(col.standingWaveContext(), (ptrdiff_t)nnodes, (ptrdiff_t)s, 0, col.unscaledSpatialPeriod(), col.h(), col.y(), col.p(), (int *)col.pmask(), nullptr, &ws.m_bc);
        }
        else {
            ws.m_mat.update(col.fjac(), col.pjac(), (ptrdiff_t)nnodes, (ptrdiff_t)m, (ptrdiff_t)s, 0, col.unscaledSpatialPeriod(), col.h(), col.y(), col.p(), (int *)col.pmask(), nullptr, &ws.m_bc);
        }

        const int nt_fac = choose_omp_threads<double>((ptrdiff_t)n, 7.7 * (double)m * (double)m * (double)m, 8.0e5);
#pragma omp parallel for if (nt_fac > 1) num_threads(nt_fac)
        for (ptrdiff_t k = 0; k < (ptrdiff_t)n; k++) {
            ws.m_mat.m_partitions[k].condense();
        }

        const size_t mm = m_eff * m_eff;
        for (size_t k = 0; k < n; k++) {
            ws.m_ptrs_m[k] = &ws.m_buf_m[k * mm];
            ws.m_ptrs_z[k] = &ws.m_buf_z[k * mm];

            const auto &part = ws.m_mat.m_partitions[k];
            const ptrdiff_t ldA = part.ldA();
            const double *AL = part.ALs();
            const double *AR = part.ARs();
            double *Mk = ws.m_ptrs_m[k];

            if (nalg == 0) {
                for (size_t col_i = 0; col_i < m; col_i++) {
                    for (size_t row_i = 0; row_i < m; row_i++) {
                        ws.m_buf_ar[col_i * m + row_i] = AR[col_i * (size_t)ldA + row_i];
                        Mk[col_i * m + row_i] = -AL[col_i * (size_t)ldA + row_i];
                    }
                }
            }
            else {
                // In standing-wave mode with algebraic variables, AR has zero algebraic rows
                // (g(y_k) = 0 depends only on y_k). Condense out the algebraic variables at node k
                // via Schur complement: AL_red = AL_dd - AL_da * AL_aa^{-1} * AL_ad.
                const TWIST::StandingWaveContext &sw = col.standingWaveContext();
                const int *d_idx = sw.diff_indices;
                const int *a_idx = sw.alg_indices;

                double A_aa[nalg * nalg];
                double A_ad[nalg * m_eff];
                int ipiv_a[nalg];

                for (size_t c = 0; c < nalg; c++) {
                    const size_t col_a = (size_t)a_idx[c];
                    for (size_t r = 0; r < nalg; r++) {
                        A_aa[c * nalg + r] = AL[col_a * (size_t)ldA + (size_t)a_idx[r]];
                    }
                }
                for (size_t c = 0; c < m_eff; c++) {
                    const size_t col_d = (size_t)d_idx[c];
                    for (size_t r = 0; r < nalg; r++) {
                        A_ad[c * nalg + r] = AL[col_d * (size_t)ldA + (size_t)a_idx[r]];
                    }
                }
                int info_a = 0;
                ::dgesv((int)nalg, (int)m_eff, A_aa, (int)nalg, ipiv_a, A_ad, (int)nalg, &info_a);
                if (info_a != 0) {
                    return info_out;
                }

                for (size_t c = 0; c < m_eff; c++) {
                    const size_t col_d = (size_t)d_idx[c];
                    for (size_t r = 0; r < m_eff; r++) {
                        const size_t row_d = (size_t)d_idx[r];
                        double al_val = AL[col_d * (size_t)ldA + row_d];
                        for (size_t a = 0; a < nalg; a++) {
                            al_val -= AL[(size_t)a_idx[a] * (size_t)ldA + row_d] * A_ad[c * nalg + a];
                        }
                        ws.m_buf_ar[c * m_eff + r] = AR[col_d * (size_t)ldA + row_d];
                        Mk[c * m_eff + r] = -al_val;
                    }
                }
            }

            int lapack_info = 0;
            ::dgetrf((int)m_eff, (int)m_eff, ws.m_buf_ar, (int)m_eff, ws.m_ipiv, &lapack_info);
            if (lapack_info != 0) {
                return info_out;
            }
            ::dgetrs("N", (int)m_eff, (int)m_eff, ws.m_buf_ar, (int)m_eff, ws.m_ipiv, Mk, (int)m_eff, &lapack_info);
            if (lapack_info != 0) {
                return info_out;
            }
        }

        TWIST::Krylov::periodic_real_schur(n, m_eff, ws.m_ptrs_m, ws.m_ptrs_z, ws.m_wr, ws.m_wi, ws.m_schur_work);

        // Extract overflow-safe (is_real, sign, log|mu|) directly from periodic Schur blocks
        const size_t m_orig = m;
        (void)m_orig;
        size_t j = 0;
        const double *H_last = ws.m_ptrs_m[n - 1];
        while (j < m_eff) {
            if (j + 1 < m_eff && std::abs(H_last[j * m_eff + (j + 1)]) > 0.0) {
                double P[4] = { 1.0, 0.0, 0.0, 1.0 }; // col-major 2x2
                double scale_log = 0.0;
                bool zero_block = false;
                for (size_t k = 0; k < n; k++) {
                    const double *Hk = ws.m_ptrs_m[k];
                    const double h00 = Hk[j * m_eff + j];
                    const double h10 = Hk[j * m_eff + (j + 1)];
                    const double h01 = Hk[(j + 1) * m_eff + j];
                    const double h11 = Hk[(j + 1) * m_eff + (j + 1)];
                    const double p00 = h00 * P[0] + h01 * P[1];
                    const double p10 = h10 * P[0] + h11 * P[1];
                    const double p01 = h00 * P[2] + h01 * P[3];
                    const double p11 = h10 * P[2] + h11 * P[3];
                    const double mx = std::max({ std::abs(p00), std::abs(p10), std::abs(p01), std::abs(p11) });
                    if (mx == 0.0 || !std::isfinite(mx)) {
                        zero_block = true;
                        break;
                    }
                    const double inv = 1.0 / mx;
                    P[0] = p00 * inv;
                    P[1] = p10 * inv;
                    P[2] = p01 * inv;
                    P[3] = p11 * inv;
                    scale_log += std::log(mx);
                }

                if (zero_block) {
                    ws.m_is_real[j] = 1;
                    ws.m_sgn[j] = 0;
                    ws.m_log_mag[j] = -std::numeric_limits<double>::infinity();
                    ws.m_is_real[j + 1] = 1;
                    ws.m_sgn[j + 1] = 0;
                    ws.m_log_mag[j + 1] = -std::numeric_limits<double>::infinity();
                }
                else {
                    const double tr = 0.5 * (P[0] + P[3]);
                    const double disc = (P[0] - tr) * (P[0] - tr) + P[1] * P[2];
                    if (disc < 0.0) {
                        const double mag_scaled = std::hypot(tr, std::sqrt(-disc));
                        const double lm = (mag_scaled > 0.0) ? (scale_log + std::log(mag_scaled)) : -std::numeric_limits<double>::infinity();
                        ws.m_is_real[j] = 0;
                        ws.m_sgn[j] = 0;
                        ws.m_log_mag[j] = lm;
                        ws.m_is_real[j + 1] = 0;
                        ws.m_sgn[j + 1] = 0;
                        ws.m_log_mag[j + 1] = lm;
                    }
                    else {
                        const double sq = std::sqrt(disc);
                        const double ev[2] = { tr + sq, tr - sq };
                        for (int q = 0; q < 2; q++) {
                            ws.m_is_real[j + (size_t)q] = 1;
                            if (ev[q] == 0.0) {
                                ws.m_sgn[j + (size_t)q] = 0;
                                ws.m_log_mag[j + (size_t)q] = -std::numeric_limits<double>::infinity();
                            }
                            else {
                                ws.m_sgn[j + (size_t)q] = (ev[q] > 0.0) ? 1 : -1;
                                ws.m_log_mag[j + (size_t)q] = scale_log + std::log(std::abs(ev[q]));
                            }
                        }
                    }
                }
                j += 2;
            }
            else {
                int s_prod = 1;
                double l_sum = 0.0;
                bool is_zero = false;
                for (size_t k = 0; k < n; k++) {
                    const double d = ws.m_ptrs_m[k][j * m_eff + j];
                    if (d == 0.0 || !std::isfinite(d)) {
                        is_zero = true;
                        break;
                    }
                    if (d < 0.0) {
                        s_prod = -s_prod;
                    }
                    l_sum += std::log(std::abs(d));
                }
                ws.m_is_real[j] = 1;
                ws.m_sgn[j] = is_zero ? 0 : s_prod;
                ws.m_log_mag[j] = is_zero ? -std::numeric_limits<double>::infinity() : l_sum;
                j += 1;
            }
        }

        // Identify the single trivial multiplier closest to +1 (log|mu| = 0, sgn = +1)
        size_t triv_idx = 0;
        double min_triv_err = std::numeric_limits<double>::infinity();
        for (size_t q = 0; q < m_eff; q++) {
            if (ws.m_is_real[q] && ws.m_sgn[q] > 0) {
                const double err = std::abs(ws.m_log_mag[q]);
                if (err < min_triv_err) {
                    min_triv_err = err;
                    triv_idx = q;
                }
            }
        }
        if (!std::isfinite(min_triv_err)) {
            for (size_t q = 0; q < m_eff; q++) {
                double err = std::numeric_limits<double>::infinity();
                if (ws.m_is_real[q]) {
                    const double mu_q = (ws.m_sgn[q] == 0) ? 0.0 : (double)ws.m_sgn[q] * std::exp(std::clamp(ws.m_log_mag[q], -700.0, 700.0));
                    err = std::abs(mu_q - 1.0);
                }
                if (err < min_triv_err) {
                    min_triv_err = err;
                    triv_idx = q;
                }
            }
        }

        int n_neg_unstable = 0;
        double best_neg_dist = std::numeric_limits<double>::infinity();
        double best_neg_log_mag = 0.0;
        bool has_neg = false;
        for (size_t q = 0; q < m_eff; q++) {
            if (q == triv_idx) {
                continue;
            }
            if (ws.m_is_real[q] && ws.m_sgn[q] < 0) {
                if (ws.m_log_mag[q] > 0.0) {
                    n_neg_unstable++;
                }
                const double dist = std::abs(ws.m_log_mag[q]);
                if (dist < best_neg_dist) {
                    best_neg_dist = dist;
                    best_neg_log_mag = ws.m_log_mag[q];
                    has_neg = true;
                }
            }
        }

        info_out.valid = true;
        info_out.n_neg_real_unstable = n_neg_unstable;
        info_out.sigma_pd = (n_neg_unstable & 1) ? -1 : 1;
        info_out.trivial_log_err = min_triv_err;
        if (has_neg) {
            info_out.closest_neg_log_mag = best_neg_log_mag;
            info_out.closest_neg_mu = -std::exp(std::clamp(best_neg_log_mag, -700.0, 700.0));
        }
        return info_out;
    }

    size_t find_mesh_interval(const double *t, size_t n_intervals, double xi)
    {
        if (xi <= t[0]) {
            return 0;
        }
        if (xi >= t[n_intervals]) {
            return n_intervals - 1;
        }
        size_t lo = 0;
        size_t hi = n_intervals;
        while (lo + 1 < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (t[mid] <= xi) {
                lo = mid;
            }
            else {
                hi = mid;
            }
        }
        return lo;
    }

    void interp_colloc_vector(const double *t_src, const double *h_src, size_t nnodes_src, size_t s, size_t m, const RP(double) u_src, const double *t_dst, const double *h_dst, size_t nnodes_dst, const double *c_gl, RP(double) u_dst)
    {
        const size_t n_src = nnodes_src - 1;
        const size_t n_dst = nnodes_dst - 1;
        const size_t n_basis = s + 1;

        if (nnodes_src == nnodes_dst && memcmp(t_src, t_dst, nnodes_dst * sizeof(double)) == 0) {
            memcpy(u_dst, u_src, (n_dst * n_basis + 1) * m * sizeof(double));
            return;
        }

        double nodes[32];
        double w[32];
        nodes[0] = 0.0;
        for (size_t j = 0; j < s; j++) {
            nodes[j + 1] = c_gl[j];
        }

        for (size_t e = 0; e < n_dst; e++) {
            const size_t dst_e = e * n_basis * m;
            for (size_t j = 0; j < n_basis; j++) {
                const double xi = (j == 0) ? t_dst[e] : (t_dst[e] + c_gl[j - 1] * h_dst[e]);
                double *dst_pt = &u_dst[dst_e + j * m];

                if (xi >= t_src[n_src]) {
                    memcpy(dst_pt, &u_src[n_src * n_basis * m], m * sizeof(double));
                    continue;
                }

                const size_t ks = find_mesh_interval(t_src, n_src, xi);
                const double theta = (xi - t_src[ks]) / h_src[ks];
                for (size_t l = 0; l < n_basis; l++) {
                    double prod = 1.0;
                    for (size_t q = 0; q < n_basis; q++) {
                        if (q != l) {
                            prod *= (theta - nodes[q]) / (nodes[l] - nodes[q]);
                        }
                    }
                    w[l] = prod;
                }

                memset(dst_pt, 0, m * sizeof(double));
                const size_t src_e = ks * n_basis * m;
                for (size_t l = 0; l < n_basis; l++) {
                    const double wl = w[l];
                    const double *src_pt = &u_src[src_e + l * m];
                    for (size_t d = 0; d < m; d++) {
                        dst_pt[d] += wl * src_pt[d];
                    }
                }
            }
        }
        memcpy(&u_dst[n_dst * n_basis * m], &u_src[n_src * n_basis * m], m * sizeof(double));
    }

    double spatial_l2_dot(size_t nnodes, size_t s, size_t m, const double *h, const double *b_gl, const RP(double) a, const RP(double) b)
    {
        const size_t n = nnodes - 1;
        const size_t n_basis = s + 1;
        double acc = 0.0;
        for (size_t e = 0; e < n; e++) {
            const double he = h[e];
            const size_t off_e = e * n_basis * m;
            double sub_acc = 0.0;
            for (size_t j = 0; j < s; j++) {
                const double bj = b_gl[j];
                const double *aj = &a[off_e + (j + 1) * m];
                const double *bj_vec = &b[off_e + (j + 1) * m];
                double d_acc = 0.0;
                for (size_t d = 0; d < m; d++) {
                    d_acc += aj[d] * bj_vec[d];
                }
                sub_acc += bj * d_acc;
            }
            acc += he * sub_acc;
        }
        return acc;
    }

    double cont_dot(size_t nnodes, size_t s, size_t m, const double *h, const double *b_gl, const RP(double) a, const RP(double) b)
    {
        const size_t n_spatial = ((nnodes - 1) * (s + 1) + 1) * m;
        return spatial_l2_dot(nnodes, s, m, h, b_gl, a, b) + a[n_spatial] * b[n_spatial] + a[n_spatial + 1] * b[n_spatial + 1];
    }

    void fill_exact_yp(TWIST::Collocator &col)
    {
        const size_t nnodes = col.getNNodes();
        const size_t n = nnodes - 1;
        const size_t s = col.getNStages();
        const size_t m = col.getNode();
        const double scale = col.unscaledSpatialPeriod();
        const double *Y = col.y();
        double *Yp = col.yp();
        func_t fn = col.func();
        double *p = col.p();

        for (size_t e = 0; e < n; e++) {
            const size_t off = e * (s + 1) * m;
            for (size_t j = 0; j <= s; j++) {
                fn(&Y[off + j * m], p, &Yp[off + j * m]);
                for (size_t d = 0; d < m; d++) {
                    Yp[off + j * m + d] *= scale;
                }
            }
        }
        const size_t off_end = n * (s + 1) * m;
        fn(&Y[off_end], p, &Yp[off_end]);
        for (size_t d = 0; d < m; d++) {
            Yp[off_end + d] *= scale;
        }
    }

    void tag_regular_solution_stype(H5::Group &sols_grp, int tag_idx, TWIST::SolutionTypes new_type)
    {
        H5::Group sol_tag = sols_grp.openGroup(fmt::format("{}", tag_idx));
        const TWIST::SolutionTypes existing_st = read_solution_stype(sols_grp, tag_idx);
        if (existing_st == TWIST::SolutionTypes::regular) {
            if (sol_tag.attrExists("solution_type_id")) {
                write_attr<uint64_t>(sol_tag, "solution_type_id", (uint64_t)new_type);
                write_attr_str(sol_tag, "solution_type", TWIST::solution_type_name(new_type));
            }
            else if (sol_tag.nameExists("stype")) {
                H5::DataSet dset = sol_tag.openDataSet("stype");
                uint64_t val = (uint64_t)new_type;
                dset.write(&val, H5::PredType::NATIVE_UINT64);
            }
        }
    }
} // namespace

SpatialFloquetPDInfo evaluate_spatial_floquet_pd(TWIST::Collocator &col)
{
    TWIST::Bifurcation::SpatialFloquetPDWorkspace ws;
    return evaluate_spatial_floquet_pd_impl(col, ws);
}

std::vector<StandardBifurcationBracket> detect_all_branch_points_inplace(const std::string &file, bool tag_stype, const std::string &branch_group_path)
{
    std::vector<StandardBifurcationBracket> brackets;
    H5::H5File h5_file(file, tag_stype ? H5F_ACC_RDWR : H5F_ACC_RDONLY);
    const TWIST::BranchInfo br_info = resolve_postprocess_branch(h5_file, branch_group_path);
    H5::Group sols = TWIST::open_solutions_group(h5_file, br_info);
    const size_t nsolutions = br_info.nsolutions;
    if (nsolutions < 2) {
        return brackets;
    }

    TWIST::Bifurcation::BPDetectionWorkspace ws;
    size_t nnodes_prev = 0, s_prev = 0, m_prev = 0;
    int sigma_prev = 0;
    double param_prev = 0.0, speed_prev = 0.0;
    bool have_prev = false;
    bool modified = false;

    for (size_t k = 0; k < nsolutions; k++) {
        TWIST::Collocator col(h5_file, br_info.group_path, (int)k);
        const ptrdiff_t pindex = col.getContinuationParameterIndex();
        const size_t np = col.getNParam();
        if (pindex <= 0 || (size_t)pindex >= np) {
            fmt::println(COLOR_YELLOW "[BranchPoint] skipping '{}': invalid continuation parameter index ({})" COLOR_RESET, file, pindex);
            return brackets;
        }

        const size_t nnodes = col.getNNodes();
        const size_t n = nnodes - 1;
        const size_t s = col.getNStages();
        const size_t m = col.getNode();
        const size_t n_spatial = (n * (s + 1) + 1) * m;
        const size_t N2 = n_spatial + 2;

        ws.reserveNodes(nnodes);
        ws.reserveSpatial(n_spatial);

        fill_exact_yp(col);
        int flip_phi = 1;
        if (have_prev) {
            interp_colloc_vector(ws.m_t_prev, ws.m_h_prev, nnodes_prev, s_prev, m_prev, ws.m_yp_prev, col.t(), col.h(), nnodes, col.colC(), ws.m_yp_interp);
            const double d_phi = spatial_l2_dot(nnodes, s, m, col.h(), col.colB(), ws.m_yp_interp, col.yp());
            if (d_phi < 0.0) {
                flip_phi = -1;
            }
        }

        if (!have_prev) {
            double *ns = col.nullspace();
            double nrm2 = 0.0;
            bool ok = true;
            for (size_t q = 0; q < N2; q++) {
                if (!std::isfinite(ns[q])) {
                    ok = false;
                    break;
                }
                nrm2 += ns[q] * ns[q];
            }
            if (!ok || nrm2 == 0.0) {
                col.generateNullspace();
                ns = col.nullspace();
                nrm2 = 0.0;
                for (size_t q = 0; q < N2; q++) {
                    nrm2 += ns[q] * ns[q];
                }
            }
            const double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
            for (size_t q = 0; q < N2; q++) {
                ws.m_v_curr[q] = ns[q] * inv;
            }
        }
        else {
            interp_colloc_vector(ws.m_t_prev, ws.m_h_prev, nnodes_prev, s_prev, m_prev, ws.m_tan_prev, col.t(), col.h(), nnodes, col.colC(), ws.m_v_curr);
            ws.m_v_curr[n_spatial] = ws.m_tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev)];
            ws.m_v_curr[n_spatial + 1] = ws.m_tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev) + 1];
            double nrm2 = 0.0;
            for (size_t q = 0; q < N2; q++) {
                nrm2 += ws.m_v_curr[q] * ws.m_v_curr[q];
            }
            const double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
            for (size_t q = 0; q < N2; q++) {
                ws.m_v_curr[q] *= inv;
            }
        }

        memset(ws.m_e_last, 0, (N2 - 1) * sizeof(double));
        ws.m_e_last[N2 - 1] = 1.0;

        double Mx = 0.0;
        bool solve_ok = false;
        try {
            TWIST::Sparse::RealCSCMatrix J = col.getContinuationJacobian(ws.m_v_curr);
            auto det_res = J.det();
            Mx = det_res.first;
            if (std::isfinite(Mx) && Mx != 0.0) {
                J.solve(ws.m_e_last, ws.m_t_raw);
                solve_ok = true;
            }
        }
        catch (...) {
            solve_ok = false;
        }

        // Fallback if interpolated border happened to be orthogonal to ker(M)
        if (!solve_ok && have_prev) {
            double *ns = col.nullspace();
            double nrm2 = 0.0;
            for (size_t q = 0; q < N2; q++) {
                nrm2 += std::isfinite(ns[q]) ? (ns[q] * ns[q]) : 0.0;
            }
            if (nrm2 == 0.0) {
                col.generateNullspace();
                ns = col.nullspace();
                nrm2 = 0.0;
                for (size_t q = 0; q < N2; q++) {
                    nrm2 += ns[q] * ns[q];
                }
            }
            if (nrm2 > 0.0) {
                const double inv = 1.0 / std::sqrt(nrm2);
                for (size_t q = 0; q < N2; q++) {
                    ws.m_v_curr[q] = ns[q] * inv;
                }
                try {
                    TWIST::Sparse::RealCSCMatrix J = col.getContinuationJacobian(ws.m_v_curr);
                    auto det_res = J.det();
                    Mx = det_res.first;
                    if (std::isfinite(Mx) && Mx != 0.0) {
                        J.solve(ws.m_e_last, ws.m_t_raw);
                        solve_ok = true;
                    }
                }
                catch (...) {
                    solve_ok = false;
                }
            }
        }

        const double param_curr = col.getContinuationParameterValue();
        const double speed_curr = col.waveSpeed();

        if (!solve_ok) {
            if (have_prev) {
                StandardBifurcationBracket br;
                br.index_left = (int)(k - 1);
                br.index_right = (int)k;
                br.tag_index = (int)k;
                br.param_left = param_prev;
                br.param_right = param_curr;
                br.speed_left = speed_prev;
                br.speed_right = speed_curr;
                br.metric_left = (double)sigma_prev;
                br.metric_right = 0.0;
                br.type = TWIST::SolutionTypes::branchPoint;
                brackets.push_back(br);
                fmt::println("[BranchPoint] singular continuation Jacobian near solution {} (param = {:.6e}, c = {:.6f})", k, param_curr, speed_curr);
                if (tag_stype) {
                    tag_regular_solution_stype(h5_file, br.tag_index, TWIST::SolutionTypes::branchPoint);
                }
            }
            have_prev = false;
            continue;
        }

        const double t_norm = std::sqrt(std::max(1e-300, cont_dot(nnodes, s, m, col.h(), col.colB(), ws.m_t_raw, ws.m_t_raw)));
        const double inv_tn = 1.0 / t_norm;
        for (size_t q = 0; q < N2; q++) {
            ws.m_t_raw[q] *= inv_tn;
        }

        int flip_t = 1;
        if (have_prev) {
            interp_colloc_vector(ws.m_t_prev, ws.m_h_prev, nnodes_prev, s_prev, m_prev, ws.m_tan_prev, col.t(), col.h(), nnodes, col.colC(), ws.m_tan_interp);
            ws.m_tan_interp[n_spatial] = ws.m_tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev)];
            ws.m_tan_interp[n_spatial + 1] = ws.m_tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev) + 1];
            const double d_t = cont_dot(nnodes, s, m, col.h(), col.colB(), ws.m_tan_interp, ws.m_t_raw);
            if (d_t < 0.0) {
                flip_t = -1;
            }
        }

        const int mesh_sign = (((n * s * m) & 1) != 0) ? -1 : 1;
        const int det_sign = (Mx > 0.0) ? 1 : -1;
        const int sigma_curr = mesh_sign * flip_t * flip_phi * det_sign;

        if (have_prev && sigma_curr != sigma_prev) {
            const bool already_marked = is_branch_point_solution(sols, (int)(k - 1)) || is_branch_point_solution(sols, (int)k);
            int tag_idx = (int)k;
            if ((k - 1) > 0) {
                const auto st_p = read_solution_stype(sols, (int)(k - 1));
                const auto st_c = read_solution_stype(sols, (int)k);
                if (st_c != TWIST::SolutionTypes::regular && st_p == TWIST::SolutionTypes::regular) {
                    tag_idx = (int)(k - 1);
                }
            }

            StandardBifurcationBracket br;
            br.index_left = (int)(k - 1);
            br.index_right = (int)k;
            br.tag_index = tag_idx;
            br.param_left = param_prev;
            br.param_right = param_curr;
            br.speed_left = speed_prev;
            br.speed_right = speed_curr;
            br.metric_left = (double)sigma_prev;
            br.metric_right = (double)sigma_curr;
            br.type = TWIST::SolutionTypes::branchPoint;
            brackets.push_back(br);

            if (!already_marked) {
                fmt::println("[BranchPoint] detected between solutions {} and {} in {} (param: {:.6e} -> {:.6e}, c: {:.6f} -> {:.6f})", k - 1, k, br_info.name, param_prev, param_curr, speed_prev, speed_curr);
                if (tag_stype) {
                    tag_regular_solution_stype(sols, tag_idx, TWIST::SolutionTypes::branchPoint);
                    modified = true;
                }
            }
        }

        // Store continuously-oriented tangent & phase derivative for step k + 1
        memcpy(ws.m_t_prev, col.t(), nnodes * sizeof(double));
        memcpy(ws.m_h_prev, col.h(), n * sizeof(double));
        for (size_t q = 0; q < N2; q++) {
            ws.m_tan_prev[q] = (double)flip_t * ws.m_t_raw[q];
        }
        const double *yp_curr = col.yp();
        for (size_t q = 0; q < n_spatial; q++) {
            ws.m_yp_prev[q] = (double)flip_phi * yp_curr[q];
        }
        nnodes_prev = nnodes;
        s_prev = s;
        m_prev = m;
        sigma_prev = sigma_curr;
        param_prev = param_curr;
        speed_prev = speed_curr;
        have_prev = true;
    }

    if (modified) {
        sync_v2_branch_summary(h5_file, br_info);
    }
    fmt::println("Detected {} branch point(s) in '{}'", brackets.size(), format_branch_target_label(file, branch_group_path));
    return brackets;
}

std::vector<StandardBifurcationBracket> detect_all_period_doubling_inplace(const std::string &file, bool tag_stype, const std::string &branch_group_path)
{
    std::vector<StandardBifurcationBracket> brackets;
    H5::H5File h5_file(file, tag_stype ? H5F_ACC_RDWR : H5F_ACC_RDONLY);
    const TWIST::BranchInfo br_info = resolve_postprocess_branch(h5_file, branch_group_path);
    H5::Group sols = TWIST::open_solutions_group(h5_file, br_info);
    const size_t nsolutions = br_info.nsolutions;
    if (nsolutions < 2) {
        return brackets;
    }

    TWIST::Bifurcation::SpatialFloquetPDWorkspace ws;
    SpatialFloquetPDInfo prev_info;
    double param_prev = 0.0, speed_prev = 0.0;
    bool have_prev = false;
    bool modified = false;

    for (size_t k = 0; k < nsolutions; k++) {
        TWIST::Collocator col(h5_file, br_info.group_path, (int)k);
        const SpatialFloquetPDInfo cur_info = evaluate_spatial_floquet_pd_impl(col, ws);
        const double param_curr = col.getContinuationParameterValue();
        const double speed_curr = col.waveSpeed();

        if (!cur_info.valid) {
            fmt::println(COLOR_YELLOW "[PeriodDoubling] warning: spatial monodromy failed at solution {}" COLOR_RESET, k);
            have_prev = false;
            continue;
        }
        if (cur_info.trivial_log_err > 1e-2) {
            fmt::println(COLOR_YELLOW "[PeriodDoubling] warning: large trivial multiplier error ({:.3e}) at solution {}" COLOR_RESET, cur_info.trivial_log_err, k);
        }

        if (have_prev && cur_info.sigma_pd != prev_info.sigma_pd) {
            const bool already_marked = is_period_doubling_solution(sols, (int)(k - 1)) || is_period_doubling_solution(sols, (int)k);
            int tag_idx = (std::abs(prev_info.closest_neg_log_mag) < std::abs(cur_info.closest_neg_log_mag) && (k - 1) > 0) ? (int)(k - 1) : (int)k;

            StandardBifurcationBracket br;
            br.index_left = (int)(k - 1);
            br.index_right = (int)k;
            br.tag_index = tag_idx;
            br.param_left = param_prev;
            br.param_right = param_curr;
            br.speed_left = speed_prev;
            br.speed_right = speed_curr;
            br.metric_left = prev_info.closest_neg_mu;
            br.metric_right = cur_info.closest_neg_mu;
            br.type = TWIST::SolutionTypes::periodDoubling;
            brackets.push_back(br);

            if (!already_marked) {
                fmt::println("[PeriodDoubling] detected between solutions {} and {} in {} (param: {:.6e} -> {:.6e}, c: {:.6f} -> {:.6f}, mu: {:.6e} -> {:.6e}, #mu<-1: {} -> {})", k - 1, k, br_info.name, param_prev, param_curr, speed_prev, speed_curr, prev_info.closest_neg_mu, cur_info.closest_neg_mu, prev_info.n_neg_real_unstable, cur_info.n_neg_real_unstable);
                if (tag_stype) {
                    tag_regular_solution_stype(sols, tag_idx, TWIST::SolutionTypes::periodDoubling);
                    modified = true;
                }
            }
        }

        prev_info = cur_info;
        param_prev = param_curr;
        speed_prev = speed_curr;
        have_prev = true;
    }

    if (modified) {
        sync_v2_branch_summary(h5_file, br_info);
    }
    fmt::println("Detected {} period-doubling bifurcation(s) in '{}'", brackets.size(), format_branch_target_label(file, branch_group_path));
    return brackets;
}

void locate_all_branch_points_inplace_new(const std::string &file, const std::string &branch_group_path)
{
    detect_all_branch_points_inplace(file, true, branch_group_path);
}

bool locate_standing_wave_from_pair(const TWIST::Collocator &col1, const TWIST::Collocator &col2, bool is_bracket, TWIST::Collocator &result_out)
{
    const double c1 = col1.waveSpeed();
    const double c2 = col2.waveSpeed();
    const double a1 = col1.getContinuationParameterValue();
    const double a2 = col2.getContinuationParameterValue();

    TWIST::Collocator sw1(col1);
    TWIST::Collocator sw2(col2);
    if (!sw1.isStandingWave()) {
        sw1.enableStandingWaveMode();
    }
    if (!sw2.isStandingWave()) {
        sw2.enableStandingWaveMode();
    }

    TWIST::ContinuationBounds sw_bounds{};
    sw_bounds.min_nodes_adapt = 2;
    sw_bounds.max_nodes_adapt = -1;
    sw_bounds.allow_mesh_adaptation = 0;
    sw_bounds.geps = 1e-12;
    sw_bounds.stop_on_speed_sign_change = false;

    auto eval_gamma = [&](const TWIST::Collocator &seed, double alpha, double &gamma_out, TWIST::Collocator &sol_out) -> bool {
        TWIST::Collocator trial(seed);
        trial.setContinuationParameterValue(alpha);
        trial.setWaveSpeed(0.0);
        if (trial.solveTWave(1, sw_bounds, 0.0, 1e-6, 40, false)) {
            return false;
        }
        const double g = trial.waveSpeed();
        if (!std::isfinite(g)) {
            return false;
        }
        gamma_out = g;
        sol_out = trial;
        return true;
    };

    const double gamma_tol = 1e-11;
    const double gamma_loose_tol = 1e-9;

    // Linear estimate of the continuation parameter where c = 0
    double alpha_est = a2;
    if (is_bracket) {
        const double denom = std::abs(c1) + std::abs(c2);
        alpha_est = (denom > 0.0) ? (std::abs(c2) * a1 + std::abs(c1) * a2) / denom : 0.5 * (a1 + a2);
    }
    else {
        const double dc = c1 - c2;
        if (std::abs(dc) <= 0.0) {
            return false;
        }
        alpha_est = a2 + (c2 / dc) * (a2 - a1);
    }

    const TWIST::Collocator &init_seed = (std::abs(c1) <= std::abs(c2)) ? sw1 : sw2;
    double gamma_est = 0.0;
    TWIST::Collocator sol_est;
    bool have_est = eval_gamma(init_seed, alpha_est, gamma_est, sol_est);
    if (have_est && std::abs(gamma_est) <= gamma_tol) {
        sol_est.setWaveSpeed(0.0);
        result_out = sol_est;
        return true;
    }

    // Safeguarded secant / bisection on the standing-wave unfolding parameter gamma(alpha) = 0
    const int max_root_iter = 25;
    if (is_bracket) {
        double g1 = 0.0, g2 = 0.0;
        TWIST::Collocator sol1, sol2;
        bool ok1 = eval_gamma(sw1, a1, g1, sol1);
        bool ok2 = eval_gamma(sw2, a2, g2, sol2);
        if (ok1 && std::abs(g1) <= gamma_tol) {
            sol1.setWaveSpeed(0.0);
            result_out = sol1;
            return true;
        }
        if (ok2 && std::abs(g2) <= gamma_tol) {
            sol2.setWaveSpeed(0.0);
            result_out = sol2;
            return true;
        }
        if (!ok1 || !ok2) {
            return false;
        }

        double lo = a1, hi = a2, glo = g1, ghi = g2;
        TWIST::Collocator sol_lo = sol1, sol_hi = sol2;
        if (have_est) {
            if (glo * gamma_est <= 0.0) {
                hi = alpha_est;
                ghi = gamma_est;
                sol_hi = sol_est;
            }
            else if (ghi * gamma_est <= 0.0) {
                lo = alpha_est;
                glo = gamma_est;
                sol_lo = sol_est;
            }
        }
        if (glo * ghi > 0.0) {
            return false;
        }

        int secant_stalls = 0;
        for (int iter = 0; iter < max_root_iter; iter++) {
            const double a_min = std::min(lo, hi);
            const double a_max = std::max(lo, hi);
            double a_next = 0.5 * (lo + hi);
            const double dg = ghi - glo;
            if (secant_stalls < 2 && std::abs(dg) > 1e-15 * std::max(std::abs(glo), std::abs(ghi))) {
                const double a_sec = hi - ghi * (hi - lo) / dg;
                const double margin = 1e-3 * (a_max - a_min);
                if (a_sec > a_min + margin && a_sec < a_max - margin) {
                    a_next = a_sec;
                }
            }
            const TWIST::Collocator &seed = (std::abs(a_next - lo) <= std::abs(a_next - hi)) ? sol_lo : sol_hi;
            double g_next = 0.0;
            TWIST::Collocator sol_next;
            if (!eval_gamma(seed, a_next, g_next, sol_next)) {
                a_next = 0.5 * (lo + hi);
                if (!eval_gamma(seed, a_next, g_next, sol_next)) {
                    return false;
                }
            }
            if (std::abs(g_next) <= gamma_tol) {
                sol_next.setWaveSpeed(0.0);
                result_out = sol_next;
                return true;
            }
            const double old_width = std::abs(hi - lo);
            if (glo * g_next <= 0.0) {
                hi = a_next;
                ghi = g_next;
                sol_hi = sol_next;
            }
            else {
                lo = a_next;
                glo = g_next;
                sol_lo = sol_next;
            }
            const double new_width = std::abs(hi - lo);
            secant_stalls = (new_width > 0.75 * old_width) ? (secant_stalls + 1) : 0;
            if (new_width <= 1e-12 * (1.0 + std::abs(hi))) {
                TWIST::Collocator &best = (std::abs(glo) <= std::abs(ghi)) ? sol_lo : sol_hi;
                if (std::min(std::abs(glo), std::abs(ghi)) <= gamma_loose_tol) {
                    best.setWaveSpeed(0.0);
                    result_out = best;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    // Endpoint extrapolation: secant from (a2, g2) and (alpha_est, gamma_est),
    // switching to bracketed search as soon as gamma changes sign
    double g_prev = 0.0;
    TWIST::Collocator sol_prev;
    if (!eval_gamma(sw2, a2, g_prev, sol_prev)) {
        return false;
    }
    if (std::abs(g_prev) <= gamma_tol) {
        sol_prev.setWaveSpeed(0.0);
        result_out = sol_prev;
        return true;
    }
    double a_prev = a2;
    double a_cur = alpha_est;
    double g_cur = gamma_est;
    TWIST::Collocator sol_cur = sol_est;
    if (!have_est) {
        a_cur = 0.5 * (a2 + alpha_est);
        if (!eval_gamma(sol_prev, a_cur, g_cur, sol_cur)) {
            return false;
        }
        if (std::abs(g_cur) <= gamma_tol) {
            sol_cur.setWaveSpeed(0.0);
            result_out = sol_cur;
            return true;
        }
    }

    const double step_scale = std::max(std::abs(a2 - a1), 1e-6 * (1.0 + std::abs(a2)));
    const double max_span = 5.0 * step_scale;
    bool has_bracket = (g_prev * g_cur <= 0.0);
    double lo = a_prev, hi = a_cur, glo = g_prev, ghi = g_cur;
    TWIST::Collocator sol_lo = sol_prev, sol_hi = sol_cur;
    int secant_stalls = 0;

    for (int iter = 0; iter < max_root_iter; iter++) {
        double a_next = 0.0;
        if (has_bracket) {
            const double a_min = std::min(lo, hi);
            const double a_max = std::max(lo, hi);
            a_next = 0.5 * (lo + hi);
            const double dg = ghi - glo;
            if (secant_stalls < 2 && std::abs(dg) > 1e-15 * std::max(std::abs(glo), std::abs(ghi))) {
                const double a_sec = hi - ghi * (hi - lo) / dg;
                const double margin = 1e-3 * (a_max - a_min);
                if (a_sec > a_min + margin && a_sec < a_max - margin) {
                    a_next = a_sec;
                }
            }
        }
        else {
            const double dg = g_cur - g_prev;
            if (std::abs(dg) <= 1e-15 * std::max(std::abs(g_prev), std::abs(g_cur))) {
                return false;
            }
            a_next = a_cur - g_cur * (a_cur - a_prev) / dg;
            if (std::abs(a_next - a2) > max_span) {
                return false;
            }
        }

        const TWIST::Collocator &seed = has_bracket ? ((std::abs(a_next - lo) <= std::abs(a_next - hi)) ? sol_lo : sol_hi) : sol_cur;
        double g_next = 0.0;
        TWIST::Collocator sol_next;
        if (!eval_gamma(seed, a_next, g_next, sol_next)) {
            if (has_bracket) {
                a_next = 0.5 * (lo + hi);
                if (!eval_gamma(seed, a_next, g_next, sol_next)) {
                    return false;
                }
            }
            else {
                return false;
            }
        }
        if (std::abs(g_next) <= gamma_tol) {
            sol_next.setWaveSpeed(0.0);
            result_out = sol_next;
            return true;
        }

        if (has_bracket) {
            const double old_width = std::abs(hi - lo);
            if (glo * g_next <= 0.0) {
                hi = a_next;
                ghi = g_next;
                sol_hi = sol_next;
            }
            else {
                lo = a_next;
                glo = g_next;
                sol_lo = sol_next;
            }
            const double new_width = std::abs(hi - lo);
            secant_stalls = (new_width > 0.75 * old_width) ? (secant_stalls + 1) : 0;
            if (new_width <= 1e-12 * (1.0 + std::abs(hi))) {
                TWIST::Collocator &best = (std::abs(glo) <= std::abs(ghi)) ? sol_lo : sol_hi;
                if (std::min(std::abs(glo), std::abs(ghi)) <= gamma_loose_tol) {
                    best.setWaveSpeed(0.0);
                    result_out = best;
                    return true;
                }
                return false;
            }
        }
        else {
            if (g_cur * g_next <= 0.0) {
                has_bracket = true;
                lo = a_cur;
                glo = g_cur;
                sol_lo = sol_cur;
                hi = a_next;
                ghi = g_next;
                sol_hi = sol_next;
            }
            else {
                a_prev = a_cur;
                g_prev = g_cur;
                sol_prev = sol_cur;
                a_cur = a_next;
                g_cur = g_next;
                sol_cur = sol_next;
            }
        }
    }
    return false;
}

std::vector<StandardBifurcationBracket> locate_all_standing_waves_inplace(const std::string &file, const std::string &branch_group_path)
{
    std::vector<StandardBifurcationBracket> brackets;
    H5::H5File h5_file(file, H5F_ACC_RDWR);
    const TWIST::BranchInfo br_info = resolve_postprocess_branch(h5_file, branch_group_path);

    // Skip branches that are already standing-wave continuation branches
    if (br_info.standing_wave || br_info.type == TWIST::BranchType::standing) {
        return brackets;
    }

    H5::Group sols = TWIST::open_solutions_group(h5_file, br_info);
    size_t nsolutions = br_info.nsolutions;
    if (nsolutions == 0) {
        return brackets;
    }

    const double zero_tol = 1e-12;
    bool modified = false;

    // Pass 1: Scan interior solution pairs for exact c = 0 or sign changes c_i * c_{i+1} < 0
    for (size_t i = 0; i + 1 < nsolutions; i++) {
        if (is_standing_wave_solution(sols, (int)i) || is_standing_wave_solution(sols, (int)(i + 1))) {
            continue;
        }

        TWIST::Collocator col1(h5_file, br_info.group_path, (int)i);
        TWIST::Collocator col2(h5_file, br_info.group_path, (int)(i + 1));
        const double c1 = col1.waveSpeed();
        const double c2 = col2.waveSpeed();
        const double a1 = col1.getContinuationParameterValue();
        const double a2 = col2.getContinuationParameterValue();

        if (std::abs(c1) <= zero_tol) {
            tag_regular_solution_stype(sols, (int)i, TWIST::SolutionTypes::standingWave);
            modified = true;
            StandardBifurcationBracket br;
            br.index_left = (int)i;
            br.index_right = (int)i;
            br.tag_index = (int)i;
            br.param_left = a1;
            br.param_right = a1;
            br.speed_left = c1;
            br.speed_right = c1;
            br.metric_left = a1;
            br.metric_right = 0.0;
            br.type = TWIST::SolutionTypes::standingWave;
            brackets.push_back(br);
            fmt::println("[StandingWave] detected at solution {} in {} (param: {:.6e}, c: {:.3e})", i, br_info.name, a1, c1);
            continue;
        }

        if (c1 * c2 < 0.0) {
            fmt::println("[StandingWave] sign change between solutions {} and {} in {} (param: {:.6e} -> {:.6e}, c: {:.6e} -> {:.6e})", i, i + 1, br_info.name, a1, a2, c1, c2);
            TWIST::Collocator sw_sol;
            if (locate_standing_wave_from_pair(col1, col2, true, sw_sol)) {
                const double a_sw = sw_sol.getContinuationParameterValue();
                insert_solution_at_index(h5_file, br_info, (int)(i + 1), (int)nsolutions, sw_sol, TWIST::SolutionTypes::standingWave);
                modified = true;
                StandardBifurcationBracket br;
                br.index_left = (int)i;
                br.index_right = (int)(i + 2);
                br.tag_index = (int)(i + 1);
                br.param_left = a1;
                br.param_right = a2;
                br.speed_left = c1;
                br.speed_right = c2;
                br.metric_left = a_sw;
                br.metric_right = 0.0;
                br.type = TWIST::SolutionTypes::standingWave;
                brackets.push_back(br);
                fmt::println("[StandingWave] located standing wave at param = {:.6e} (inserted at index {})", a_sw, i + 1);
                nsolutions++;
                i++;
            }
            else {
                int tag_idx = (std::abs(c1) <= std::abs(c2)) ? (int)i : (int)(i + 1);
                tag_regular_solution_stype(sols, tag_idx, TWIST::SolutionTypes::standingWave);
                modified = true;
                StandardBifurcationBracket br;
                br.index_left = (int)i;
                br.index_right = (int)(i + 1);
                br.tag_index = tag_idx;
                br.param_left = a1;
                br.param_right = a2;
                br.speed_left = c1;
                br.speed_right = c2;
                br.metric_left = c1;
                br.metric_right = c2;
                br.type = TWIST::SolutionTypes::standingWave;
                brackets.push_back(br);
                fmt::println(COLOR_YELLOW "[StandingWave] warning: standing-wave solver did not converge between solutions {} and {}; tagged solution {}" COLOR_RESET, i, i + 1, tag_idx);
            }
        }
    }

    // Check final solution for exact c = 0
    if (!is_standing_wave_solution(sols, (int)(nsolutions - 1))) {
        TWIST::Collocator col_last(h5_file, br_info.group_path, (int)(nsolutions - 1));
        const double c_last = col_last.waveSpeed();
        if (std::abs(c_last) <= zero_tol) {
            const double a_last = col_last.getContinuationParameterValue();
            tag_regular_solution_stype(sols, (int)(nsolutions - 1), TWIST::SolutionTypes::standingWave);
            modified = true;
            StandardBifurcationBracket br;
            br.index_left = (int)(nsolutions - 1);
            br.index_right = (int)(nsolutions - 1);
            br.tag_index = (int)(nsolutions - 1);
            br.param_left = a_last;
            br.param_right = a_last;
            br.speed_left = c_last;
            br.speed_right = c_last;
            br.metric_left = a_last;
            br.metric_right = 0.0;
            br.type = TWIST::SolutionTypes::standingWave;
            brackets.push_back(br);
            fmt::println("[StandingWave] detected at solution {} (param: {:.6e}, c: {:.3e})", nsolutions - 1, a_last, c_last);
        }
    }

    // Pass 2: Check endpoints for branches that stopped right before c = 0 (e.g. wave-speed sign-change guard)
    const double max_extrap_steps = 2.5;
    if (nsolutions >= 2 && !is_standing_wave_solution(sols, (int)(nsolutions - 1)) && !is_standing_wave_solution(sols, (int)(nsolutions - 2))) {
        TWIST::Collocator col_prev(h5_file, br_info.group_path, (int)(nsolutions - 2));
        TWIST::Collocator col_last(h5_file, br_info.group_path, (int)(nsolutions - 1));
        const double c_prev = col_prev.waveSpeed();
        const double c_last = col_last.waveSpeed();
        if (c_prev * c_last > 0.0 && std::abs(c_last) < std::abs(c_prev)) {
            const double t_extrap = c_last / (c_prev - c_last);
            if (t_extrap > 0.0 && t_extrap <= max_extrap_steps) {
                TWIST::Collocator sw_sol;
                if (locate_standing_wave_from_pair(col_prev, col_last, false, sw_sol)) {
                    const double a_sw = sw_sol.getContinuationParameterValue();
                    insert_solution_at_index(h5_file, br_info, (int)nsolutions, (int)nsolutions, sw_sol, TWIST::SolutionTypes::standingWave);
                    modified = true;
                    StandardBifurcationBracket br;
                    br.index_left = (int)(nsolutions - 1);
                    br.index_right = (int)nsolutions;
                    br.tag_index = (int)nsolutions;
                    br.param_left = col_last.getContinuationParameterValue();
                    br.param_right = a_sw;
                    br.speed_left = c_last;
                    br.speed_right = 0.0;
                    br.metric_left = a_sw;
                    br.metric_right = 0.0;
                    br.type = TWIST::SolutionTypes::standingWave;
                    brackets.push_back(br);
                    fmt::println("[StandingWave] located standing wave past end of branch at param = {:.6e} (appended at index {})", a_sw, nsolutions);
                    nsolutions++;
                }
            }
        }
    }

    if (nsolutions >= 2 && !is_standing_wave_solution(sols, 0) && !is_standing_wave_solution(sols, 1)) {
        TWIST::Collocator col0(h5_file, br_info.group_path, 0);
        TWIST::Collocator col1(h5_file, br_info.group_path, 1);
        const double c0 = col0.waveSpeed();
        const double c1 = col1.waveSpeed();
        if (c0 * c1 > 0.0 && std::abs(c0) < std::abs(c1)) {
            const double t_extrap = c0 / (c1 - c0);
            if (t_extrap > 0.0 && t_extrap <= max_extrap_steps) {
                TWIST::Collocator sw_sol;
                if (locate_standing_wave_from_pair(col1, col0, false, sw_sol)) {
                    const double a_sw = sw_sol.getContinuationParameterValue();
                    insert_solution_at_index(h5_file, br_info, 0, (int)nsolutions, sw_sol, TWIST::SolutionTypes::standingWave);
                    modified = true;
                    StandardBifurcationBracket br;
                    br.index_left = 0;
                    br.index_right = 1;
                    br.tag_index = 0;
                    br.param_left = a_sw;
                    br.param_right = col0.getContinuationParameterValue();
                    br.speed_left = 0.0;
                    br.speed_right = c0;
                    br.metric_left = a_sw;
                    br.metric_right = 0.0;
                    br.type = TWIST::SolutionTypes::standingWave;
                    brackets.push_back(br);
                    fmt::println("[StandingWave] located standing wave before start of branch at param = {:.6e} (inserted at index 0)", a_sw);
                    nsolutions++;
                }
            }
        }
    }

    if (modified) {
        sync_v2_branch_summary(h5_file, br_info);
    }
    fmt::println("Located {} standing wave(s) in '{}'", brackets.size(), format_branch_target_label(file, branch_group_path));
    return brackets;
}

namespace
{
    H5::Group open_hopf_target_solutions_group(H5::H5File &file, const std::string &branch_group_path, TWIST::BranchInfo &br_out)
    {
        br_out = resolve_postprocess_branch(file, branch_group_path);
        return TWIST::open_solutions_group(file, br_out);
    }

    std::string format_target_label(const std::string &file, const std::string &branch_group_path)
    {
        return branch_group_path.empty() ? file : fmt::format("{}:/{}", file, branch_group_path);
    }

    bool prepare_floquet_targets(const std::vector<std::pair<std::string, std::string>> &targets, std::vector<bool> &compute_target, const TWIST::ExistingDataPolicy policy)
    {
        compute_target.assign(targets.size(), true);
        for (size_t i = 0; i < targets.size(); i++) {
            const auto &[file_path, branch_path] = targets[i];
            H5::H5File file(file_path, H5F_ACC_RDWR);
            TWIST::BranchInfo br;
            H5::Group sols = open_hopf_target_solutions_group(file, branch_path, br);
            if (!sols.nameExists("0") || !sols.openGroup("0").nameExists("floquet")) {
                continue;
            }
            const std::string label = format_target_label(file_path, branch_path);
            if (policy == TWIST::ExistingDataPolicy::skip_existing) {
                fmt::println("Skipping '{}' (Floquet spectra already computed)", label);
                compute_target[i] = false;
                continue;
            }
            if (policy == TWIST::ExistingDataPolicy::prompt) {
                fmt::println("The Floquet spectra have already been computed for '{}'", label);
                fflush(stdin);
                fmt::print("Recompute Floquet spectra? [y/n] ");
                fflush(stdout);
                char answer = 'n';
                if (scanf(" %c", &answer) != 1) {
                    fmt::println("invalid input...");
                    return false;
                }
                if (answer != 'y' && answer != 'Y') {
                    compute_target[i] = false;
                    continue;
                }
            }
            const int nsol = (int)br.nsolutions;
            for (int j = 0; j < nsol; j++) {
                const std::string path = fmt::format("{}/floquet", j);
                if (sols.nameExists(path)) {
                    sols.unlink(path);
                }
            }
        }
        return true;
    }

    void serialize_floquet_spectrum(H5::Group &sols, int solution_index, const TWIST::Modulating::FloquetSpectrum &spec)
    {
        H5::Group sol_group = sols.openGroup(fmt::format("{}", solution_index));
        H5::Group fl_group = sol_group.createGroup("floquet");
        serialize<double, 1>(fl_group, "mu_real", spec.mu_real.data(), { spec.mu_real.size() });
        serialize<double, 1>(fl_group, "mu_imag", spec.mu_imag.data(), { spec.mu_imag.size() });
        serialize<int>(fl_group, "n_unstable", spec.n_unstable);
        serialize<double>(fl_group, "trivial_err", spec.trivial_err);
        serialize<int, 1>(fl_group, "trivial_idx", spec.trivial_idx, { (hsize_t)2 });
        write_attr<int>(fl_group, "n_unstable", spec.n_unstable);
        write_attr<double>(fl_group, "trivial_err", spec.trivial_err);
    }

    void evaluate_floquet_targets(const std::vector<std::pair<std::string, std::string>> &targets, bool distributed, const TWIST::ExistingDataPolicy policy)
    {
        using namespace indicators;
        ProgressBar pbar1{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ distributed ? "[postprocessing]    " : "[floquet] " }, option::ShowPercentage(true), option::ShowElapsedTime(true) };
        ProgressBar pbar2{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
        MultiProgress<ProgressBar, 2> pbars(pbar1, pbar2);

        std::optional<OpenBLASThreadContext> openblas_ctx;
        if (distributed) {
            openblas_ctx.emplace(1);
            omp_set_max_active_levels(1);
        }

        std::vector<bool> compute_target;
        if (!prepare_floquet_targets(targets, compute_target, policy)) {
            return;
        }

        pbar1.set_option(option::MaxProgress{ targets.size() });
        if (distributed) {
            pbar2.set_option(option::PrefixText{ "[computing floquet] " });
        }
        for (size_t i = 0; i < targets.size(); i++) {
            const auto &[file_path, branch_path] = targets[i];
            const std::string label = format_target_label(file_path, branch_path);
            pbar1.set_option(option::PostfixText{ fmt::format(" '{}'", label) });
            if (!compute_target[i]) {
                pbars.set_progress<0lu>(i + 1);
                continue;
            }

            H5::H5File file(file_path, H5F_ACC_RDWR);
            TWIST::BranchInfo br;
            H5::Group sols = open_hopf_target_solutions_group(file, branch_path, br);
            const int nsol = (int)br.nsolutions;
            pbar2.set_option(option::MaxProgress{ (size_t)std::max(1, nsol) });

            if (!distributed) {
                for (int j = 0; j < nsol; j++) {
                    pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", j, nsol) });

                    TWIST::Modulating::HopfBranchSolver solver;
                    solver.loadFromH5(file, br.group_path, j);
                    TWIST::Modulating::FloquetSpectrum spec = solver.computeFloquet(12, 24, 1e-10, false);

                    serialize_floquet_spectrum(sols, j, spec);
                    pbars.set_progress<1lu>((size_t)j + 1);
                }
            }
            else if (nsol > 0) {
                int count = 0;
                const int ndigits = std::max(1, (int)std::ceil(std::log10(std::max(2, nsol))));
                pbars.set_progress<1lu>((size_t)0);
                int j = 0;

#pragma omp parallel for private(j) schedule(dynamic, 1)
                for (j = 0; j < nsol; j++) {
                    std::optional<TWIST::Modulating::HopfBranchSolver> solver;

#pragma omp critical
                    {
                        solver.emplace();
                        solver->loadFromH5(file, br.group_path, j);
                    }

                    TWIST::Modulating::FloquetSpectrum spec = solver->computeFloquet(12, 24, 1e-10, false);

#pragma omp critical
                    {
                        serialize_floquet_spectrum(sols, j, spec);
                        solver.reset();

                        count += 1;
                        pbar2.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsol, ndigits) });
                        pbars.set_progress<1lu>((size_t)count);
                    }
                }
            }
            sync_v2_branch_summary(file, br);
            pbars.set_progress<0lu>(i + 1);
        }
        puts("");
    }

    std::vector<std::pair<std::string, std::string>> files_to_floquet_targets(const std::vector<std::string> &files)
    {
        std::vector<std::pair<std::string, std::string>> targets;
        for (const auto &file : files) {
            H5::H5File f(file, H5F_ACC_RDONLY);
            for (const auto &br : TWIST::list_branches(f)) {
                if (br.type == TWIST::BranchType::modulating) {
                    targets.emplace_back(file, br.group_path);
                }
            }
        }
        return targets;
    }
} // namespace

void evaluate_floquet_for_each_solution_inplace(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::ExistingDataPolicy policy)
{
    evaluate_floquet_targets(targets, false, policy);
}

void evaluate_floquet_for_each_solution_inplace(const std::vector<std::string> &files, const TWIST::ExistingDataPolicy policy)
{
    evaluate_floquet_targets(files_to_floquet_targets(files), false, policy);
}

void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::pair<std::string, std::string>> &targets, const TWIST::ExistingDataPolicy policy)
{
    evaluate_floquet_targets(targets, true, policy);
}

void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::string> &files, const TWIST::ExistingDataPolicy policy)
{
    evaluate_floquet_targets(files_to_floquet_targets(files), true, policy);
}

void locate_all_floquet_bifurcations_inplace(const std::string &file, const std::string &branch_group_path)
{
    H5::H5File h5file(file, H5F_ACC_RDWR);
    TWIST::BranchInfo br;
    H5::Group sols = open_hopf_target_solutions_group(h5file, branch_group_path, br);
    const std::string label = format_target_label(file, branch_group_path);
    const int nsol = (int)br.nsolutions;
    if (!sols.nameExists("0") || !sols.openGroup("0").nameExists("floquet")) {
        fmt::println("skipping '{}' because no Floquet data was found\n"
                     "make sure to run `twist postprocess {} -f` before bifurcation detection",
        label, file);
        return;
    }

    int prev_nu = 0;
    const TWIST::SolutionTypes st0 = read_solution_stype(sols, 0);
    {
        H5::Group fg = sols.openGroup("0/floquet");
        deserialize(fg, "n_unstable", prev_nu);
    }

    int count = 0;
    bool modified = false;
    for (int k = 1; k < nsol; k++) {
        H5::Group sol_cur = sols.openGroup(fmt::format("{}", k));
        H5::Group fg_cur = sol_cur.openGroup("floquet");
        H5::Group fg_prev = sols.openGroup(fmt::format("{}/floquet", k - 1));

        int cur_nu = 0;
        deserialize(fg_cur, "n_unstable", cur_nu);

        if (k == 1 && st0 == TWIST::SolutionTypes::torusPoint) {
            prev_nu = cur_nu;
            continue;
        }

        if (cur_nu != prev_nu) {
            double *mr_cur = nullptr, *mi_cur = nullptr, *mr_prev = nullptr, *mi_prev = nullptr;
            size_t len_cur = 0, len_prev = 0;
            int triv_cur[2] = { -1, -1 }, triv_prev[2] = { -1, -1 };
            deserialize(fg_cur, "mu_real", mr_cur, len_cur);
            deserialize(fg_cur, "mu_imag", mi_cur, len_cur);
            deserialize(fg_cur, "trivial_idx", triv_cur);
            deserialize(fg_prev, "mu_real", mr_prev, len_prev);
            deserialize(fg_prev, "mu_imag", mi_prev, len_prev);
            deserialize(fg_prev, "trivial_idx", triv_prev);

            auto find_crossing_mode = [](const double *mr, const double *mi, size_t len, const int triv[2]) {
                double best_dist = 1e30;
                std::complex<double> best_mu(1.0, 0.0);
                for (size_t idx = 0; idx < len; idx++) {
                    if ((int)idx == triv[0] || (int)idx == triv[1]) {
                        continue;
                    }
                    const double mag = std::hypot(mr[idx], mi[idx]);
                    const double dist = std::abs(mag - 1.0);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_mu = std::complex<double>(mr[idx], mi[idx]);
                    }
                }
                return best_mu;
            };

            const std::complex<double> mu_c = find_crossing_mode(mr_cur, mi_cur, len_cur, triv_cur);
            const std::complex<double> mu_p = find_crossing_mode(mr_prev, mi_prev, len_prev, triv_prev);
            const std::complex<double> mu_mid = 0.5 * (mu_c + mu_p);

            TWIST::SolutionTypes btype = TWIST::SolutionTypes::foldPeriodic;
            const char *bname = "Fold (saddle-node of periodic orbits)";
            if (std::abs(cur_nu - prev_nu) >= 2 || std::abs(mu_mid.imag()) > 1e-4) {
                btype = TWIST::SolutionTypes::neimarkSacker;
                bname = "Neimark-Sacker (secondary torus)";
            }
            else if (mu_mid.real() < 0.0) {
                btype = TWIST::SolutionTypes::periodDoubling;
                bname = "Period-Doubling (flip)";
            }

            const int tag_idx = (k - 1 > 0 && std::abs(std::abs(mu_p) - 1.0) < std::abs(std::abs(mu_c) - 1.0)) ? (k - 1) : k;
            tag_regular_solution_stype(sols, tag_idx, btype);
            modified = true;

            H5::Group sol_tag = sols.openGroup(fmt::format("{}", tag_idx));
            double *p_arr = nullptr;
            deserialize(sol_tag, "p", p_arr);
            fmt::println("[Floquet] {} near solution {} (param = {:.6e}, n_unstable: {} -> {})", bname, tag_idx, p_arr[br.pmask[1]], prev_nu, cur_nu);
            free(p_arr);
            count++;

            free(mr_cur);
            free(mi_cur);
            free(mr_prev);
            free(mi_prev);
        }
        prev_nu = cur_nu;
    }
    if (modified) {
        sync_v2_branch_summary(h5file, br);
    }
    fmt::println("Detected {} secondary Floquet bifurcation(s) in '{}'", count, label);
}