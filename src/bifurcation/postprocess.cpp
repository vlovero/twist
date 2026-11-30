#include "postprocess.h"
#include "bif_points/branch_point.h"
#include "bif_points/hopf_point.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "fmt/base.h"
#include "fmt/core.h"
#include "indicators/multi_progress.hpp"
#include "indicators/progress_bar.hpp"
#include "indicators/setting.hpp"
#include "krylov/periodic_krylov_schur.h"
#include "linalg.h"
#include "modulating/hopf_branch_solver.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>

void insert_solution_at_index(H5::H5File &file, const int index, const int nsolutions, TWIST::Collocator &collocator, TWIST::SolutionTypes solution_type)
{
    /*
        1. shift everything from index:nsolusion up by one
            ^ do this in reverse order
            ^ also need to move spectra if they are present
            ^ set a flag if spectra are present so that this routine
              knows that the spectrum of the soltion needs to be computed too
        2. set file and index for collocator
        3. serialize with solution type
    */

    int i;
    bool do_spectra;
    std::vector<double> alphar, alphai, beta;
    H5::Group solution_group, spectrum_group;

    do_spectra = file.nameExists("0/spectrum");

    // shift everything from index:nsolusion up by one
    for (i = nsolutions - 1; index <= i; i--) {
        file.move(fmt::format("{}", i), fmt::format("{}", i + 1));
    }

    // set file and index for collocator
    collocator.setSerializationFileAndIndex(file, index);

    // serialize
    collocator.serialize("", "", "", "", "", solution_type);
    if (do_spectra) {
        // open groups that will be written to
        solution_group = file.openGroup(fmt::format("{}", index));
        spectrum_group = solution_group.createGroup("spectrum");

        // compute spectrum
        collocator.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, NULL);

        // serialize spectrum
        serialize<double, 1>(spectrum_group, "alphar", alphar.data(), { alphar.size() });
        serialize<double, 1>(spectrum_group, "alphai", alphai.data(), { alphai.size() });
        serialize<double, 1>(spectrum_group, "beta", beta.data(), { beta.size() });
    }
}

bool is_saddle_node_solution(H5::H5File &file, const int index)
{
    H5::Group solution_group;
    TWIST::SolutionTypes solution_type;

    solution_group = file.openGroup(fmt::format("{}", index));
    deserialize<TWIST::SolutionTypes>(solution_group, "stype", solution_type);

    return solution_type == TWIST::SolutionTypes::saddleNode;
}

bool is_branch_point_solution(H5::H5File &file, const int index)
{
    H5::Group solution_group;
    TWIST::SolutionTypes solution_type;

    solution_group = file.openGroup(fmt::format("{}", index));
    deserialize<TWIST::SolutionTypes>(solution_group, "stype", solution_type);

    return solution_type == TWIST::SolutionTypes::branchPoint;
}

bool is_period_doubling_solution(H5::H5File &file, const int index)
{
    H5::Group solution_group;
    TWIST::SolutionTypes solution_type;

    solution_group = file.openGroup(fmt::format("{}", index));
    deserialize<TWIST::SolutionTypes>(solution_group, "stype", solution_type);

    return solution_type == TWIST::SolutionTypes::periodDoubling;
}

bool is_torus_point_solution(H5::H5File &file, const int index)
{
    H5::Group solution_group;
    TWIST::SolutionTypes solution_type;

    solution_group = file.openGroup(fmt::format("{}", index));
    deserialize<TWIST::SolutionTypes>(solution_group, "stype", solution_type);

    return solution_type == TWIST::SolutionTypes::torusPoint;
}


void locate_all_branch_points(const std::string &file, TWIST::Collocator &collocator_cache)
{
    using namespace indicators;

    size_t i;
    H5::H5File h5_file(file, H5F_ACC_RDWR);
    const size_t nsolutions = get_number_of_solutions(file);
    std::string file_no_ext{ file };
    replace(file_no_ext, ".h5", "");
    std::vector<std::string_view> split_res{ split(file_no_ext, "-") };
    std::string model_name = std::string{ split(std::string{ split_res[0] }, "/").back() };
    fmt::println("name = {}", model_name);
    DEV::Matrix A;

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
            if (is_saddle_node_solution(h5_file, i) || is_saddle_node_solution(h5_file, i + 1)) {
                skip = true;
            }
            collocator1 = TWIST::Collocator(h5_file, i + 0);
            collocator2 = TWIST::Collocator(h5_file, i + 1);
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


// NEW "INPLACE" versions of functions above
void evaluate_spectrum_for_each_solution_inplace(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy)
{
    using namespace indicators;
    ProgressBar pbar1{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[postprocessing] " }, option::ShowPercentage(true), option::ShowElapsedTime(true) };
    ProgressBar pbar2{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
    MultiProgress<ProgressBar, 2> pbars(pbar1, pbar2);

    ptrdiff_t i, j, jj, nsolutions;
    H5::Group solution_group, spectrum_group;
    std::vector<double> alphar, alphai, beta;
    void *lib = nullptr;
    char answer;
    bool computing_spectra[files.size()];

    // first check for existing spectra
    for (i = 0; i < (ptrdiff_t)files.size(); i++) {
        H5::H5File file(files[i], H5F_ACC_RDWR);
        computing_spectra[i] = true;
        if (!file.nameExists("0/spectrum")) {
            continue;
        }

        fmt::println("The spectra have already been computed for the file '{}'", files[i]);
        fflush(stdin);
        fmt::print("Recompute spectra? [y/n] ");
        fflush(stdout);
        if (scanf(" %c", &answer) != 1) {
            fmt::println("invaid input...");
            return;
        }

        if ((answer != 'y') && (answer != 'Y')) {
            computing_spectra[i] = false;
            continue;
        }

        nsolutions = get_number_of_solutions(file);
        for (jj = 0; jj < nsolutions; jj++) {
            const auto dset = fmt::format("{}/spectrum", jj);
            if (file.exists(dset)) {
                file.unlink(dset);
            }
        }
    }

    for (i = 0; i < (ptrdiff_t)files.size(); i++) {
        pbar1.set_option(option::PostfixText{ fmt::format(" '{}'", files[i]) });
        if (!computing_spectra[i]) {
            continue;
        }
        H5::H5File file(files[i], H5F_ACC_RDWR);

        nsolutions = get_number_of_solutions(file);
        for (j = 0; j < nsolutions; j++) {
            pbar2.set_option(option::MaxProgress{ nsolutions });
            pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", j, nsolutions) });

            // open/create groups
            solution_group = file.openGroup(fmt::format("{}", j));
            spectrum_group = solution_group.createGroup("spectrum");

            // compute spectrum
            TWIST::Collocator collocator(file, j);
            collocator.setLibHandle(lib);
            collocator.spectrum(alphar, alphai, beta, strategy, false, NULL);

            // dump data
            serialize<double, 1>(spectrum_group, "alphar", alphar.data(), { alphar.size() });
            serialize<double, 1>(spectrum_group, "alphai", alphai.data(), { alphai.size() });
            serialize<double, 1>(spectrum_group, "beta", beta.data(), { beta.size() });

            // update progress bar
            pbars.set_progress<1lu>((size_t)j + 1);
        }
        pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", nsolutions, nsolutions) });
        pbars.set_progress<0lu>((size_t)(100 * (double)(i + 1) / files.size()));
    }
}

void evaluate_spectrum_for_each_solution_inplace_distributed(const std::vector<std::string> &files, const TWIST::SpectrumStrategy strategy)
{
    using namespace indicators;
    ProgressBar pbar1{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[postprocessing]    " }, option::ShowPercentage(true), option::ShowElapsedTime(true) };
    ProgressBar pbar2{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
    MultiProgress<ProgressBar, 2> pbars(pbar1, pbar2);

    ptrdiff_t i, j, jj, nsolutions;
    int count;
    char answer;
    bool computing_spectra[files.size()];
    // don't use multithreading inside openblas
    OpenBLASThreadContext __openblas_context(1);
    // incase openblas using openmp make sure multithreading
    // limited to this scope
    omp_set_max_active_levels(1);

    // first check for existing spectra
    for (i = 0; i < (ptrdiff_t)files.size(); i++) {
        H5::H5File file(files[i], H5F_ACC_RDWR);
        computing_spectra[i] = true;
        if (!file.nameExists("0/spectrum")) {
            continue;
        }

        fmt::println("The spectra have already been computed for the file '{}'", files[i]);
        fflush(stdin);
        fmt::print("Recompute spectra? [y/n] ");
        fflush(stdout);
        if (scanf(" %c", &answer) != 1) {
            fmt::println("invaid input...");
            return;
        }

        if ((answer != 'y') && (answer != 'Y')) {
            computing_spectra[i] = false;
            continue;
        }

        nsolutions = get_number_of_solutions(file);
        for (jj = 0; jj < nsolutions; jj++) {
            const auto dset = fmt::format("{}/spectrum", jj);
            if (file.exists(dset)) {
                file.unlink(dset);
            }
        }
    }

    pbar1.set_option(option::MaxProgress{ files.size() });
    pbar2.set_option(option::PrefixText{ fmt::format("[computing spectra] ", nsolutions, nsolutions) });
    for (i = 0; i < (ptrdiff_t)files.size(); i++) {
        pbar1.set_option(option::PostfixText{ fmt::format(" '{}'", files[i]) });
        if (!computing_spectra[i]) {
            continue;
        }
        hid_t file_id = H5Fopen(files[i].c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        if (file_id < 0) {
            continue;
        }

        {
            H5::H5File tmp(file_id);
            nsolutions = get_number_of_solutions(tmp);
        }

        count = 0;
        pbar2.set_option(option::MaxProgress{ nsolutions });
        const int ndigits = std::ceil(std::log10(nsolutions));

#pragma omp parallel for private(j) schedule(dynamic, 1)
        for (j = 0; j < nsolutions; j++) {
            std::optional<TWIST::Collocator> collocator;
            std::vector<double> alphar, alphai, beta;

#pragma omp critical
            {
                collocator.emplace(file_id, j);
            }

            // compute spectrum
            collocator->spectrum(alphar, alphai, beta, strategy, false, NULL);

#pragma omp critical
            {
                std::string sol_name = fmt::format("{}", j);
                hid_t solution_group_id = H5Gopen2(file_id, sol_name.c_str(), H5P_DEFAULT);
                hid_t spectrum_group_id = H5Gcreate2(solution_group_id, "spectrum", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

                // dump data
                {
                    H5::Group spectrum_group(spectrum_group_id);
                    serialize<double, 1>(spectrum_group, "alphar", alphar.data(), { alphar.size() });
                    serialize<double, 1>(spectrum_group, "alphai", alphai.data(), { alphai.size() });
                    serialize<double, 1>(spectrum_group, "beta", beta.data(), { beta.size() });
                }

                // close groups
                H5Gclose(spectrum_group_id);
                H5Gclose(solution_group_id);

                collocator.reset();

                // update progress bar
                count += 1;
                pbar2.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsolutions, ndigits) });
                pbars.tick<1lu>();
            }
        }

        H5Fclose(file_id);
        pbars.tick<0lu>();
    }
}


void locate_all_saddle_nodes_inplace(const std::string &file, TWIST::Collocator &)
{
    size_t i;
    bool converged;
    size_t nsolutions = get_number_of_solutions(file);
    H5::H5File h5_file(file, H5F_ACC_RDWR);
    std::string file_no_ext{ file };
    replace(file_no_ext, ".h5", "");
    std::vector<std::string_view> split_res{ split(file_no_ext, "-") };
    std::string model_name = std::string{ split(std::string{ split_res[0] }, "/").back() };
    fmt::println("name = {}", model_name);

    for (i = 0; i < nsolutions - 1; i++) {
        if (is_saddle_node_solution(h5_file, i + 0) || (is_saddle_node_solution(h5_file, i + 1))) {
            // skip already computed saddle nodes
            continue;
        }
        TWIST::Collocator collocator1(h5_file, i + 0);
        TWIST::Collocator collocator2(h5_file, i + 1);

        if (collocator1.getDirection() != collocator2.getDirection()) {
            fmt::println("Saddle node between solutions {} and {}", i, i + 1);
            // continue;
            converged = collocator1.locateSaddleNode();
            if (converged) {
                insert_solution_at_index(h5_file, i + 1, nsolutions, collocator1, TWIST::SolutionTypes::saddleNode);
                nsolutions++;
                i++;
                continue;
            }
            // first one failed -> try second
            converged = collocator2.locateSaddleNode();
            if (converged) {
                insert_solution_at_index(h5_file, i + 1, nsolutions, collocator2, TWIST::SolutionTypes::saddleNode);
                nsolutions++;
                i++;
                continue;
            }
        }
    }
}

bool is_between(double x, double a, double b)
{
    if (b < a) {
        std::swap(a, b);
    }
    // fmt::println("checking if {} is between ({}, {})", x, a, b);
    return (a <= x) && (x <= b);
}


void locate_all_hopf_points_inplace_new(const std::string &file)
{
    size_t nsolutions, i, j, N;
    bool converged;
    int npairs1, npairs2, nunstable1, nunstable2, count;
    double parmin, parmax, tmp1, tmp2;
    double *alphar = nullptr, *alphai = nullptr, *beta = nullptr;
    std::vector<std::tuple<size_t, double, std::vector<std::complex<double>>, TWIST::Collocator>> all_computed;
    std::vector<std::complex<double>> unstable1, unstable2;

    // the min and max nodes won't be used in the solver so set them to whatever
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

    // for now read only until I implement insert function
    H5::H5File solution_data(file, H5F_ACC_RDWR);
    nsolutions = get_number_of_solutions(solution_data);

    if (!solution_data.nameExists("0/spectrum")) {
        fmt::println("skipping file '{0}' because no spectrum data was found\n"
                     "make sure to run `twist postprocess {0} -s` before (or with) bifurcation detection",
        file);
        return;
    }

    for (i = 1; i < nsolutions; i++) {
        if (is_torus_point_solution(solution_data, i) || is_torus_point_solution(solution_data, i - 1)) {
            continue;
        }
        H5::Group group1 = solution_data.openGroup(fmt::format("{}/spectrum", i - 0));
        H5::Group group2 = solution_data.openGroup(fmt::format("{}/spectrum", i - 1));

        deserialize(group1, "alphar", alphar, N);
        deserialize(group1, "alphai", alphai, N);
        deserialize(group1, "beta", beta, N);
        Hopf::get_unstable_pairs(unstable1, alphar, alphai, beta, N);
        npairs1 = Hopf::count_complex_pairs(alphar, alphai, beta, N);
        nunstable1 = Hopf::count_unstable(alphar, alphai, beta, N);

        deserialize(group2, "alphar", alphar, N);
        deserialize(group2, "alphai", alphai, N);
        deserialize(group2, "beta", beta, N);
        Hopf::get_unstable_pairs(unstable2, alphar, alphai, beta, N);
        npairs2 = Hopf::count_complex_pairs(alphar, alphai, beta, N);
        nunstable2 = Hopf::count_unstable(alphar, alphai, beta, N);

        bool cond1 = npairs1 != npairs2;
        bool cond2 = nunstable1 != nunstable2;
        bool cond3 = (nunstable1 & 1) == (nunstable2 & 1);
        bool hopf_occurred = cond1 && cond2 && cond3;

        if (hopf_occurred) {
            assert((unstable1.size() & 1) == 0);
            assert((unstable2.size() & 1) == 0);

            fmt::println("Hopf bifurcation detected bettween solutions {} and {}", i - 1, i);
            fmt::println("went from {} to {} pairs", npairs2, npairs1);
            TWIST::Collocator collocator1(solution_data, i - 0);
            TWIST::Collocator collocator2(solution_data, i - 1);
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
                    TWIST::Collocator collocator(solution_data, i);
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
                    TWIST::Collocator collocator(solution_data, i - 1);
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

            // don't insert yet, sort based on parameter value, reverse if needed, then insert
            std::sort(all_computed.begin(), all_computed.end(), [](const auto &a, const auto &b) { return std::get<3>(a).getContinuationParameterValue() < std::get<3>(b).getContinuationParameterValue(); });
            tmp1 = collocator1.getContinuationParameterValue();
            tmp2 = collocator2.getContinuationParameterValue();
            if (tmp2 > tmp1) {
                std::reverse(all_computed.begin(), all_computed.end());
            }
            for (auto &[_1, omega_val, psi_vec, collocator] : all_computed) {
                insert_solution_at_index(solution_data, i, nsolutions, collocator, TWIST::SolutionTypes::torusPoint);
                H5::Group sol_group = solution_data.openGroup(fmt::format("{}", i));
                H5::Group hopf_group = sol_group.createGroup("hopf_info");
                std::vector<double> psi_real(psi_vec.size()), psi_imag(psi_vec.size());
                for (size_t q = 0; q < psi_vec.size(); q++) {
                    psi_real[q] = psi_vec[q].real();
                    psi_imag[q] = psi_vec[q].imag();
                }
                serialize<double>(hopf_group, "omega", omega_val);
                serialize<double, 1>(hopf_group, "psi_real", psi_real.data(), { psi_real.size() });
                serialize<double, 1>(hopf_group, "psi_imag", psi_imag.data(), { psi_imag.size() });
                nsolutions++;
                i++;
            }
            all_computed.clear();
            if (count < std::abs(npairs1 - npairs2)) {
                fmt::print(COLOR_YELLOW "[Warning]: Only {} of the {} bifurcation points were able to be found. " COLOR_RESET, count, std::abs(npairs1 - npairs2));
                fmt::print(COLOR_YELLOW "This is likely due to discretization errors between the two successive meshes. " COLOR_RESET);
                fmt::println(COLOR_YELLOW "A likely fix would be to use a smaller step size in this region during continuation. " COLOR_RESET);
            }
        }
    }

    fmt::println("found {} crossings", all_computed.size());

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


namespace
{
    struct SpatialFloquetPDWorkspace
    {
        DEV::Matrix mat;
        DEV::BoundaryConditions bc;
        double *M_buf = nullptr;
        double *Z_buf = nullptr;
        double *AR_buf = nullptr;
        double *wr = nullptr;
        double *wi = nullptr;
        double *schur_work = nullptr;
        double *log_mag = nullptr;
        double **M_ptrs = nullptr;
        double **Z_ptrs = nullptr;
        int *ipiv = nullptr;
        int *sgn = nullptr;
        int *is_real = nullptr;
        size_t cap_n = 0;
        size_t cap_m = 0;

        SpatialFloquetPDWorkspace() = default;
        SpatialFloquetPDWorkspace(const SpatialFloquetPDWorkspace &) = delete;
        SpatialFloquetPDWorkspace &operator=(const SpatialFloquetPDWorkspace &) = delete;

        ~SpatialFloquetPDWorkspace()
        {
            free(M_buf);
            free(Z_buf);
            free(AR_buf);
            free(wr);
            free(wi);
            free(schur_work);
            free(log_mag);
            free(M_ptrs);
            free(Z_ptrs);
            free(ipiv);
            free(sgn);
            free(is_real);
        }

        void reserve(size_t n, size_t m)
        {
            if (n <= cap_n && m <= cap_m) {
                return;
            }
            const size_t new_n = std::max(n, cap_n);
            const size_t new_m = std::max(m, cap_m);
            const size_t nm2 = new_n * new_m * new_m;
            const size_t sw_len = 4 * new_n * new_m * new_m + 32 * new_m + 64;

            M_buf = (double *)realloc(M_buf, nm2 * sizeof(double));
            Z_buf = (double *)realloc(Z_buf, nm2 * sizeof(double));
            AR_buf = (double *)realloc(AR_buf, new_m * new_m * sizeof(double));
            wr = (double *)realloc(wr, new_m * sizeof(double));
            wi = (double *)realloc(wi, new_m * sizeof(double));
            schur_work = (double *)realloc(schur_work, sw_len * sizeof(double));
            log_mag = (double *)realloc(log_mag, new_m * sizeof(double));
            M_ptrs = (double **)realloc(M_ptrs, new_n * sizeof(double *));
            Z_ptrs = (double **)realloc(Z_ptrs, new_n * sizeof(double *));
            ipiv = (int *)realloc(ipiv, new_m * sizeof(int));
            sgn = (int *)realloc(sgn, new_m * sizeof(int));
            is_real = (int *)realloc(is_real, new_m * sizeof(int));

            cap_n = new_n;
            cap_m = new_m;
        }
    };

    SpatialFloquetPDInfo evaluate_spatial_floquet_pd_impl(TWIST::Collocator &col, SpatialFloquetPDWorkspace &ws)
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

        ws.reserve(n, m);
        ws.bc.makePeriodic((ptrdiff_t)m, 0);
        ws.mat.update(col.fjac(), col.pjac(), (ptrdiff_t)nnodes, (ptrdiff_t)m, (ptrdiff_t)s, 0, col.unscaledSpatialPeriod(), col.h(), col.y(), col.p(), (int *)col.pmask(), nullptr, &ws.bc);

        const int nt_fac = choose_omp_threads<double>((ptrdiff_t)n, 7.7 * (double)m * (double)m * (double)m, 8.0e5);
#pragma omp parallel for if (nt_fac > 1) num_threads(nt_fac)
        for (ptrdiff_t k = 0; k < (ptrdiff_t)n; k++) {
            ws.mat.m_partitions[k].condense();
        }

        const size_t mm = m * m;
        for (size_t k = 0; k < n; k++) {
            ws.M_ptrs[k] = &ws.M_buf[k * mm];
            ws.Z_ptrs[k] = &ws.Z_buf[k * mm];

            const auto &part = ws.mat.m_partitions[k];
            const ptrdiff_t ldA = part.ldA();
            const double *AL = part.ALs();
            const double *AR = part.ARs();
            double *Mk = ws.M_ptrs[k];

            for (size_t col_i = 0; col_i < m; col_i++) {
                for (size_t row_i = 0; row_i < m; row_i++) {
                    ws.AR_buf[col_i * m + row_i] = AR[col_i * (size_t)ldA + row_i];
                    Mk[col_i * m + row_i] = -AL[col_i * (size_t)ldA + row_i];
                }
            }

            int lapack_info = 0;
            ::dgetrf((int)m, (int)m, ws.AR_buf, (int)m, ws.ipiv, &lapack_info);
            if (lapack_info != 0) {
                return info_out;
            }
            ::dgetrs("N", (int)m, (int)m, ws.AR_buf, (int)m, ws.ipiv, Mk, (int)m, &lapack_info);
            if (lapack_info != 0) {
                return info_out;
            }
        }

        Krylov::periodic_real_schur(n, m, ws.M_ptrs, ws.Z_ptrs, ws.wr, ws.wi, ws.schur_work);

        // Extract overflow-safe (is_real, sign, log|mu|) directly from periodic Schur blocks
        size_t j = 0;
        const double *H_last = ws.M_ptrs[n - 1];
        while (j < m) {
            if (j + 1 < m && std::abs(H_last[j * m + (j + 1)]) > 0.0) {
                double P[4] = { 1.0, 0.0, 0.0, 1.0 }; // col-major 2x2
                double scale_log = 0.0;
                bool zero_block = false;
                for (size_t k = 0; k < n; k++) {
                    const double *Hk = ws.M_ptrs[k];
                    const double h00 = Hk[j * m + j];
                    const double h10 = Hk[j * m + (j + 1)];
                    const double h01 = Hk[(j + 1) * m + j];
                    const double h11 = Hk[(j + 1) * m + (j + 1)];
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
                    ws.is_real[j] = 1;
                    ws.sgn[j] = 0;
                    ws.log_mag[j] = -std::numeric_limits<double>::infinity();
                    ws.is_real[j + 1] = 1;
                    ws.sgn[j + 1] = 0;
                    ws.log_mag[j + 1] = -std::numeric_limits<double>::infinity();
                }
                else {
                    const double tr = 0.5 * (P[0] + P[3]);
                    const double disc = (P[0] - tr) * (P[0] - tr) + P[1] * P[2];
                    if (disc < 0.0) {
                        const double mag_scaled = std::hypot(tr, std::sqrt(-disc));
                        const double lm = (mag_scaled > 0.0) ? (scale_log + std::log(mag_scaled)) : -std::numeric_limits<double>::infinity();
                        ws.is_real[j] = 0;
                        ws.sgn[j] = 0;
                        ws.log_mag[j] = lm;
                        ws.is_real[j + 1] = 0;
                        ws.sgn[j + 1] = 0;
                        ws.log_mag[j + 1] = lm;
                    }
                    else {
                        const double sq = std::sqrt(disc);
                        const double ev[2] = { tr + sq, tr - sq };
                        for (int q = 0; q < 2; q++) {
                            ws.is_real[j + (size_t)q] = 1;
                            if (ev[q] == 0.0) {
                                ws.sgn[j + (size_t)q] = 0;
                                ws.log_mag[j + (size_t)q] = -std::numeric_limits<double>::infinity();
                            }
                            else {
                                ws.sgn[j + (size_t)q] = (ev[q] > 0.0) ? 1 : -1;
                                ws.log_mag[j + (size_t)q] = scale_log + std::log(std::abs(ev[q]));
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
                    const double d = ws.M_ptrs[k][j * m + j];
                    if (d == 0.0 || !std::isfinite(d)) {
                        is_zero = true;
                        break;
                    }
                    if (d < 0.0) {
                        s_prod = -s_prod;
                    }
                    l_sum += std::log(std::abs(d));
                }
                ws.is_real[j] = 1;
                ws.sgn[j] = is_zero ? 0 : s_prod;
                ws.log_mag[j] = is_zero ? -std::numeric_limits<double>::infinity() : l_sum;
                j += 1;
            }
        }

        // Identify the single trivial multiplier closest to +1 (log|mu| = 0, sgn = +1)
        size_t triv_idx = 0;
        double min_triv_err = std::numeric_limits<double>::infinity();
        for (size_t q = 0; q < m; q++) {
            if (ws.is_real[q] && ws.sgn[q] > 0) {
                const double err = std::abs(ws.log_mag[q]);
                if (err < min_triv_err) {
                    min_triv_err = err;
                    triv_idx = q;
                }
            }
        }
        if (!std::isfinite(min_triv_err)) {
            for (size_t q = 0; q < m; q++) {
                double err = std::numeric_limits<double>::infinity();
                if (ws.is_real[q]) {
                    const double mu_q = (ws.sgn[q] == 0) ? 0.0 : (double)ws.sgn[q] * std::exp(std::clamp(ws.log_mag[q], -700.0, 700.0));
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
        for (size_t q = 0; q < m; q++) {
            if (q == triv_idx) {
                continue;
            }
            if (ws.is_real[q] && ws.sgn[q] < 0) {
                if (ws.log_mag[q] > 0.0) {
                    n_neg_unstable++;
                }
                const double dist = std::abs(ws.log_mag[q]);
                if (dist < best_neg_dist) {
                    best_neg_dist = dist;
                    best_neg_log_mag = ws.log_mag[q];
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

    // Continuous mesh & vector helpers for Branch Point detection
    struct BPDetectionWorkspace
    {
        double *t_prev = nullptr;
        double *h_prev = nullptr;
        double *tan_prev = nullptr;
        double *yp_prev = nullptr;
        double *v_curr = nullptr;
        double *e_last = nullptr;
        double *t_raw = nullptr;
        double *tan_interp = nullptr;
        double *yp_interp = nullptr;
        size_t cap_spatial = 0;
        size_t cap_nodes = 0;

        BPDetectionWorkspace() = default;
        BPDetectionWorkspace(const BPDetectionWorkspace &) = delete;
        BPDetectionWorkspace &operator=(const BPDetectionWorkspace &) = delete;

        ~BPDetectionWorkspace()
        {
            free(t_prev);
            free(h_prev);
            free(tan_prev);
            free(yp_prev);
            free(v_curr);
            free(e_last);
            free(t_raw);
            free(tan_interp);
            free(yp_interp);
        }

        void reserveNodes(size_t nnodes)
        {
            if (nnodes <= cap_nodes) {
                return;
            }
            const size_t new_nodes = std::max(nnodes, cap_nodes);
            t_prev = (double *)realloc(t_prev, new_nodes * sizeof(double));
            h_prev = (double *)realloc(h_prev, (new_nodes > 1 ? new_nodes - 1 : 1) * sizeof(double));
            cap_nodes = new_nodes;
        }

        void reserveSpatial(size_t n_total)
        {
            if (n_total <= cap_spatial) {
                return;
            }
            const size_t new_n = std::max(n_total, cap_spatial);
            tan_prev = (double *)realloc(tan_prev, (new_n + 2) * sizeof(double));
            yp_prev = (double *)realloc(yp_prev, new_n * sizeof(double));
            v_curr = (double *)realloc(v_curr, (new_n + 2) * sizeof(double));
            e_last = (double *)realloc(e_last, (new_n + 2) * sizeof(double));
            t_raw = (double *)realloc(t_raw, (new_n + 2) * sizeof(double));
            tan_interp = (double *)realloc(tan_interp, (new_n + 2) * sizeof(double));
            yp_interp = (double *)realloc(yp_interp, new_n * sizeof(double));
            cap_spatial = new_n;
        }
    };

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

    void tag_regular_solution_stype(H5::H5File &h5_file, int tag_idx, TWIST::SolutionTypes new_type)
    {
        H5::Group sol_tag = h5_file.openGroup(fmt::format("{}", tag_idx));
        uint64_t existing_st = 0;
        deserialize(sol_tag, "stype", existing_st);
        if (existing_st == TWIST::SolutionTypes::regular) {
            H5::DataSet dset = sol_tag.openDataSet("stype");
            uint64_t val = (uint64_t)new_type;
            dset.write(&val, H5::PredType::NATIVE_UINT64);
        }
    }
} // namespace

SpatialFloquetPDInfo evaluate_spatial_floquet_pd(TWIST::Collocator &col)
{
    SpatialFloquetPDWorkspace ws;
    return evaluate_spatial_floquet_pd_impl(col, ws);
}

std::vector<StandardBifurcationBracket> detect_all_branch_points_inplace(const std::string &file, bool tag_stype)
{
    std::vector<StandardBifurcationBracket> brackets;
    H5::H5File h5_file(file, tag_stype ? H5F_ACC_RDWR : H5F_ACC_RDONLY);
    const size_t nsolutions = (size_t)get_number_of_solutions(h5_file);
    if (nsolutions < 2) {
        return brackets;
    }

    BPDetectionWorkspace ws;
    size_t nnodes_prev = 0, s_prev = 0, m_prev = 0;
    int sigma_prev = 0;
    double param_prev = 0.0, speed_prev = 0.0;
    bool have_prev = false;

    for (size_t k = 0; k < nsolutions; k++) {
        TWIST::Collocator col(h5_file, (int)k);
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
            interp_colloc_vector(ws.t_prev, ws.h_prev, nnodes_prev, s_prev, m_prev, ws.yp_prev, col.t(), col.h(), nnodes, col.colC(), ws.yp_interp);
            const double d_phi = spatial_l2_dot(nnodes, s, m, col.h(), col.colB(), ws.yp_interp, col.yp());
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
                ws.v_curr[q] = ns[q] * inv;
            }
        }
        else {
            interp_colloc_vector(ws.t_prev, ws.h_prev, nnodes_prev, s_prev, m_prev, ws.tan_prev, col.t(), col.h(), nnodes, col.colC(), ws.v_curr);
            ws.v_curr[n_spatial] = ws.tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev)];
            ws.v_curr[n_spatial + 1] = ws.tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev) + 1];
            double nrm2 = 0.0;
            for (size_t q = 0; q < N2; q++) {
                nrm2 += ws.v_curr[q] * ws.v_curr[q];
            }
            const double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
            for (size_t q = 0; q < N2; q++) {
                ws.v_curr[q] *= inv;
            }
        }

        memset(ws.e_last, 0, (N2 - 1) * sizeof(double));
        ws.e_last[N2 - 1] = 1.0;

        double Mx = 0.0;
        bool solve_ok = false;
        try {
            sparse::RealCSCMatrix J = col.getContinuationJacobian(ws.v_curr);
            auto det_res = J.det();
            Mx = det_res.first;
            if (std::isfinite(Mx) && Mx != 0.0) {
                J.solve(ws.e_last, ws.t_raw);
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
                    ws.v_curr[q] = ns[q] * inv;
                }
                try {
                    sparse::RealCSCMatrix J = col.getContinuationJacobian(ws.v_curr);
                    auto det_res = J.det();
                    Mx = det_res.first;
                    if (std::isfinite(Mx) && Mx != 0.0) {
                        J.solve(ws.e_last, ws.t_raw);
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

        const double t_norm = std::sqrt(std::max(1e-300, cont_dot(nnodes, s, m, col.h(), col.colB(), ws.t_raw, ws.t_raw)));
        const double inv_tn = 1.0 / t_norm;
        for (size_t q = 0; q < N2; q++) {
            ws.t_raw[q] *= inv_tn;
        }

        int flip_t = 1;
        if (have_prev) {
            interp_colloc_vector(ws.t_prev, ws.h_prev, nnodes_prev, s_prev, m_prev, ws.tan_prev, col.t(), col.h(), nnodes, col.colC(), ws.tan_interp);
            ws.tan_interp[n_spatial] = ws.tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev)];
            ws.tan_interp[n_spatial + 1] = ws.tan_prev[(((nnodes_prev - 1) * (s_prev + 1) + 1) * m_prev) + 1];
            const double d_t = cont_dot(nnodes, s, m, col.h(), col.colB(), ws.tan_interp, ws.t_raw);
            if (d_t < 0.0) {
                flip_t = -1;
            }
        }

        const int mesh_sign = (((n * s * m) & 1) != 0) ? -1 : 1;
        const int det_sign = (Mx > 0.0) ? 1 : -1;
        const int sigma_curr = mesh_sign * flip_t * flip_phi * det_sign;

        if (have_prev && sigma_curr != sigma_prev) {
            const bool already_marked = is_branch_point_solution(h5_file, (int)(k - 1)) || is_branch_point_solution(h5_file, (int)k);
            int tag_idx = (int)k;
            if ((k - 1) > 0) {
                H5::Group gp = h5_file.openGroup(fmt::format("{}", k - 1));
                uint64_t st_p = 0;
                deserialize(gp, "stype", st_p);
                H5::Group gc = h5_file.openGroup(fmt::format("{}", k));
                uint64_t st_c = 0;
                deserialize(gc, "stype", st_c);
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
                fmt::println("[BranchPoint] detected between solutions {} and {} (param: {:.6e} -> {:.6e}, c: {:.6f} -> {:.6f})", k - 1, k, param_prev, param_curr, speed_prev, speed_curr);
                if (tag_stype) {
                    tag_regular_solution_stype(h5_file, tag_idx, TWIST::SolutionTypes::branchPoint);
                }
            }
        }

        // Store continuously-oriented tangent & phase derivative for step k + 1
        memcpy(ws.t_prev, col.t(), nnodes * sizeof(double));
        memcpy(ws.h_prev, col.h(), n * sizeof(double));
        for (size_t q = 0; q < N2; q++) {
            ws.tan_prev[q] = (double)flip_t * ws.t_raw[q];
        }
        const double *yp_curr = col.yp();
        for (size_t q = 0; q < n_spatial; q++) {
            ws.yp_prev[q] = (double)flip_phi * yp_curr[q];
        }
        nnodes_prev = nnodes;
        s_prev = s;
        m_prev = m;
        sigma_prev = sigma_curr;
        param_prev = param_curr;
        speed_prev = speed_curr;
        have_prev = true;
    }

    fmt::println("Detected {} branch point(s) in '{}'", brackets.size(), file);
    return brackets;
}

std::vector<StandardBifurcationBracket> detect_all_period_doubling_inplace(const std::string &file, bool tag_stype)
{
    std::vector<StandardBifurcationBracket> brackets;
    H5::H5File h5_file(file, tag_stype ? H5F_ACC_RDWR : H5F_ACC_RDONLY);
    const size_t nsolutions = (size_t)get_number_of_solutions(h5_file);
    if (nsolutions < 2) {
        return brackets;
    }

    SpatialFloquetPDWorkspace ws;
    SpatialFloquetPDInfo prev_info;
    double param_prev = 0.0, speed_prev = 0.0;
    bool have_prev = false;

    for (size_t k = 0; k < nsolutions; k++) {
        TWIST::Collocator col(h5_file, (int)k);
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
            const bool already_marked = is_period_doubling_solution(h5_file, (int)(k - 1)) || is_period_doubling_solution(h5_file, (int)k);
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
                fmt::println("[PeriodDoubling] detected between solutions {} and {} (param: {:.6e} -> {:.6e}, c: {:.6f} -> {:.6f}, mu: {:.6e} -> {:.6e}, #mu<-1: {} -> {})", k - 1, k, param_prev, param_curr, speed_prev, speed_curr, prev_info.closest_neg_mu, cur_info.closest_neg_mu, prev_info.n_neg_real_unstable, cur_info.n_neg_real_unstable);
                if (tag_stype) {
                    tag_regular_solution_stype(h5_file, tag_idx, TWIST::SolutionTypes::periodDoubling);
                }
            }
        }

        prev_info = cur_info;
        param_prev = param_curr;
        speed_prev = speed_curr;
        have_prev = true;
    }

    fmt::println("Detected {} period-doubling bifurcation(s) in '{}'", brackets.size(), file);
    return brackets;
}

void locate_all_branch_points_inplace_new(const std::string &file)
{
    detect_all_branch_points_inplace(file, true);
}

namespace
{
    H5::Group open_hopf_target_group(H5::H5File &file, const std::string &branch_group_path)
    {
        if (branch_group_path.empty()) {
            return file.openGroup("/");
        }
        return file.openGroup(branch_group_path);
    }

    std::string format_target_label(const std::string &file, const std::string &branch_group_path)
    {
        return branch_group_path.empty() ? file : fmt::format("{}:/{}", file, branch_group_path);
    }

    bool prepare_floquet_targets(const std::vector<std::pair<std::string, std::string>> &targets, std::vector<bool> &compute_target)
    {
        compute_target.assign(targets.size(), true);
        for (size_t i = 0; i < targets.size(); i++) {
            const auto &[file_path, branch_path] = targets[i];
            H5::H5File file(file_path, H5F_ACC_RDWR);
            H5::Group root = open_hopf_target_group(file, branch_path);
            if (!root.nameExists("0/floquet")) {
                continue;
            }
            fmt::println("The Floquet spectra have already been computed for '{}'", format_target_label(file_path, branch_path));
            fflush(stdin);
            fmt::print("Recompute Floquet spectra? [y/n] ");
            fflush(stdout);
            char answer = 'n';
            if (scanf(" %c", &answer) != 1) {
                return false;
            }
            if (answer != 'y' && answer != 'Y') {
                compute_target[i] = false;
                continue;
            }
            const int nsol = get_number_of_solutions(root);
            for (int j = 0; j < nsol; j++) {
                const std::string path = fmt::format("{}/floquet", j);
                if (root.nameExists(path)) {
                    root.unlink(path);
                }
            }
        }
        return true;
    }

    void serialize_floquet_spectrum(H5::Group &root, int solution_index, const TWIST::FloquetSpectrum &spec)
    {
        H5::Group sol_group = root.openGroup(fmt::format("{}", solution_index));
        H5::Group fl_group = sol_group.createGroup("floquet");
        serialize<double, 1>(fl_group, "mu_real", spec.mu_real.data(), { spec.mu_real.size() });
        serialize<double, 1>(fl_group, "mu_imag", spec.mu_imag.data(), { spec.mu_imag.size() });
        serialize<int>(fl_group, "n_unstable", spec.n_unstable);
        serialize<double>(fl_group, "trivial_err", spec.trivial_err);
        serialize<int, 1>(fl_group, "trivial_idx", spec.trivial_idx, { (hsize_t)2 });
    }

    void evaluate_floquet_targets(const std::vector<std::pair<std::string, std::string>> &targets, bool distributed)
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
        if (!prepare_floquet_targets(targets, compute_target)) {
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
            H5::Group root = open_hopf_target_group(file, branch_path);
            const int nsol = get_number_of_solutions(root);
            pbar2.set_option(option::MaxProgress{ (size_t)std::max(1, nsol) });

            if (!distributed) {
                for (int j = 0; j < nsol; j++) {
                    pbar2.set_option(option::PrefixText{ fmt::format("[soln.{:4d}/{:4d}] ", j, nsol) });

                    TWIST::HopfBranchSolver solver;
                    solver.loadFromH5(root, j);
                    TWIST::FloquetSpectrum spec = solver.computeFloquet(12, 24, 1e-10, false);

                    serialize_floquet_spectrum(root, j, spec);
                    pbars.set_progress<1lu>((size_t)j + 1);
                }
            }
            else if (nsol > 0) {
                int count = 0;
                const int ndigits = std::max(1, (int)std::ceil(std::log10(std::max(2, nsol))));
                pbars.set_progress<1lu>(0lu);
                int j = 0;

#pragma omp parallel for private(j) schedule(dynamic, 1)
                for (j = 0; j < nsol; j++) {
                    std::optional<TWIST::HopfBranchSolver> solver;

#pragma omp critical
                    {
                        solver.emplace();
                        solver->loadFromH5(root, j);
                    }

                    TWIST::FloquetSpectrum spec = solver->computeFloquet(12, 24, 1e-10, false);

#pragma omp critical
                    {
                        serialize_floquet_spectrum(root, j, spec);
                        solver.reset();

                        count += 1;
                        pbar2.set_option(option::PostfixText{ fmt::format("{0:{2}d}/{1:{2}d}", count, nsol, ndigits) });
                        pbars.set_progress<1lu>((size_t)count);
                    }
                }
            }
            pbars.set_progress<0lu>(i + 1);
        }
        puts("");
    }

    std::vector<std::pair<std::string, std::string>> files_to_floquet_targets(const std::vector<std::string> &files)
    {
        std::vector<std::pair<std::string, std::string>> targets;
        targets.reserve(files.size());
        for (const auto &file : files) {
            targets.emplace_back(file, "");
        }
        return targets;
    }
} // namespace

void evaluate_floquet_for_each_solution_inplace(const std::vector<std::pair<std::string, std::string>> &targets)
{
    evaluate_floquet_targets(targets, false);
}

void evaluate_floquet_for_each_solution_inplace(const std::vector<std::string> &files)
{
    evaluate_floquet_targets(files_to_floquet_targets(files), false);
}

void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::pair<std::string, std::string>> &targets)
{
    evaluate_floquet_targets(targets, true);
}

void evaluate_floquet_for_each_solution_inplace_distributed(const std::vector<std::string> &files)
{
    evaluate_floquet_targets(files_to_floquet_targets(files), true);
}

void locate_all_floquet_bifurcations_inplace(const std::string &file, const std::string &branch_group_path)
{
    H5::H5File h5file(file, H5F_ACC_RDWR);
    H5::Group root = open_hopf_target_group(h5file, branch_group_path);
    const std::string label = format_target_label(file, branch_group_path);
    const int nsol = get_number_of_solutions(root);
    if (!root.nameExists("0/floquet")) {
        fmt::println("skipping '{}' because no Floquet data was found\n"
                     "make sure to run `twist postprocess {} -f` before bifurcation detection",
        label, file);
        return;
    }

    H5::Group basic = root.openGroup("basic_info");
    int pmask[2] = { 0, 1 };
    deserialize(basic, "pmask", pmask);

    int prev_nu = 0;
    uint64_t st0 = 0;
    {
        H5::Group s0 = root.openGroup("0");
        if (s0.nameExists("stype")) {
            deserialize(s0, "stype", st0);
        }
        H5::Group fg = root.openGroup("0/floquet");
        deserialize(fg, "n_unstable", prev_nu);
    }

    int count = 0;
    for (int k = 1; k < nsol; k++) {
        H5::Group sol_cur = root.openGroup(fmt::format("{}", k));
        H5::Group fg_cur = sol_cur.openGroup("floquet");
        H5::Group fg_prev = root.openGroup(fmt::format("{}/floquet", k - 1));

        int cur_nu = 0;
        deserialize(fg_cur, "n_unstable", cur_nu);

        // Emergence of primary Hopf branch at k=1 from steady torusPoint is expected, not a secondary Floquet bifurcation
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

            // Identify nontrivial multiplier closest to unit circle |mu|=1 in cur and prev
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

            // Do not overwrite index 0 torusPoint; tag the crossing solution k (or k-1 if k-1 is closer and k-1 > 0)
            const int tag_idx = (k - 1 > 0 && std::abs(std::abs(mu_p) - 1.0) < std::abs(std::abs(mu_c) - 1.0)) ? (k - 1) : k;
            H5::Group sol_tag = root.openGroup(fmt::format("{}", tag_idx));
            uint64_t existing_st = 0;
            deserialize(sol_tag, "stype", existing_st);
            if (existing_st == TWIST::SolutionTypes::regular) {
                H5::DataSet dset = sol_tag.openDataSet("stype");
                uint64_t val = (uint64_t)btype;
                dset.write(&val, H5::PredType::NATIVE_UINT64);
            }

            double *p_arr = nullptr;
            deserialize(sol_tag, "p", p_arr);
            fmt::println("[Floquet] {} near solution {} (param = {:.6e}, n_unstable: {} -> {})", bname, tag_idx, p_arr[pmask[1]], prev_nu, cur_nu);
            free(p_arr);
            count++;

            free(mr_cur);
            free(mi_cur);
            free(mr_prev);
            free(mi_prev);
        }
        prev_nu = cur_nu;
    }
    fmt::println("Detected {} secondary Floquet bifurcation(s) in '{}'", count, label);
}