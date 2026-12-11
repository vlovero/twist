#include "cli/cli_hopf.h"
#include "bif_points/hopf_point.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "modulating/hopf_branch_solver.h"
#include "modulating/hopf_continuation.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <omp.h>
#include <valarray>

namespace
{
    TWIST::Modulating::PrecondMode to_precond_mode(HopfPrecondOption opt)
    {
        switch (opt) {
        case HopfPrecondOption::direct_lagged:
            return TWIST::Modulating::PrecondMode::DirectLagged;
        case HopfPrecondOption::two_level:
            return TWIST::Modulating::PrecondMode::TwoLevel;
        case HopfPrecondOption::schur_bdf2:
            return TWIST::Modulating::PrecondMode::SchurBDF2;
        case HopfPrecondOption::schur_be:
            return TWIST::Modulating::PrecondMode::SchurBE;
        }
        return TWIST::Modulating::PrecondMode::DirectLagged;
    }

    TWIST::Modulating::LocalStageSolverMode to_local_solver_mode(HopfLocalSolverOption opt)
    {
        switch (opt) {
        case HopfLocalSolverOption::hw:
            return TWIST::Modulating::LocalStageSolverMode::HairerWanner;
        case HopfLocalSolverOption::bgs:
            return TWIST::Modulating::LocalStageSolverMode::BlockGaussSeidel;
        case HopfLocalSolverOption::hybrid:
            return TWIST::Modulating::LocalStageSolverMode::Hybrid;
        case HopfLocalSolverOption::umfpack:
            return TWIST::Modulating::LocalStageSolverMode::Umfpack;
        case HopfLocalSolverOption::hybrid_umf:
            return TWIST::Modulating::LocalStageSolverMode::HybridUmfpack;
        }
        return TWIST::Modulating::LocalStageSolverMode::HairerWanner;
    }

    std::string infer_parameter_name(const std::vector<std::string> &params, int parnum, size_t np)
    {
        if (parnum == (int)(np - 1)) {
            return "sps";
        }
        const int idx = parnum - 1;
        if (idx >= 0 && idx < (int)params.size()) {
            return params[idx];
        }
        return fmt::format("param{}", parnum);
    }

    int resolve_parameter_index(const std::vector<std::string> &params, const std::string &param_name)
    {
        if (param_name == "sps" || param_name == "spatial_period_scale") {
            return (int)params.size() + 1;
        }
        auto it = std::find(params.begin(), params.end(), param_name);
        if (it == params.end()) {
            throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", param_name));
        }
        return 1 + (int)(it - params.begin());
    }

    bool compute_hopf_eigenpair_fallback(TWIST::Collocator &col, double &out_omega, std::vector<std::complex<double>> &out_psi, H5::H5File *h5_file, int sol_idx)
    {
        std::vector<double> alphar, alphai, beta;
        if (h5_file && h5_file->nameExists(fmt::format("{}/spectrum", sol_idx))) {
            H5::Group sp = h5_file->openGroup(fmt::format("{}/spectrum", sol_idx));
            double *ar = nullptr, *ai = nullptr, *bt = nullptr;
            size_t len = 0;
            deserialize(sp, "alphar", ar, len);
            deserialize(sp, "alphai", ai, len);
            deserialize(sp, "beta", bt, len);
            alphar.assign(ar, ar + len);
            alphai.assign(ai, ai + len);
            beta.assign(bt, bt + len);
            free(ar);
            free(ai);
            free(bt);
        }
        else {
            col.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
        }

        // Find complex pair closest to imaginary axis (min |Re(lambda)| with Im(lambda) > 1e-6)
        double best_re = std::numeric_limits<double>::infinity();
        std::complex<double> best_k(0.0, 0.0);
        const size_t N = beta.size();
        for (size_t i = 0; i < N; i++) {
            if (std::abs(beta[i]) < N * std::numeric_limits<double>::epsilon()) {
                continue;
            }
            const double re = alphar[i] / beta[i];
            const double im = alphai[i] / beta[i];
            if (im > 1e-6 && std::abs(re) < best_re) {
                best_re = std::abs(re);
                best_k = std::complex<double>(re, im);
            }
        }
        if (!std::isfinite(best_re) || best_k.imag() <= 1e-6) {
            return false;
        }

        const size_t node = col.getNode();
        double M[node * node], D[node];
        TWIST::Bifurcation::setup_m_and_d(node, M, D, col.indicesToDelete(), col.getDiffusion(), col.spatialPeriod(), col.waveSpeed());
        TWIST::ColMat::ComplexMatrix A, B;
        TWIST::ColMat::ComplexBoundaryConditions bc, zbc;
        std::valarray<std::complex<double>> v;
        TWIST::Bifurcation::get_initial_eigenvector(best_k, v, &col, A, B, &bc, &zbc, M, col.colA(), col.colB());
        TWIST::Bifurcation::refine_eigenpair(best_k, v, &col, A, B, &bc, &zbc, M, col.colA(), col.colB());

        out_omega = std::abs(best_k.imag());
        out_psi.resize(v.size());
        const bool conj_v = (best_k.imag() < 0.0);
        for (size_t i = 0; i < v.size(); i++) {
            out_psi[i] = conj_v ? std::conj(v[i]) : v[i];
        }
        return true;
    }
} // namespace

int HopfArgs::run()
{
    if (nthreads) {
        if (nthreads.value() <= 0) {
            throw std::runtime_error("number of threads must be positive");
        }
        omp_set_num_threads(nthreads.value());
    }
    omp_set_max_active_levels(1);
    OpenBLASThreadContext __openblas_context(1);

    if (!std::filesystem::exists(model)) {
        throw std::runtime_error(fmt::format("file {} does not exist", model));
    }
    if (from_data.empty() && resume.empty()) {
        throw std::runtime_error("must specify either --from-data <steady.h5> [idx] or --resume <hopf.h5> [idx]");
    }
    if (!from_data.empty() && !resume.empty()) {
        throw std::runtime_error("--from-data and --resume are mutually exclusive");
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    verified_json_load(model, doc, parser);
    const std::string name = std::string(get_json_string(doc, "name"));
    const std::vector<std::string> params = entry_to_list<std::string>("params", doc, false);

    if (gmres_dim <= 0) {
        throw std::runtime_error("--gmres-dim must be positive");
    }
    if (direct_lag <= 0) {
        throw std::runtime_error("--direct-lag must be positive");
    }
    if (recycle_k <= 0) {
        throw std::runtime_error("--recycle-k must be positive");
    }
    if (windows && windows.value() <= 0) {
        throw std::runtime_error("--windows must be positive");
    }

    TWIST::Modulating::HopfBranchSolver solver;
    TWIST::Modulating::HopfSolverConfig solver_cfg;
    solver_cfg.precond_mode = to_precond_mode(precond);
    solver_cfg.outer_solver = outer_solver;
    solver_cfg.local_solver = to_local_solver_mode(local_solver);
    solver_cfg.outer_gmres_dim = gmres_dim;
    solver_cfg.direct_lag_max = direct_lag;
    solver_cfg.outer_recycle_k = recycle_k;
    solver_cfg.user_win_M = windows ? (size_t)windows.value() : 0;
    solver.setSolverConfig(solver_cfg);
    std::string param_name;
    std::string target_h5_path;
    std::string branch_name;
    int source_idx = -1;
    bool skip_initial_serialize = false;
    TWIST::LibHandle lib;

    if (!resume.empty()) {
        if (resume.size() > 3) {
            throw std::runtime_error("--resume expects <file.h5> [branch] [index]");
        }
        const std::string &resume_path = resume[0];
        verify_hdf5_file(resume_path);
        H5::H5File h5file(resume_path, H5F_ACC_RDWR);

        int ftype = TWIST::FileType::continuation;
        if (h5file.nameExists("meta_data/file_type")) {
            H5::Group meta = h5file.openGroup("meta_data");
            deserialize(meta, "file_type", ftype);
        }

        if (ftype == TWIST::FileType::hopf_continuation) {
            if (resume.size() > 2) {
                throw std::runtime_error("--resume on a standalone hopf file expects <hopf.h5> [index]");
            }
            const int nsol = get_number_of_solutions(h5file);
            int idx = (resume.size() == 2) ? atoi(resume[1].c_str()) : (nsol - 1);
            idx = ((idx % nsol) + nsol) % nsol;

            H5::Group basic = h5file.openGroup("basic_info");
            int pmask_file[2] = { 0, 1 };
            size_t np_file = 0;
            deserialize(basic, "pmask", pmask_file);
            deserialize(basic, "np", np_file);
            param_name = parameter ? parameter.value() : infer_parameter_name(params, pmask_file[1], np_file);

            solver.loadFromH5(h5file, idx);
            solver.setSerializationTarget(h5file, "", nsol);
            skip_initial_serialize = true;
            solver.solveNewton(0.0, 1e-10, 1e-4, 10, verbose);
            solver.computeTangent();
            solver.acceptStep();
            fmt::println("Resumed modulating wave from '{}' index {} ({} = {:.6e}, T = {:.6f})", resume_path, idx, param_name, solver.continuationParam(), solver.period());
        }
        else {
            std::vector<std::string> branches = get_hopf_branch_names(h5file);
            if (branches.empty()) {
                throw std::runtime_error(fmt::format("No Hopf branches found in '{}' under /hopf_branches.", resume_path));
            }
            if (resume.size() == 1) {
                if (branches.size() > 1) {
                    fmt::println(stderr, "Multiple Hopf branches found in '{}'. Re-run with `--resume {} <branch> [index]`:", resume_path, resume_path);
                    for (const std::string &b : branches) {
                        H5::Group bg = h5file.openGroup(fmt::format("hopf_branches/{}", b));
                        fmt::println(stderr, "  {} ({} solutions)", b, get_number_of_solutions(bg));
                    }
                    throw std::runtime_error("Multiple Hopf branches found; specify a branch name with --resume");
                }
                branch_name = branches[0];
            }
            else {
                const std::string &arg_b = resume[1];
                if (std::find(branches.begin(), branches.end(), arg_b) != branches.end()) {
                    branch_name = arg_b;
                }
                else if (std::find(branches.begin(), branches.end(), fmt::format("from_{}", arg_b)) != branches.end()) {
                    branch_name = fmt::format("from_{}", arg_b);
                }
                else {
                    throw std::runtime_error(fmt::format("Hopf branch '{}' not found in '{}'.", arg_b, resume_path));
                }
            }

            const std::string branch_path = fmt::format("hopf_branches/{}", branch_name);
            H5::Group bg = h5file.openGroup(branch_path);
            const int nsol = get_number_of_solutions(bg);
            int idx = (resume.size() == 3) ? atoi(resume[2].c_str()) : (nsol - 1);
            idx = ((idx % nsol) + nsol) % nsol;

            H5::Group basic = bg.openGroup("basic_info");
            int pmask_file[2] = { 0, 1 };
            size_t np_file = 0;
            deserialize(basic, "pmask", pmask_file);
            deserialize(basic, "np", np_file);
            param_name = parameter ? parameter.value() : infer_parameter_name(params, pmask_file[1], np_file);

            solver.loadFromH5(bg, idx);
            solver.setSerializationTarget(h5file, branch_path, nsol);
            skip_initial_serialize = true;
            target_h5_path = resume_path;
            solver.solveNewton(0.0, 1e-10, 1e-4, 10, verbose);
            solver.computeTangent();
            solver.acceptStep();
            fmt::println("Resumed modulating wave from '{}:/{}' index {} ({} = {:.6e}, T = {:.6f})", resume_path, branch_path, idx, param_name, solver.continuationParam(), solver.period());
        }
    }
    else {
        if (from_data.size() > 2) {
            throw std::runtime_error("--from-data expects <steady.h5> [index]");
        }
        const std::string &h5_path = from_data[0];
        verify_hdf5_file(h5_path);
        H5::H5File h5data(h5_path, H5F_ACC_RDONLY);
        const int nsol = get_number_of_solutions(h5data);

        int sol_idx = -1;
        if (from_data.size() == 2) {
            sol_idx = atoi(from_data[1].c_str());
            sol_idx = ((sol_idx % nsol) + nsol) % nsol;
        }
        else {
            // Auto-scan for SolutionTypes::torusPoint entries
            std::vector<int> hopf_indices;
            for (int k = 0; k < nsol; k++) {
                H5::Group g = h5data.openGroup(fmt::format("{}", k));
                TWIST::SolutionTypes st = TWIST::SolutionTypes::regular;
                deserialize<TWIST::SolutionTypes>(g, "stype", st);
                if (st == TWIST::SolutionTypes::torusPoint) {
                    hopf_indices.push_back(k);
                }
            }
            if (hopf_indices.empty()) {
                throw std::runtime_error(fmt::format("No Hopf bifurcation (torusPoint) found in '{}'. Run `twist postprocess {} -s -b` first to locate Hopf points.", h5_path, h5_path));
            }
            if (hopf_indices.size() > 1) {
                H5::Group basic = h5data.openGroup("basic_info");
                int pmask_file[2] = { 0, 1 };
                deserialize(basic, "pmask", pmask_file);
                fmt::println(stderr, "Multiple Hopf points found in '{}'. Re-run with `--from-data {} <index>`:", h5_path, h5_path);
                fmt::println(stderr, "  {:>6s} | {:>14s} | {:>14s} | {:>14s}", "index", "parameter", "wave speed", "omega");
                for (int hi : hopf_indices) {
                    H5::Group g = h5data.openGroup(fmt::format("{}", hi));
                    double *p_arr = nullptr;
                    deserialize(g, "p", p_arr);
                    std::string omega_str = "-";
                    if (g.nameExists("hopf_info")) {
                        double om = 0.0;
                        H5::Group hg = g.openGroup("hopf_info");
                        deserialize(hg, "omega", om);
                        omega_str = fmt::format("{:.6e}", om);
                    }
                    fmt::println(stderr, "  {:6d} | {:14.6e} | {:14.6f} | {:>14s}", hi, p_arr[pmask_file[1]], p_arr[0], omega_str);
                    free(p_arr);
                }
                throw std::runtime_error("Multiple Hopf points found; specify a solution index with --from-data");
            }
            sol_idx = hopf_indices[0];
        }

        H5::Group basic = h5data.openGroup("basic_info");
        int pmask_file[2] = { 0, 1 };
        size_t np_file = 0, nstages_file = 10;
        deserialize(basic, "pmask", pmask_file);
        deserialize(basic, "np", np_file);
        deserialize(basic, "nstages", nstages_file);

        param_name = parameter ? parameter.value() : infer_parameter_name(params, pmask_file[1], np_file);
        const int parnum = parameter ? resolve_parameter_index(params, param_name) : pmask_file[1];
        const size_t use_ncol = ncol ? (size_t)ncol.value() : nstages_file;

        TWIST::Collocator col;
        bool use_stored_hopf = false;
        if (use_ncol == nstages_file) {
            col = TWIST::Collocator(h5data, sol_idx);
            lib = col.getLibHandle();
        }
        else {
            col = load_collocator_from_h5data_and_index(h5data, sol_idx, use_ncol, &lib);
        }

        double omega = 0.0;
        std::vector<std::complex<double>> psi;
        H5::Group sol_group = h5data.openGroup(fmt::format("{}", sol_idx));
        if (use_ncol == nstages_file && sol_group.nameExists("hopf_info")) {
            H5::Group hg = sol_group.openGroup("hopf_info");
            double *pr = nullptr, *pi = nullptr;
            size_t len = 0;
            deserialize(hg, "omega", omega);
            deserialize(hg, "psi_real", pr, len);
            deserialize(hg, "psi_imag", pi, len);
            if (len == col.NUnknowns() && omega > 0.0) {
                psi.resize(len);
                for (size_t i = 0; i < len; i++) {
                    psi[i] = std::complex<double>(pr[i], pi[i]);
                }
                use_stored_hopf = true;
            }
            free(pr);
            free(pi);
        }

        if (!use_stored_hopf) {
            fmt::println("Computing Hopf eigenpair at solution index {}...", sol_idx);
            if (!compute_hopf_eigenpair_fallback(col, omega, psi, &h5data, sol_idx)) {
                throw std::runtime_error(fmt::format("Failed to locate/refine Hopf eigenpair at index {}.", sol_idx));
            }
        }

        fmt::println("Initialized from Hopf point {} ({} = {:.6e}, c = {:.6f}, omega = {:.6f}, T0 = {:.6f})", sol_idx, param_name, col.p()[parnum], col.waveSpeed(), omega, (2.0 * M_PI) / omega);

        solver.initFromHopfPoint(col, omega, psi.data(), (size_t)nt, (size_t)ncol_time, parnum);

        target_h5_path = h5_path;
        source_idx = sol_idx;
        branch_name = (tag == "latest") ? fmt::format("from_{}", sol_idx) : fmt::format("from_{}_{}", sol_idx, tag);
    }

    TWIST::Modulating::HopfContinuationBounds bounds;
    bounds.ds = ds;
    bounds.dsmin = dsmin;
    bounds.dsmax = dsmax;
    bounds.parmin = parmin;
    bounds.parmax = parmax;
    bounds.geps = geps;
    bounds.min_nodes_adapt = (size_t)min_nodes;
    bounds.max_nodes_adapt = (size_t)max_nodes;
    bounds.min_nt_adapt = (size_t)min_nt;
    bounds.max_nt_adapt = (size_t)max_nt;
    bounds.allow_mesh_adaptation = !no_adapt;

    TWIST::Modulating::hopf_continuation_work_loop(solver, bounds, name, parameter_set, param_name, tag, prefix, verbose, max_steps, target_h5_path, branch_name, source_idx, skip_initial_serialize);
    return 0;
}

void HopfArgs::welcome()
{
    fmt::println("Continue modulating traveling wave (relative periodic orbit) branches from Hopf points");
}
