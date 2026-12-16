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

    bool compute_hopf_eigenpair_fallback(TWIST::Collocator &col, double &out_omega, std::vector<std::complex<double>> &out_psi, const H5::Group *sols_grp, int sol_idx)
    {
        std::vector<double> alphar, alphai, beta;
        if (sols_grp && sols_grp->nameExists(fmt::format("{}/spectrum", sol_idx))) {
            H5::Group sp = sols_grp->openGroup(fmt::format("{}/spectrum", sol_idx));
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
    if (resume.empty() && (ncol_time < 2 || ncol_time > (int)TWIST::Modulating::MAX_RADAU_STAGES)) {
        throw std::runtime_error(fmt::format("--ncol-time must be between 2 and {}", TWIST::Modulating::MAX_RADAU_STAGES));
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
        const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5file);

        // Collect all modulating branches (v2 /branches/* with type==modulating, v1 standalone, or v1 /hopf_branches/*)
        std::vector<TWIST::BranchInfo> mod_branches;
        for (const auto &b : TWIST::list_branches(h5file)) {
            if (b.type == TWIST::BranchType::modulating) {
                mod_branches.push_back(b);
            }
        }
        if (mod_branches.empty()) {
            throw std::runtime_error(fmt::format("No Hopf/modulating branches found in '{}'.", resume_path));
        }

        TWIST::BranchInfo chosen;
        int idx = -1;
        bool has_idx = false;

        auto try_int = [](const std::string &s, int &out) -> bool {
            char *end = nullptr;
            long v = strtol(s.c_str(), &end, 10);
            if (end == s.c_str() || *end != '\0') {
                return false;
            }
            out = (int)v;
            return true;
        };

        auto find_mod_branch = [&](const std::string &req) -> std::optional<TWIST::BranchInfo> {
            for (const auto &b : mod_branches) {
                if (b.name == req || b.group_path == req || b.name == fmt::format("from_{}", req)) {
                    return b;
                }
            }
            return std::nullopt;
        };

        if (resume.size() == 1) {
            if (mod_branches.size() > 1) {
                fmt::println(stderr, "Multiple Hopf branches found in '{}'. Re-run with `--resume {} <branch> [index]`:", resume_path, resume_path);
                for (const auto &b : mod_branches) {
                    fmt::println(stderr, "  {} ({} solutions)", b.name, b.nsolutions);
                }
                throw std::runtime_error("Multiple Hopf branches found; specify a branch name with --resume");
            }
            chosen = mod_branches[0];
        }
        else if (resume.size() == 2) {
            auto found = find_mod_branch(resume[1]);
            if (found.has_value()) {
                chosen = found.value();
            }
            else if (mod_branches.size() == 1 && try_int(resume[1], idx)) {
                chosen = mod_branches[0];
                has_idx = true;
            }
            else {
                throw std::runtime_error(fmt::format("Hopf branch '{}' not found in '{}'.", resume[1], resume_path));
            }
        }
        else {
            auto found = find_mod_branch(resume[1]);
            if (!found.has_value()) {
                throw std::runtime_error(fmt::format("Hopf branch '{}' not found in '{}'.", resume[1], resume_path));
            }
            chosen = found.value();
            if (!try_int(resume[2], idx)) {
                throw std::runtime_error(fmt::format("Invalid solution index '{}'", resume[2]));
            }
            has_idx = true;
        }

        const int nsol = (int)chosen.nsolutions;
        idx = has_idx ? idx : (nsol - 1);
        idx = ((idx % nsol) + nsol) % nsol;

        param_name = parameter ? parameter.value() : infer_parameter_name(params, chosen.pmask[1], ainfo.np);
        branch_name = chosen.name;

        solver.loadFromH5(h5file, chosen.group_path, idx);
        solver.setSerializationTarget(h5file, chosen.group_path, nsol);
        skip_initial_serialize = true;
        target_h5_path = resume_path;
        solver.solveNewton(0.0, 1e-10, 1e-4, 10, verbose);
        solver.computeTangent();
        solver.acceptStep();
        fmt::println("Resumed modulating wave from '{}:/{}' index {} ({} = {:.6e}, T = {:.6f})", resume_path, chosen.group_path, idx, param_name, solver.continuationParam(), solver.period());
    }
    else {
        if (from_data.size() > 3) {
            throw std::runtime_error("--from-data expects <steady.h5> [branch] [index]");
        }
        const std::string &h5_path = from_data[0];
        verify_hdf5_file(h5_path);
        H5::H5File h5data(h5_path, H5F_ACC_RDONLY);
        const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5data);
        const bool is_v2 = (ainfo.format == TWIST::ArchiveFormat::multi_branch_v2);

        TWIST::BranchInfo parent_br;
        int sol_idx = -1;

        bool has_explicit_idx = false;
        if (from_data.size() == 3) {
            TWIST::resolve_branch_and_index(h5data, from_data, false, 0, parent_br, sol_idx);
            has_explicit_idx = true;
        }
        else if (from_data.size() == 2) {
            // Could be <index>, <branch>:<index>, or <branch> (auto-scan torusPoint in that branch)
            char *end = nullptr;
            long v = strtol(from_data[1].c_str(), &end, 10);
            if ((end != from_data[1].c_str() && *end == '\0') || (from_data[1].find(':') != std::string::npos)) {
                TWIST::resolve_branch_and_index(h5data, from_data, false, 0, parent_br, sol_idx);
                has_explicit_idx = true;
            }
            else {
                parent_br = TWIST::resolve_branch(h5data, from_data[1]);
                (void)v;
            }
        }
        else {
            // Auto-scan all steady/standing branches for SolutionTypes::torusPoint
            std::vector<std::pair<TWIST::BranchInfo, int>> hopf_hits;
            for (const auto &br : TWIST::list_branches(h5data)) {
                if (br.type == TWIST::BranchType::modulating) {
                    continue;
                }
                H5::Group sols = TWIST::open_solutions_group(h5data, br);
                for (int k = 0; k < (int)br.nsolutions; k++) {
                    H5::Group g = sols.openGroup(fmt::format("{}", k));
                    uint64_t st = 0;
                    if (is_v2 && g.attrExists("solution_type_id")) {
                        read_attr<uint64_t>(g, "solution_type_id", st);
                    }
                    else if (g.nameExists("stype")) {
                        deserialize(g, "stype", st);
                    }
                    if ((TWIST::SolutionTypes)st == TWIST::SolutionTypes::torusPoint) {
                        hopf_hits.emplace_back(br, k);
                    }
                }
            }
            if (hopf_hits.empty()) {
                throw std::runtime_error(fmt::format("No Hopf bifurcation (torusPoint) found in '{}'. Run `twist postprocess {} -s -b` first to locate Hopf points.", h5_path, h5_path));
            }
            if (hopf_hits.size() > 1) {
                fmt::println(stderr, "Multiple Hopf points found in '{}'. Re-run with `--from-data {} <branch> <index>`:", h5_path, h5_path);
                fmt::println(stderr, "  {:<16s} | {:>6s} | {:>14s} | {:>14s} | {:>14s}", "branch", "index", "parameter", "wave speed", "omega");
                for (const auto &[br, hi] : hopf_hits) {
                    H5::Group sols = TWIST::open_solutions_group(h5data, br);
                    H5::Group g = sols.openGroup(fmt::format("{}", hi));
                    double *p_arr = nullptr;
                    deserialize(g, "p", p_arr);
                    std::string omega_str = "-";
                    if (g.nameExists("hopf_info")) {
                        double om = 0.0;
                        H5::Group hg = g.openGroup("hopf_info");
                        if (hg.attrExists("omega")) {
                            read_attr<double>(hg, "omega", om);
                        }
                        else if (hg.nameExists("omega")) {
                            deserialize(hg, "omega", om);
                        }
                        omega_str = fmt::format("{:.6e}", om);
                    }
                    fmt::println(stderr, "  {:<16s} | {:6d} | {:14.6e} | {:14.6f} | {:>14s}", br.name, hi, p_arr[br.pmask[1]], p_arr[0], omega_str);
                    free(p_arr);
                }
                throw std::runtime_error("Multiple Hopf points found; specify a branch/index with --from-data");
            }
            parent_br = hopf_hits[0].first;
            sol_idx = hopf_hits[0].second;
            has_explicit_idx = true;
        }

        if (!has_explicit_idx) {
            // Auto-scan the explicitly chosen branch for torusPoint
            H5::Group sols = TWIST::open_solutions_group(h5data, parent_br);
            std::vector<int> hopf_indices;
            for (int k = 0; k < (int)parent_br.nsolutions; k++) {
                H5::Group g = sols.openGroup(fmt::format("{}", k));
                uint64_t st = 0;
                if (is_v2 && g.attrExists("solution_type_id")) {
                    read_attr<uint64_t>(g, "solution_type_id", st);
                }
                else if (g.nameExists("stype")) {
                    deserialize(g, "stype", st);
                }
                if ((TWIST::SolutionTypes)st == TWIST::SolutionTypes::torusPoint) {
                    hopf_indices.push_back(k);
                }
            }
            if (hopf_indices.empty()) {
                throw std::runtime_error(fmt::format("No Hopf bifurcation (torusPoint) found in branch '{}' of '{}'.", parent_br.name, h5_path));
            }
            if (hopf_indices.size() > 1) {
                throw std::runtime_error(fmt::format("Multiple Hopf points found in branch '{}'; specify `--from-data {} {} <index>`", parent_br.name, h5_path, parent_br.name));
            }
            sol_idx = hopf_indices[0];
        }

        param_name = parameter ? parameter.value() : infer_parameter_name(params, parent_br.pmask[1], ainfo.np);
        const int parnum = parameter ? resolve_parameter_index(params, param_name) : parent_br.pmask[1];
        const size_t nstages_file = parent_br.nstages;
        const size_t use_ncol = ncol ? (size_t)ncol.value() : nstages_file;

        TWIST::Collocator col;
        bool use_stored_hopf = false;
        if (use_ncol == nstages_file) {
            col = TWIST::Collocator(h5data, parent_br.group_path, sol_idx);
            lib = col.getLibHandle();
        }
        else {
            col = load_collocator_from_h5data_and_index(h5data, parent_br.group_path, sol_idx, use_ncol, &lib);
        }

        double omega = 0.0;
        std::vector<std::complex<double>> psi;
        H5::Group sols_grp = TWIST::open_solutions_group(h5data, parent_br);
        H5::Group sol_group = sols_grp.openGroup(fmt::format("{}", sol_idx));
        if (use_ncol == nstages_file && sol_group.nameExists("hopf_info")) {
            H5::Group hg = sol_group.openGroup("hopf_info");
            double *pr = nullptr, *pi = nullptr;
            size_t len = 0;
            if (hg.attrExists("omega")) {
                read_attr<double>(hg, "omega", omega);
            }
            else if (hg.nameExists("omega")) {
                deserialize(hg, "omega", omega);
            }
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
            if (!compute_hopf_eigenpair_fallback(col, omega, psi, &sols_grp, sol_idx)) {
                throw std::runtime_error(fmt::format("Failed to locate/refine Hopf eigenpair at index {}.", sol_idx));
            }
        }

        fmt::println("Initialized from Hopf point {}:{} ({} = {:.6e}, c = {:.6f}, omega = {:.6f}, T0 = {:.6f})", parent_br.name, sol_idx, param_name, col.p()[parnum], col.waveSpeed(), omega, (2.0 * M_PI) / omega);

        solver.initFromHopfPoint(col, omega, psi.data(), (size_t)nt, (size_t)ncol_time, parnum);
        solver.setModelMetadata(TWIST::load_model_metadata_from_spec(model, parameter_set, param_name, col.getDiffusion(), col.getNParam()));
        solver.setParentBranch(parent_br.name == "(root)" ? "" : parent_br.name);

        target_h5_path = h5_path;
        source_idx = sol_idx;
        if (branch_name_opt.has_value()) {
            branch_name = branch_name_opt.value();
        }
        else if (is_v2 && parent_br.name != "branch_0" && !parent_br.name.empty()) {
            branch_name = (tag == "latest") ? fmt::format("hopf_from_{}_{}", parent_br.name, sol_idx) : fmt::format("hopf_from_{}_{}_{}", parent_br.name, sol_idx, tag);
        }
        else {
            branch_name = (tag == "latest") ? fmt::format("from_{}", sol_idx) : fmt::format("from_{}_{}", sol_idx, tag);
        }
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
