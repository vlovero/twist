#include "cli/cli_continuation.h"
#include "h5_archive.h"
#include "linalg.h"
#include "tools/helpers.h"

namespace
{
    /// @brief Infer the continuation parameter name from model params and parameter index.
    std::string infer_cont_param_name(const std::vector<std::string> &params, const int par_idx)
    {
        if (par_idx == (int)params.size() + 1) {
            return "sps";
        }
#ifdef TEST_WAVE_NUMBER_PARAM
        if (par_idx == (int)params.size() + 2) {
            return "wave_number";
        }
#endif
        if (par_idx >= 1 && par_idx <= (int)params.size()) {
            return params[(size_t)(par_idx - 1)];
        }
        return "sps";
    }

    /// @brief Ensure a resumed Collocator's tangent vector is valid and aligned with
    ///        the forward secant (idx - 1 -> idx) so continuation never backtracks.
    void orient_resumed_collocator_tangent(TWIST::Collocator &collocator, const H5::H5File &h5file, const TWIST::BranchInfo &br, const int idx)
    {
        const size_t N_state = collocator.NUnknowns();
        const size_t N_total = N_state + (size_t)TWIST::max_nparam;
        const double *ns = collocator.nullspace();
        if (ns == nullptr || norm2(ns, N_total) < 1e-12) {
            collocator.generateNullspace();
            ns = collocator.nullspace();
        }

        if (idx <= 0) {
            return;
        }

        // Walk backwards from idx - 1 to find the nearest earlier solution with
        // a non-trivial parameter displacement (skipping duplicate/clamped boundary
        // steps at parmin/parmax where only mesh adaptation jitter may differ).
        for (int prev_idx = idx - 1; prev_idx >= 0; prev_idx--) {
            TWIST::Collocator prev_col(h5file, br.group_path, prev_idx);
            const double dc = collocator.waveSpeed() - prev_col.waveSpeed();
            const double dalpha = collocator.getContinuationParameterValue() - prev_col.getContinuationParameterValue();
            const double dp_nrm = std::hypot(dc, dalpha);
            if (dp_nrm <= 1e-6) {
                continue;
            }

            // Parameter secant dot product is invariant to spatial mesh adaptation and phase shifts.
            const double param_dot = ns[N_total - 2] * dc + ns[N_total - 1] * dalpha;
            const double ns_param_nrm = std::hypot(ns[N_total - 2], ns[N_total - 1]);
            if (ns_param_nrm > 1e-12 && std::abs(param_dot) > 1e-3 * dp_nrm * ns_param_nrm) {
                if (param_dot < 0.0) {
                    collocator.flipNullspaceDirection();
                }
                return;
            }

            // Fallback to full state+param dot product only when spatial meshes are identical.
            if (prev_col.getNNodes() == collocator.getNNodes() && prev_col.getNStages() == collocator.getNStages()) {
                const double *t_curr = collocator.t();
                const double *t_prev = prev_col.t();
                bool same_mesh = true;
                for (size_t k = 0; k < collocator.getNNodes(); k++) {
                    if (std::abs(t_curr[k] - t_prev[k]) > 1e-12) {
                        same_mesh = false;
                        break;
                    }
                }
                if (same_mesh) {
                    double sec_dot = param_dot;
                    const double *y_curr = collocator.y();
                    const double *y_prev = prev_col.y();
                    for (size_t i = 0; i < N_state; i++) {
                        sec_dot += ns[i] * (y_curr[i] - y_prev[i]);
                    }
                    if (sec_dot < 0.0) {
                        collocator.flipNullspaceDirection();
                    }
                    return;
                }
            }
        }
    }
} // namespace

int ContinuationArgs::run()
{
    if (!quiet) {
        // this->print();
        puts("");
    }

    if (nthreads) {
        if (nthreads <= 0) {
            throw std::runtime_error("number of threads must be positive");
        }
        omp_set_num_threads(nthreads.value());
    }

    if (!from_data.empty() && !resume.empty()) {
        throw std::runtime_error("--from-data and --resume are mutually exclusive");
    }
    if (forward && backward) {
        throw std::runtime_error("Cannot specify both --forward (-f) and --backward (-b)");
    }

    int parnum = -1;
    std::string name;
    std::string param_name;
    std::vector<std::string> params;
    TWIST::Collocator collocator;
    TWIST::LibHandle lib;

    if (!std::filesystem::exists(model)) {
        throw std::runtime_error(fmt::format("file {} does not exist", model));
    }

    {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        verified_json_load(model, doc, parser);
        name = std::string(get_json_string(doc, "name"));
        params = entry_to_list<std::string>("params", doc, false);
    }

    if (!resume.empty()) {
        if (resume.size() > 3) {
            throw std::runtime_error("--resume expects <file.h5> [branch] [index]");
        }
        const std::string &resume_path = resume[0];
        verify_hdf5_file(resume_path);

        H5::H5File h5_resume(resume_path, H5F_ACC_RDWR);
        const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5_resume);
        TWIST::BranchInfo br;
        int idx = -1;
        TWIST::resolve_branch_and_index(h5_resume, resume, true, -1, br, idx);
        if (br.nsolutions == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' in '{}' contains 0 solutions", br.name, resume_path));
        }
        if (br.type != TWIST::BranchType::periodic && br.type != TWIST::BranchType::standing) {
            throw std::runtime_error(fmt::format("Cannot resume branch '{}' of type '{}' with `twist continuation`", br.name, TWIST::branch_type_name(br.type)));
        }
        idx = ((idx % (int)br.nsolutions) + (int)br.nsolutions) % (int)br.nsolutions;

        if (parameter.has_value()) {
            param_name = parameter.value();
        }
        else if (!ainfo.continuation_parameter.empty()) {
            param_name = ainfo.continuation_parameter;
        }
        else {
            param_name = infer_cont_param_name(params, br.pmask[1]);
        }

        auto loc = std::find(params.begin(), params.end(), param_name);
        if ((param_name == "sps") || (param_name == "spatial_period_scale")) {
            parnum = (int)params.size() + 1;
        }
#if TEST_WAVE_NUMBER_PARAM
        else if (param_name == "wave_number") {
            parnum = (int)params.size() + 2;
        }
#endif
        else if (loc == params.end()) {
            throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", param_name));
        }
        else {
            parnum = 1 + (int)(loc - params.begin());
        }

        collocator = TWIST::Collocator(h5_resume, br.group_path, idx);
        lib = collocator.getLibHandle();
        if (standing_wave && (!collocator.isStandingWave())) {
            collocator.enableStandingWaveMode();
        }
        collocator.setLinearSolver(linear_solver);
        collocator.setContinuationParameter(parnum);

        // Ensure tangent is valid and oriented strictly forward along the existing branch
        orient_resumed_collocator_tangent(collocator, h5_resume, br, idx);

        // Append newly computed steps directly to the resumed branch
        const bool is_v2 = (br.format == TWIST::ArchiveFormat::multi_branch_v2);
        collocator.setSerializationTarget(h5_resume, br.group_path, (int)br.nsolutions, is_v2);
        collocator.setModelMetadata(TWIST::load_model_metadata_from_spec(model, parameter_set, param_name, collocator.getDiffusion(), collocator.getNParam()));

        if (!quiet) {
            fmt::println("Resuming continuation from '{}:{}' index {} ({} = {:.6e}, c = {:.6f})", resume_path, br.name, idx, param_name, collocator.getContinuationParameterValue(), collocator.waveSpeed());
        }

        // Positive ds continues forward along the oriented tangent; -b intentionally reverses
        ds = std::abs(ds) * (backward ? -1 : 1);
        const bool stop_on_sign_change = (!allow_speed_sign_change) && (!collocator.isStandingWave());
        TWIST::ContinuationBounds bounds{ ds, dsmin, dsmax, parmin, parmax, solve_geps, solve_min_nodes, solve_max_nodes, true, stop_on_sign_change };
        continuation_work_loop(collocator, parnum, bounds, name, parameter_set, param_name, tag, prefix, false, nullptr, true);

        TWIST::append_v2_history(h5_resume);
        h5_resume.flush(H5F_SCOPE_GLOBAL);
        h5_resume.close();
        return 0;
    }

    if (!parameter.has_value()) {
        throw std::runtime_error("Must specify continuation parameter with -p/--parameter");
    }
    param_name = parameter.value();

    if (from_data.size() != 0) {
        if (from_data.size() < 2 || from_data.size() > 3) {
            throw std::runtime_error("--from-data keyword must have the form '--from-data <path> [branch] <index>' or '--from-data <path> <branch>:<index>'");
        }
        verify_hdf5_file(from_data[0]);

        H5::H5File h5data(from_data[0], H5F_ACC_RDONLY);
        TWIST::BranchInfo br;
        int solution_index = 0;
        TWIST::resolve_branch_and_index(h5data, from_data, false, 0, br, solution_index);
        collocator = load_collocator_from_h5data_and_index(h5data, br.group_path, solution_index, ncol, &lib);
        h5data.close();
        if (standing_wave && (!collocator.isStandingWave())) {
            collocator.enableStandingWaveMode();
        }
    }
    else {
        collocator = load_collocator_from_spec_and_init(ncol, model, parameter_set, &lib, standing_wave);
    }
    collocator.setLinearSolver(linear_solver);

    {
        auto loc = std::find(params.begin(), params.end(), param_name);
        if ((param_name == "sps") || (param_name == "spatial_period_scale")) {
            parnum = (int)params.size() + 1;
        }
#if TEST_WAVE_NUMBER_PARAM
        else if (param_name == "wave_number") {
            parnum = (int)params.size() + 2;
        }
#endif
        else if (loc == params.end()) {
            throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", param_name));
        }
        else {
            parnum = 1 + (int)(loc - params.begin());
        }
    }

    collocator.setModelMetadata(TWIST::load_model_metadata_from_spec(model, parameter_set, param_name, collocator.getDiffusion(), collocator.getNParam()));
    collocator.setSerializationBranchName(branch_name);

    if (from_data.empty() || solve_init) {
        collocator.solveWithAdaptation(solve_nadapt, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, !quiet);
    }
    if (add_bumps > 0) {
        collocator.copyCollocatorDataIntoSelf(extend_to_multiwave_solution(collocator, add_bumps));
        collocator.solveWithAdaptation(solve_nadapt, solve_geps, (add_bumps + 1) * solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, !quiet);
    }
    puts("");

    ds = std::abs(ds) * (backward ? -1 : 1);

    // void continuation_work_loop(collocator_t &collocator, int parnum, bounds, const std::string &name, const std::string &paramter_set, const std::string &tag)
    const bool stop_on_sign_change = (!allow_speed_sign_change) && (!collocator.isStandingWave());
    TWIST::ContinuationBounds bounds{ ds, dsmin, dsmax, parmin, parmax, solve_geps, solve_min_nodes, solve_max_nodes, true, stop_on_sign_change };
    continuation_work_loop(collocator, parnum, bounds, name, parameter_set, param_name, tag, prefix);
    return 0;
}

void ContinuationArgs::welcome()
{
    fmt::println("Generate a dispersion curve using numerical continuation");
}