#include "cli/cli_two_param.h"
#include "bif_points/bif_curve_solver.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "h5_archive.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <filesystem>
#include <omp.h>
#include <stdexcept>

namespace
{
    int resolve_param_index(const std::vector<std::string> &params_list, const std::string &name)
    {
        if (name == "c") {
            throw std::runtime_error("Wave speed 'c' is solved implicitly and cannot be selected as a continuation parameter.");
        }
        if (name == "sps" || name == "spatial_period_scale") {
            return (int)params_list.size() + 1;
        }
        auto it = std::find(params_list.begin(), params_list.end(), name);
        if (it != params_list.end()) {
            return (int)(it - params_list.begin()) + 1;
        }
        throw std::runtime_error(fmt::format("Parameter '{}' is not defined in model spec.", name));
    }

    std::string param_name_from_index(const std::vector<std::string> &params_list, int idx)
    {
        if (idx == 0) {
            return "c";
        }
        if (idx >= 1 && (size_t)(idx - 1) < params_list.size()) {
            return params_list[(size_t)(idx - 1)];
        }
        if (idx == (int)params_list.size() + 1) {
            return "sps";
        }
        return fmt::format("param{}", idx);
    }

    TWIST::SolutionTypes read_solution_stype(const H5::Group &sols, int idx)
    {
        H5::Group sg = sols.openGroup(fmt::format("{}", idx));
        uint64_t st = 0;
        if (sg.attrExists("solution_type_id")) {
            read_attr<uint64_t>(sg, "solution_type_id", st);
        }
        else if (sg.nameExists("stype")) {
            deserialize(sg, "stype", st);
        }
        return (TWIST::SolutionTypes)st;
    }
} // namespace

int TwoParamArgs::run()
{
    if (from_data.empty() && resume.empty()) {
        throw std::runtime_error("Must specify either --from-data <file.h5> [branch] [index] or --resume <file.h5> [branch] [index].");
    }
    if (!from_data.empty() && !resume.empty()) {
        throw std::runtime_error("--from-data and --resume are mutually exclusive.");
    }
    if (p1min >= p1max) {
        throw std::runtime_error(fmt::format("--p1min ({}) must be strictly less than --p1max ({}).", p1min, p1max));
    }
    if (p2min >= p2max) {
        throw std::runtime_error(fmt::format("--p2min ({}) must be strictly less than --p2max ({}).", p2min, p2max));
    }
    if (dsmin > dsmax) {
        throw std::runtime_error(fmt::format("--dsmin ({}) must be <= --dsmax ({}).", dsmin, dsmax));
    }
    if (nthreads.has_value()) {
        if (nthreads.value() <= 0) {
            throw std::runtime_error("--nthreads must be positive.");
        }
        omp_set_num_threads(nthreads.value());
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    verified_json_load(model, doc, parser);
    const std::string model_name = std::string(get_json_string(doc, "name"));
    const std::vector<std::string> params_list = entry_to_list<std::string>("params", doc, false);

    TWIST::Bifurcation::TwoParamConfig cfg;
    cfg.p1min = p1min;
    cfg.p1max = p1max;
    cfg.p2min = p2min;
    cfg.p2max = p2max;
    cfg.ds = ds;
    cfg.dsmin = dsmin;
    cfg.dsmax = dsmax;
    cfg.max_steps = max_steps;
    cfg.solve_tol = solve_tol;
    cfg.solve_geps = solve_geps;
    cfg.min_damp = solve_min_damp;
    cfg.max_iter = solve_max_iter;
    cfg.min_nodes = min_nodes;
    cfg.max_nodes = max_nodes;
    cfg.allow_adapt = !no_adapt;
    cfg.bloch_gamma = gamma;
    cfg.allow_speed_sign_change = allow_speed_sign_change;
    cfg.detect_codim2 = !no_codim2;
    cfg.forward = forward;
    cfg.backward = backward;
    cfg.verbose = verbose;
    cfg.quiet = quiet;

    TWIST::Bifurcation::TwoParamBifSolver solver;
    std::string out_path;
    std::string branch_name;
    std::string parent_branch;
    int parent_index = -1;
    std::string source_file;
    bool append_existing = false;

    if (!resume.empty()) {
        const std::string h5_path = resume[0];
        verify_hdf5_file(h5_path);
        H5::H5File h5_in(h5_path, H5F_ACC_RDONLY);
        TWIST::BranchInfo br;
        int idx = -1;
        TWIST::resolve_branch_and_index(h5_in, resume, true, -1, br, idx);
        if (br.nsolutions == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' in '{}' contains 0 solutions.", br.name, h5_path));
        }
        idx = ((idx % (int)br.nsolutions) + (int)br.nsolutions) % (int)br.nsolutions;

        if (bif_type != "auto") {
            cfg.type = TWIST::Bifurcation::bif_curve_type_from_name(bif_type);
        }
        else if (!br.bifurcation_type.empty()) {
            cfg.type = TWIST::Bifurcation::bif_curve_type_from_name(br.bifurcation_type);
        }
        else {
            throw std::runtime_error("Could not infer bifurcation type from resumed branch; pass --type explicitly.");
        }

        cfg.param1_name = param1.has_value() ? param1.value() : (!br.parameter1_name.empty() ? br.parameter1_name : param_name_from_index(params_list, br.parameter1_idx));
        cfg.param2_name = param2.has_value() ? param2.value() : (!br.parameter2_name.empty() ? br.parameter2_name : param_name_from_index(params_list, br.parameter2_idx));
        cfg.param1_idx = resolve_param_index(params_list, cfg.param1_name);
        cfg.param2_idx = resolve_param_index(params_list, cfg.param2_name);
        if (gamma == 0.0 && br.bloch_gamma != 0.0) {
            cfg.bloch_gamma = br.bloch_gamma;
        }
        h5_in.close();

        solver.resumeFromH5(h5_path, br.group_path, idx, cfg, model);
        if (!solver.computeTangent(true)) {
            throw std::runtime_error("Failed to compute continuation tangent when resuming 2-parameter branch.");
        }
        if (backward && !forward) {
            solver.flipTangentDirection();
        }
        out_path = h5_path;
        branch_name = branch_name_opt.has_value() ? branch_name_opt.value() : br.name;
        append_existing = !branch_name_opt.has_value();
        parent_branch = br.parent_branch;
        parent_index = br.parent_index;
        source_file = br.source_file;
    }
    else {
        if (!param2.has_value()) {
            throw std::runtime_error("Must specify second continuation parameter via --param2.");
        }
        const std::string h5_path = from_data[0];
        verify_hdf5_file(h5_path);
        source_file = h5_path;

        H5::H5File h5_in(h5_path, H5F_ACC_RDONLY);
        TWIST::BranchInfo br;
        int idx = 0;
        const bool index_given = (from_data.size() >= 2) && (from_data[1].find(':') != std::string::npos || from_data.size() >= 3 || std::all_of(from_data[1].begin(), from_data[1].end(), [](unsigned char ch) { return std::isdigit(ch) || ch == '-'; }));
        TWIST::resolve_branch_and_index(h5_in, from_data, true, 0, br, idx);
        if (br.nsolutions == 0) {
            throw std::runtime_error(fmt::format("Branch '{}' in '{}' contains 0 solutions.", br.name, h5_path));
        }

        H5::Group sols = TWIST::open_solutions_group(h5_in, br);
        if (!index_given) {
            // Auto-scan for first matching codim-1 bifurcation point
            bool found = false;
            for (size_t k = 0; k < br.nsolutions; k++) {
                const TWIST::SolutionTypes st = read_solution_stype(sols, (int)k);
                TWIST::Bifurcation::BifCurveType inferred;
                if (!TWIST::Bifurcation::infer_bif_curve_type(st, inferred)) {
                    continue;
                }
                if (bif_type == "auto" || inferred == TWIST::Bifurcation::bif_curve_type_from_name(bif_type)) {
                    idx = (int)k;
                    cfg.type = inferred;
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error(fmt::format("No matching codimension-1 bifurcation point found in '{}:{}'. Pass an explicit solution index.", h5_path, br.name));
            }
        }
        else {
            idx = ((idx % (int)br.nsolutions) + (int)br.nsolutions) % (int)br.nsolutions;
            if (bif_type == "auto") {
                const TWIST::SolutionTypes st = read_solution_stype(sols, idx);
                if (!TWIST::Bifurcation::infer_bif_curve_type(st, cfg.type)) {
                    throw std::runtime_error(fmt::format("Solution index {} has type '{}' (not a codimension-1 bifurcation). Specify --type fold|hopf|pd|bp explicitly.", idx, TWIST::solution_type_name(st)));
                }
            }
            else {
                cfg.type = TWIST::Bifurcation::bif_curve_type_from_name(bif_type);
            }
        }

        cfg.param1_idx = param1.has_value() ? resolve_param_index(params_list, param1.value()) : br.pmask[1];
        cfg.param1_name = param1.has_value() ? param1.value() : param_name_from_index(params_list, cfg.param1_idx);
        cfg.param2_name = param2.value();
        cfg.param2_idx = resolve_param_index(params_list, cfg.param2_name);
        parent_branch = br.name;
        parent_index = idx;
        h5_in.close();

        solver.initFromSteadyArchive(h5_path, br.group_path, idx, cfg, model);
        if (!solver.polishAtFixedParam2(cfg.solve_tol, cfg.max_iter)) {
            if (!quiet) {
                fmt::println(COLOR_YELLOW "[Warning]: Initial point polish at fixed {}={} did not reach tolerance {:.2e}; proceeding with current iterate." COLOR_RESET, cfg.param2_name, solver.currentParam2(), cfg.solve_tol);
            }
        }
        if (!solver.computeTangent(false)) {
            throw std::runtime_error("Failed to compute initial tangent for two-parameter continuation.");
        }

        out_path = fmt::format("{}/{}-{}-{}-{}-{}-{}.h5", prefix, model_name, parameter_set, TWIST::Bifurcation::bif_curve_type_name(cfg.type), cfg.param1_name, cfg.param2_name, tag);
        branch_name = branch_name_opt.has_value() ? branch_name_opt.value() : fmt::format("{}_{}_from_{}", TWIST::Bifurcation::bif_curve_type_name(cfg.type), cfg.param2_name, idx);
    }

    if (forward && backward && resume.empty()) {
        // Bidirectional: run forward into branch_name, then re-init and run backward into branch_name_bwd
        const int nf = solver.runContinuation(out_path, branch_name, parent_branch, parent_index, source_file, nullptr, false);
        TWIST::Bifurcation::TwoParamBifSolver bwd_solver;
        H5::H5File h5_in(from_data[0], H5F_ACC_RDONLY);
        TWIST::BranchInfo br;
        int dummy_idx = parent_index;
        TWIST::resolve_branch_and_index(h5_in, from_data, true, parent_index, br, dummy_idx);
        h5_in.close();
        bwd_solver.initFromSteadyArchive(from_data[0], br.group_path, parent_index, cfg, model);
        bwd_solver.polishAtFixedParam2(cfg.solve_tol, cfg.max_iter);
        bwd_solver.computeTangent(false);
        bwd_solver.flipTangentDirection();
        const int nb = bwd_solver.runContinuation(out_path, branch_name + "_bwd", parent_branch, parent_index, source_file, nullptr, false);
        if (!quiet) {
            fmt::println(COLOR_GREEN "Saved {} forward + {} backward points to '{}'." COLOR_RESET, nf, nb, out_path);
        }
    }
    else {
        if (backward && !forward && resume.empty()) {
            solver.flipTangentDirection();
        }
        const int n = solver.runContinuation(out_path, branch_name, parent_branch, parent_index, source_file, nullptr, append_existing);
        if (!quiet) {
            fmt::println(COLOR_GREEN "Saved {} points to '{}'." COLOR_RESET, n, out_path);
        }
    }

    return 0;
}

void TwoParamArgs::welcome()
{
    fmt::println("Continue codimension-1 bifurcation points (fold, hopf, pd, bp) in two parameters");
}
