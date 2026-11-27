#include "cli/cli_local_continuation.h"
#include "local/local_equilibrium.h"
#include "local/local_hdf5.h"
#include "local/local_limit_cycle.h"
#include "local/local_system.h"
#include "python/plotting.h"
#include "shared.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fmt/core.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    bool has_h5_extension(const std::string &path)
    {
        std::string lower = path;
        for (char &ch : lower) {
            ch = (char)std::tolower((unsigned char)ch);
        }
        return (lower.size() >= 3 && lower.compare(lower.size() - 3, 3, ".h5") == 0) ||
               (lower.size() >= 5 && lower.compare(lower.size() - 5, 5, ".hdf5") == 0);
    }

    int find_param_index(const TWIST::Local::LocalODESystem &sys, const std::string &name)
    {
        for (size_t i = 0; i < sys.m_param_names.size(); i++) {
            if (sys.m_param_names[i] == name) {
                return (int)i;
            }
        }
        return -1;
    }

    void parse_branch_selector(const std::string &selector, std::string &out_branch, int &out_idx, bool &out_has_idx)
    {
        const size_t colon = selector.find(':');
        if (colon == std::string::npos) {
            out_branch = selector;
            out_idx = -1;
            out_has_idx = false;
            return;
        }
        out_branch = selector.substr(0, colon);
        out_idx = std::stoi(selector.substr(colon + 1));
        out_has_idx = true;
    }

    std::string build_default_output_path(
        const TWIST::Local::LocalODESystem &sys,
        const std::string &prefix,
        const std::string &tag)
    {
        std::filesystem::path dir = prefix.empty() ? std::filesystem::path(".cache/local_continuation") : std::filesystem::path(prefix);
        std::string stem = sys.m_name + "-" + sys.m_parameter_set + "-" + sys.m_parameter_name;
        if (!tag.empty()) {
            stem += "-" + tag;
        }
        stem += ".h5";
        return (dir / stem).string();
    }

    int launch_visualizer(const std::string &h5_path, const std::optional<std::string> &save_path)
    {
        const std::string_view script = python::local_visualize::get_script();
        if (script.empty()) {
            fmt::println(stderr, COLOR_RED "ERROR: Embedded local-continuation visualizer script is not available." COLOR_RESET);
            return 1;
        }
        std::vector<std::string> args;
        args.push_back(h5_path);
        if (save_path.has_value() && !save_path->empty()) {
            args.push_back("--save");
            args.push_back(*save_path);
        }
        return run_python_script(script, args);
    }

    struct BranchTask
    {
        int depth = 0;
        bool is_lc = false;
        std::string src_branch_name;
        int src_pt_idx = -1;
        TWIST::Local::LocalBifType bif_type = TWIST::Local::LocalBifType::regular;
    };
} // namespace

void LocalContinuationArgs::welcome()
{
    fmt::println("TWIST: Local ODE & Limit-Cycle Continuation");
}

int LocalContinuationArgs::run()
{
    try {
        // Archive mode: inspect or plot an existing .h5 file directly
        if (has_h5_extension(target)) {
            if (!std::filesystem::exists(target)) {
                fmt::println(stderr, COLOR_RED "ERROR: Archive file '{}' does not exist." COLOR_RESET, target);
                return 1;
            }
            if (info) {
                TWIST::Local::LocalHDF5Archive::printSummary(target);
                if (!plot && !save_fig.has_value()) {
                    return 0;
                }
            }
            if (plot || save_fig.has_value() || (!from_sim && from_data.empty() && parameter.empty())) {
                if (!info && !plot && !save_fig.has_value()) {
                    TWIST::Local::LocalHDF5Archive::printSummary(target);
                }
                return launch_visualizer(target, save_fig);
            }
        }

        // Determine coordinate mode
        TWIST::Local::LocalMode mode = TWIST::Local::LocalMode::ode;
        double c_wave = 0.0;
        if (twave_coords) {
            if (!wave_speed.has_value()) {
                fmt::println(stderr, COLOR_RED "ERROR: --twave-coords requires --wave-speed <value>." COLOR_RESET);
                return 1;
            }
            if (std::abs(*wave_speed) < 1e-12) {
                fmt::println(stderr, COLOR_RED "ERROR: --wave-speed cannot be zero for --twave-coords." COLOR_RESET);
                return 1;
            }
            mode = TWIST::Local::LocalMode::twave;
            c_wave = *wave_speed;
        }
        else if (wave_speed.has_value()) {
            mode = TWIST::Local::LocalMode::twave;
            c_wave = *wave_speed;
        }

        // Resolve parameter name from CLI or --from-data archive metadata
        std::string cont_param = parameter;
        std::string from_h5_path;
        std::string from_branch;
        int from_idx = -1;
        bool has_from_idx = false;

        if (!from_data.empty()) {
            from_h5_path = from_data[0];
            if (from_data.size() >= 2) {
                parse_branch_selector(from_data[1], from_branch, from_idx, has_from_idx);
            }
            if (cont_param.empty()) {
                const auto meta = TWIST::Local::LocalHDF5Archive::readMetadata(from_h5_path);
                cont_param = meta.parameter_name;
            }
        }

        if (cont_param.empty()) {
            fmt::println(stderr, COLOR_RED "ERROR: Missing continuation parameter (-p / --parameter <name>)." COLOR_RESET);
            return 1;
        }

        // Load compiled model & symbols (strict check: fails cleanly if pjac_ode is missing)
        TWIST::Local::LocalODESystem sys;
        sys.loadFromSpec(target, cont_param, parameter_set, mode, c_wave);

        // Apply --init-state override
        if (!init_state.empty()) {
            if ((ptrdiff_t)init_state.size() != sys.m_nsys) {
                fmt::println(stderr, COLOR_RED "ERROR: --init-state expected {} values for model '{}', got {}." COLOR_RESET,
                    sys.m_nsys, sys.m_name, init_state.size());
                return 1;
            }
            sys.overrideInitialState(init_state.data(), (ptrdiff_t)init_state.size());
        }

        // Apply --set name=val overrides
        for (const std::string &kv : param_overrides) {
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
                fmt::println(stderr, COLOR_RED "ERROR: Invalid --set '{}'; expected name=value." COLOR_RESET, kv);
                return 1;
            }
            const std::string pname = kv.substr(0, eq);
            const double pval = std::stod(kv.substr(eq + 1));
            const int pidx = find_param_index(sys, pname);
            if (pidx < 0) {
                fmt::println(stderr, COLOR_RED "ERROR: Unknown parameter '{}' in --set." COLOR_RESET, pname);
                return 1;
            }
            sys.overrideParameterValue(pidx, pval);
        }

        // Populate configuration
        TWIST::Local::LocalContinuationConfig cfg;
        if (!forward && !backward) {
            cfg.forward = true;
            cfg.backward = true;
        }
        else {
            cfg.forward = forward;
            cfg.backward = backward;
        }

        const double p0 = sys.m_p_init[sys.m_pindex];
        const double span_fallback = 50.0 * std::max(1.0, std::abs(p0));
        cfg.parmin = parmin.has_value() ? *parmin : (p0 - span_fallback);
        cfg.parmax = parmax.has_value() ? *parmax : (p0 + span_fallback);
        if (cfg.parmin >= cfg.parmax) {
            fmt::println(stderr, COLOR_RED "ERROR: --parmin ({}) must be strictly less than --parmax ({})." COLOR_RESET, cfg.parmin, cfg.parmax);
            return 1;
        }

        cfg.ds = ds;
        cfg.dsmin = dsmin;
        cfg.dsmax = dsmax;
        cfg.max_steps = max_steps;
        cfg.newton_tol = newton_tol;
        cfg.max_newton_iter = max_newton_iter;
        cfg.refine_init = !no_refine_init;
        cfg.verbose = verbose;

        cfg.ncol = ncol;
        cfg.nnodes = nnodes;
        cfg.min_nodes = min_nodes;
        cfg.max_nodes = max_nodes;
        cfg.geps = geps;
        cfg.allow_adapt = !no_adapt;
        cfg.hopf_amp = hopf_amp;
        cfg.max_period = max_period;
        cfg.min_period = min_period;
        cfg.compute_floquet = !no_floquet;

        cfg.follow_hopf = auto_follow || follow_hopf || (limit_cycle && !from_sim);
        cfg.follow_pd = auto_follow || follow_pd;
        cfg.follow_bp = auto_follow || follow_bp;
        cfg.max_depth = max_depth;

        const bool show_progress = !quiet;
        if (show_progress) {
            fmt::println("Model: {} ({})  dim={}  mode={}  param={} (init={:.6g}, range=[{:.6g}, {:.6g}])",
                sys.m_name, sys.m_parameter_set, sys.m_nsys,
                (mode == TWIST::Local::LocalMode::twave ? "twave" : "ode"),
                sys.m_parameter_name, p0, cfg.parmin, cfg.parmax);
        }

        std::vector<TWIST::Local::EquilibriumBranch> eq_branches;
        std::vector<TWIST::Local::LimitCycleBranch> lc_branches;
        std::deque<BranchTask> task_queue;

        auto enqueue_from_eq_branch = [&](const TWIST::Local::EquilibriumBranch &br, const int depth) {
            for (ptrdiff_t i = 0; i < br.count; i++) {
                const auto st = br.pts[i].stype;
                if (st == TWIST::Local::LocalBifType::hopf && cfg.follow_hopf && br.pts[i].omega > 1e-12) {
                    task_queue.push_back({ depth + 1, false, br.name, (int)i, st });
                }
                else if (st == TWIST::Local::LocalBifType::branchPoint && cfg.follow_bp && depth < cfg.max_depth) {
                    task_queue.push_back({ depth + 1, false, br.name, (int)i, st });
                }
            }
        };

        auto enqueue_from_lc_branch = [&](const TWIST::Local::LimitCycleBranch &br, const int depth) {
            if (!cfg.follow_pd || depth >= cfg.max_depth) {
                return;
            }
            for (ptrdiff_t i = 0; i < br.count; i++) {
                if (br.pts[i].stype == TWIST::Local::LocalBifType::periodDoubling && br.pts[i].has_pd_info) {
                    task_queue.push_back({ depth + 1, true, br.name, (int)i, br.pts[i].stype });
                }
            }
        };

        TWIST::Local::EquilibriumContinuer eq_solver;
        eq_solver.init(sys);

        TWIST::Local::LimitCycleContinuer lc_solver;
        if (sys.m_nsys >= 2) {
            lc_solver.init(sys, cfg.ncol);
        }

        // Initial branch startup
        if (from_sim) {
            if (sys.m_nsys < 2) {
                fmt::println(stderr, COLOR_RED "ERROR: --from-sim limit-cycle continuation requires nsys >= 2." COLOR_RESET);
                return 1;
            }
            if (show_progress) {
                fmt::println("\n[lc_0] Integrating ODE for periodic orbit (transient={}, sample={})...", transient_time, sim_time);
            }
            if (!lc_solver.initFromSimulation(cfg, sim_time, transient_time, sys.m_y_init)) {
                fmt::println(stderr, COLOR_RED "ERROR: --from-sim could not extract a periodic orbit (system may have converged to steady state or diverged)." COLOR_RESET);
                return 1;
            }
            TWIST::Local::LimitCycleBranch lc0;
            lc0.name = "lc_0";
            if (!cfg.forward && cfg.backward) {
                for (ptrdiff_t i = 0; i < lc_solver.m_npts_y + 2; i++) {
                    lc_solver.m_tangent[i] = -lc_solver.m_tangent[i];
                    lc_solver.m_tang_old[i] = lc_solver.m_tangent[i];
                }
            }
            lc_solver.continueBranch(cfg, lc0, (cfg.forward && cfg.backward), show_progress);
            enqueue_from_lc_branch(lc0, 0);
            lc_branches.push_back(std::move(lc0));
        }
        else if (!from_h5_path.empty()) {
            const auto meta = TWIST::Local::LocalHDF5Archive::readMetadata(from_h5_path);
            if (from_branch.empty()) {
                // Auto-pick first HB or PD bifurcation, else first branch
                const auto bifs = TWIST::Local::LocalHDF5Archive::listBifurcations(from_h5_path);
                for (const auto &b : bifs) {
                    if (b.stype == TWIST::Local::LocalBifType::hopf || b.stype == TWIST::Local::LocalBifType::periodDoubling) {
                        from_branch = b.branch_name;
                        from_idx = b.index;
                        has_from_idx = true;
                        break;
                    }
                }
                if (from_branch.empty()) {
                    if (!meta.lc_branch_names.empty()) {
                        from_branch = meta.lc_branch_names[0];
                    }
                    else if (!meta.eq_branch_names.empty()) {
                        from_branch = meta.eq_branch_names[0];
                    }
                }
            }

            const bool is_lc_src = std::find(meta.lc_branch_names.begin(), meta.lc_branch_names.end(), from_branch) != meta.lc_branch_names.end();
            const bool is_eq_src = std::find(meta.eq_branch_names.begin(), meta.eq_branch_names.end(), from_branch) != meta.eq_branch_names.end();
            if (!is_lc_src && !is_eq_src) {
                fmt::println(stderr, COLOR_RED "ERROR: Branch '{}' not found in '{}'." COLOR_RESET, from_branch, from_h5_path);
                return 1;
            }

            if (is_eq_src) {
                TWIST::Local::EquilibriumBranch src_br;
                TWIST::Local::LocalHDF5Archive::loadEquilibriumBranch(from_h5_path, from_branch, src_br);
                if (src_br.count == 0) {
                    fmt::println(stderr, COLOR_RED "ERROR: Equilibrium branch '{}' is empty." COLOR_RESET, from_branch);
                    return 1;
                }
                int idx = has_from_idx ? from_idx : 0;
                if (idx < 0) idx += (int)src_br.count;
                idx = std::max(0, std::min((int)src_br.count - 1, idx));
                const auto &pt = src_br.pts[idx];

                if (pt.stype == TWIST::Local::LocalBifType::hopf && pt.omega > 1e-12) {
                    if (show_progress) {
                        fmt::println("\n[lc_0] Switching to limit cycles from {}[{}] (HB at {}={:.6g})...",
                            from_branch, idx, sys.m_parameter_name, pt.p[sys.m_pindex]);
                    }
                    if (lc_solver.initFromHopf(pt, cfg)) {
                        TWIST::Local::LimitCycleBranch lc0;
                        lc0.name = "lc_0";
                        lc0.parent_branch = from_branch;
                        lc0.parent_index = idx;
                        lc_solver.continueBranch(cfg, lc0, false, show_progress);
                        enqueue_from_lc_branch(lc0, 0);
                        lc_branches.push_back(std::move(lc0));
                    }
                }
                else {
                    if (show_progress) {
                        fmt::println("\n[eq_0] Continuing equilibria from {}[{}] ({}={:.6g})...",
                            from_branch, idx, sys.m_parameter_name, pt.p[sys.m_pindex]);
                    }
                    TWIST::Local::EquilibriumBranch eq0;
                    eq0.name = "eq_0";
                    eq0.parent_branch = from_branch;
                    eq0.parent_index = idx;
                    eq_solver.run(pt, cfg, eq0, show_progress);
                    enqueue_from_eq_branch(eq0, 0);
                    eq_branches.push_back(std::move(eq0));
                }
            }
            else {
                TWIST::Local::LimitCycleBranch src_br;
                TWIST::Local::LocalHDF5Archive::loadLimitCycleBranch(from_h5_path, from_branch, src_br);
                if (src_br.count == 0) {
                    fmt::println(stderr, COLOR_RED "ERROR: Limit-cycle branch '{}' is empty." COLOR_RESET, from_branch);
                    return 1;
                }
                int idx = has_from_idx ? from_idx : ((int)src_br.count - 1);
                if (idx < 0) idx += (int)src_br.count;
                idx = std::max(0, std::min((int)src_br.count - 1, idx));
                const auto &pt = src_br.pts[idx];

                TWIST::Local::LimitCycleBranch lc0;
                lc0.name = "lc_0";
                lc0.parent_branch = from_branch;
                lc0.parent_index = idx;
                if (pt.stype == TWIST::Local::LocalBifType::periodDoubling && pt.has_pd_info) {
                    if (show_progress) {
                        fmt::println("\n[lc_0] Switching to 2T cycles from {}[{}] (PD at {}={:.6g})...",
                            from_branch, idx, sys.m_parameter_name, pt.p[sys.m_pindex]);
                    }
                    if (lc_solver.initFromPD(pt, cfg)) {
                        lc_solver.continueBranch(cfg, lc0, false, show_progress);
                        enqueue_from_lc_branch(lc0, 0);
                        lc_branches.push_back(std::move(lc0));
                    }
                }
                else {
                    if (show_progress) {
                        fmt::println("\n[lc_0] Continuing limit cycles from {}[{}] ({}={:.6g}, T={:.6g})...",
                            from_branch, idx, sys.m_parameter_name, pt.p[sys.m_pindex], pt.T);
                    }
                    if (lc_solver.initFromLimitCyclePoint(pt, cfg)) {
                        lc_solver.continueBranch(cfg, lc0, (cfg.forward && cfg.backward), show_progress);
                        enqueue_from_lc_branch(lc0, 0);
                        lc_branches.push_back(std::move(lc0));
                    }
                }
            }
        }
        else {
            // Default equilibrium continuation from initial state
            if (show_progress) {
                fmt::println("\n[eq_0] Continuing equilibria...");
            }
            TWIST::Local::EquilibriumBranch eq0;
            eq0.name = "eq_0";
            eq_solver.runFromStart(cfg, eq0, show_progress);
            enqueue_from_eq_branch(eq0, 0);
            eq_branches.push_back(std::move(eq0));
        }

        // BFS loop for branch switching at detected Hopf, PD, and BP points
        while (!task_queue.empty()) {
            const BranchTask task = task_queue.front();
            task_queue.pop_front();

            if (!task.is_lc) {
                const TWIST::Local::EquilibriumBranch *src = nullptr;
                for (const auto &b : eq_branches) {
                    if (b.name == task.src_branch_name) {
                        src = &b;
                        break;
                    }
                }
                if (src == nullptr || task.src_pt_idx < 0 || task.src_pt_idx >= (int)src->count) {
                    continue;
                }
                const auto &bif_pt = src->pts[task.src_pt_idx];

                if (task.bif_type == TWIST::Local::LocalBifType::hopf && sys.m_nsys >= 2) {
                    const std::string br_name = fmt::format("lc_{}", lc_branches.size());
                    if (show_progress) {
                        fmt::println(COLOR_CYAN "\n[{}] Hopf branch switch from {}[{}] ({}={:.6g}, T0={:.6g})..." COLOR_RESET,
                            br_name, task.src_branch_name, task.src_pt_idx,
                            sys.m_parameter_name, bif_pt.p[sys.m_pindex], (2.0 * M_PI) / bif_pt.omega);
                    }
                    if (lc_solver.initFromHopf(bif_pt, cfg)) {
                        TWIST::Local::LimitCycleBranch lc_br;
                        lc_br.name = br_name;
                        lc_br.parent_branch = task.src_branch_name;
                        lc_br.parent_index = task.src_pt_idx;
                        lc_solver.continueBranch(cfg, lc_br, false, show_progress);
                        enqueue_from_lc_branch(lc_br, task.depth);
                        lc_branches.push_back(std::move(lc_br));
                    }
                    else if (show_progress) {
                        fmt::println(COLOR_YELLOW "  WARNING: Could not initialize limit cycle from HB at {}={:.6g}" COLOR_RESET,
                            sys.m_parameter_name, bif_pt.p[sys.m_pindex]);
                    }
                }
                else if (task.bif_type == TWIST::Local::LocalBifType::branchPoint) {
                    const ptrdiff_t m1 = sys.m_nsys + 1;
                    std::vector<double> sec_tang((size_t)m1, 0.0);
                    if (eq_solver.computeBPBranchTangent(bif_pt, sec_tang.data())) {
                        // Guard against stepping slightly into an already-explored zero step
                        const std::string br_name = fmt::format("eq_{}", eq_branches.size());
                        if (show_progress) {
                            fmt::println(COLOR_CYAN "\n[{}] Branch Point switch from {}[{}] ({}={:.6g})..." COLOR_RESET,
                                br_name, task.src_branch_name, task.src_pt_idx,
                                sys.m_parameter_name, bif_pt.p[sys.m_pindex]);
                        }
                        TWIST::Local::EquilibriumPoint bp_seed = bif_pt;
                        memcpy(bp_seed.tangent, sec_tang.data(), (size_t)m1 * sizeof(double));
                        TWIST::Local::EquilibriumBranch eq_sec;
                        eq_sec.name = br_name;
                        eq_sec.parent_branch = task.src_branch_name;
                        eq_sec.parent_index = task.src_pt_idx;
                        eq_solver.run(bp_seed, cfg, eq_sec, show_progress);
                        if (eq_sec.count > 2) {
                            enqueue_from_eq_branch(eq_sec, task.depth);
                            eq_branches.push_back(std::move(eq_sec));
                        }
                    }
                }
            }
            else if (task.bif_type == TWIST::Local::LocalBifType::periodDoubling && sys.m_nsys >= 2) {
                const TWIST::Local::LimitCycleBranch *src = nullptr;
                for (const auto &b : lc_branches) {
                    if (b.name == task.src_branch_name) {
                        src = &b;
                        break;
                    }
                }
                if (src == nullptr || task.src_pt_idx < 0 || task.src_pt_idx >= (int)src->count) {
                    continue;
                }
                const auto &pd_pt = src->pts[task.src_pt_idx];
                const std::string br_name = fmt::format("lc_{}", lc_branches.size());
                if (show_progress) {
                    fmt::println(COLOR_CYAN "\n[{}] Period-doubling 2T switch from {}[{}] ({}={:.6g}, T0={:.6g})..." COLOR_RESET,
                        br_name, task.src_branch_name, task.src_pt_idx,
                        sys.m_parameter_name, pd_pt.p[sys.m_pindex], 2.0 * pd_pt.T);
                }
                if (lc_solver.initFromPD(pd_pt, cfg)) {
                    TWIST::Local::LimitCycleBranch lc_br;
                    lc_br.name = br_name;
                    lc_br.parent_branch = task.src_branch_name;
                    lc_br.parent_index = task.src_pt_idx;
                    lc_solver.continueBranch(cfg, lc_br, false, show_progress);
                    enqueue_from_lc_branch(lc_br, task.depth);
                    lc_branches.push_back(std::move(lc_br));
                }
            }
        }

        // Save self-contained HDF5 archive
        const std::string out_path = output.has_value() ? *output : build_default_output_path(sys, prefix, tag);
        const std::filesystem::path out_parent = std::filesystem::path(out_path).parent_path();
        if (!out_parent.empty()) {
            std::filesystem::create_directories(out_parent);
        }

        TWIST::Local::LocalHDF5Archive::write(
            out_path,
            sys,
            eq_branches.empty() ? nullptr : eq_branches.data(),
            (ptrdiff_t)eq_branches.size(),
            lc_branches.empty() ? nullptr : lc_branches.data(),
            (ptrdiff_t)lc_branches.size()
        );

        if (show_progress) {
            fmt::println("\nSaved local continuation archive -> {}", out_path);
            TWIST::Local::LocalHDF5Archive::printSummary(out_path);
        }

        if (plot || save_fig.has_value()) {
            return launch_visualizer(out_path, save_fig);
        }

        return 0;
    }
    catch (const std::exception &ex) {
        fmt::println(stderr, COLOR_RED "ERROR: {}" COLOR_RESET, ex.what());
        return 1;
    }
}
