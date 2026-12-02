#include "cli/cli_pulse.h"

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/colors.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "libloader.h"
#include "preprocess/radau_ivp_init.h"
#include "pulse/pulse_collocator.h"
#include "python/plotting.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <omp.h>
#include <stdexcept>

namespace
{
    std::vector<double> load_transformed_ode_rest_state(const simdjson::dom::element &doc)
    {
        auto system = entry_to_map("system", doc);
        auto transforms = load_transforms(doc);
        std::vector<double> rest_ode = entry_to_list<double>("rest_state", doc, false);
        const size_t n_ode = system.size();
        if (rest_ode.size() != n_ode) {
            throw std::runtime_error(fmt::format("number of states in 'rest_state' ({}) does not match number of states in 'system' ({})", rest_ode.size(), n_ode));
        }

        std::vector<std::string> state_vars;
        state_vars.reserve(n_ode);
        for (const auto &[key, _] : system) {
            state_vars.emplace_back(key);
        }
        for (const auto &[var_name, shift_and_scale] : transforms) {
            const auto [shift, scale] = shift_and_scale;
            auto where = std::find(state_vars.begin(), state_vars.end(), var_name);
            if (where == state_vars.end()) {
                continue;
            }
            const size_t idx = (size_t)(where - state_vars.begin());
            rest_ode[idx] = (rest_ode[idx] + shift) / scale;
        }
        return rest_ode;
    }

    std::vector<double> expand_ode_state_to_twave(
        const std::vector<double> &rest_ode,
        const diffusion_t &diffusion,
        const size_t node_twave)
    {
        std::vector<double> yhat(node_twave, 0.0);
        const size_t n_ode = rest_ode.size();
        size_t dst = 0;
        for (size_t i = 0; i < n_ode; i++) {
            yhat[dst++] = rest_ode[i];
            for (const auto &[diff_loc, _] : diffusion) {
                if ((size_t)diff_loc == i) {
                    yhat[dst++] = 0.0;
                    break;
                }
            }
        }
        return yhat;
    }

    std::vector<double> extract_ode_state_from_twave(
        const std::vector<double> &twave_state,
        const diffusion_t &diffusion,
        const size_t n_ode)
    {
        std::vector<double> ode_state(n_ode, 0.0);
        size_t src = 0;
        for (size_t i = 0; i < n_ode; i++) {
            ode_state[i] = twave_state[src++];
            for (const auto &[diff_loc, _] : diffusion) {
                if ((size_t)diff_loc == i) {
                    src++;
                    break;
                }
            }
        }
        return ode_state;
    }

    TWIST::RadauIVPConfig build_radau_cfg(const PulseArgs &args, const PulseInitMethod method)
    {
        TWIST::RadauIVPConfig cfg;
        cfg.st = (method == PulseInitMethod::RADAU_DG1) ? 2 : ((method == PulseInitMethod::RADAU_DG3) ? 4 : 3);
        cfg.ncol = args.init_ncol;
        cfg.min_nodes = args.init_min_nodes;
        cfg.max_nodes = args.init_max_nodes;
        cfg.geps = args.init_geps;
        cfg.steady_tol = args.init_steady_tol;
        cfg.rtol = args.init_rtol;
        cfg.atol = args.init_atol;
        cfg.max_time = args.init_max_time;
        cfg.max_steps = args.init_max_steps;
        cfg.init_speed = args.init_speed;
        cfg.allow_adapt = !args.init_no_adapt;
        cfg.center_wave = false;
        cfg.verbose = args.verbose;
        cfg.quiet = args.quiet;
        return cfg;
    }

    int resolve_pulse_parameter_index(const std::vector<std::string> &params, const std::string &param_name)
    {
        if ((param_name == "sps") || (param_name == "spatial_period_scale")) {
            return (int)params.size() + 1;
        }
#if TEST_WAVE_NUMBER_PARAM
        if (param_name == "wave_number") {
            return (int)params.size() + 2;
        }
#endif
        auto loc = std::find(params.begin(), params.end(), param_name);
        if (loc == params.end()) {
            throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", param_name));
        }
        return 1 + (int)(loc - params.begin());
    }
} // namespace

int PulseArgs::run()
{
    if (nthreads) {
        if (nthreads.value() <= 0) {
            throw std::runtime_error("number of threads must be positive");
        }
        omp_set_num_threads(nthreads.value());
    }

    if (!std::filesystem::exists(model)) {
        throw std::runtime_error(fmt::format("file {} does not exist", model));
    }

    if (!solve_only) {
        if (!parameter.has_value()) {
            fmt::println(COLOR_RED "Error: -p/--parameter is required unless --solve-only is set" COLOR_RESET);
            return 1;
        }
        if (!parmin.has_value() || !parmax.has_value()) {
            fmt::println(COLOR_RED "Error: --parmin and --parmax are required unless --solve-only is set" COLOR_RESET);
            return 1;
        }
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    verified_json_load(model, doc, parser);
    const std::string name{ get_json_string(doc, "name") };
    const auto params = entry_to_list<std::string>("params", doc, false);
    const auto diffusion = load_diffusion(doc);
    const auto system = entry_to_map("system", doc);
    const size_t n_ode = system.size();
    const size_t node_twave = n_ode + diffusion.size();

    int parnum = -1;
    if (parameter.has_value()) {
        parnum = resolve_pulse_parameter_index(params, parameter.value());
    }

    const int sps_idx = (int)params.size() + 1;
    const bool use_free_length = (!fixed_length) && (parnum != sps_idx);
    if ((!fixed_length) && (parnum == sps_idx) && !quiet) {
        fmt::println(COLOR_YELLOW "Note: continuing in '{}' automatically selects fixed-L projection mode" COLOR_RESET, parameter.value());
    }

    const double eps0_req = eps0.has_value() ? eps0.value() : (eps.has_value() ? eps.value() : 0.0);
    const double eps1_req = eps1.has_value() ? eps1.value() : (eps.has_value() ? eps.value() : 0.0);

    if (time_ode.has_value() && time_ode.value() <= 0.0) {
        throw std::runtime_error("--time-ode must be positive");
    }
    if (init_domain_length.has_value() && init_domain_length.value() <= 0.0) {
        throw std::runtime_error("--init-domain-length must be positive");
    }

    const PulseInitMethod effective_init_method = init_method.has_value()
        ? init_method.value()
        : (from_data.empty() ? PulseInitMethod::RADAU_DG2 : PulseInitMethod::DIRECT);

    std::vector<double> yhat_init;
    bool use_endpoint_avg = rest_from_endpoints;
    if (!rest_state.empty()) {
        if (rest_state.size() == node_twave) {
            yhat_init = rest_state;
        }
        else if (rest_state.size() == n_ode) {
            yhat_init = expand_ode_state_to_twave(rest_state, diffusion, node_twave);
        }
        else {
            throw std::runtime_error(fmt::format("--rest-state length ({}) must be {} (ODE) or {} (traveling-wave)", rest_state.size(), n_ode, node_twave));
        }
        use_endpoint_avg = false;
    }
    else if (!use_endpoint_avg) {
        yhat_init = expand_ode_state_to_twave(load_transformed_ode_rest_state(doc), diffusion, node_twave);
    }

    TWIST::PulseCollocator pulse;
    bool from_periodic_source = true;
    if (from_data.empty()) {
        void *lib = nullptr;
        const size_t use_ncol = ncol.has_value() ? (size_t)ncol.value() : 10;
        if (effective_init_method == PulseInitMethod::DIRECT) {
            TWIST::Collocator col = load_collocator_from_spec_and_init(use_ncol, model, parameter_set, &lib);
            fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
            fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
            if (use_endpoint_avg) {
                yhat_init.resize(node_twave);
                const double *y0 = col.y();
                const double *yn = &col.y()[col.NUnknowns() - node_twave];
                for (size_t i = 0; i < node_twave; i++) {
                    yhat_init[i] = 0.5 * (y0[i] + yn[i]);
                }
            }
            pulse = TWIST::PulseCollocator(col, fpjac, fhess_vec, yhat_init.data(), use_free_length, eps0_req, eps1_req, !no_center);
            pulse.setLibHandle(lib);
            col.clearLibHandle();
        }
        else {
            auto [name_loaded, func, fjac, pjac, node_loaded, p, diffusion_loaded, L_spec, lib_handle] = load_base_twave_data_from_spec(model, parameter_set);
            lib = lib_handle;
            fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
            fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
            const double L_use = init_domain_length.has_value() ? init_domain_length.value() : L_spec;
            const double *yhat_ptr = use_endpoint_avg ? nullptr : yhat_init.data();
            const TWIST::RadauIVPConfig radau_cfg = build_radau_cfg(*this, effective_init_method);

            if (time_ode.has_value()) {
                func_t func_ode = (func_t)dlsym(lib, "func_ode");
                func_t fjac_ode = (func_t)dlsym(lib, "fjac_ode");
                const double tf_ode_val = time_ode.value();
                const double use_stim_time = std::isinf(stim_time) ? (0.1 * tf_ode_val) : stim_time;
                std::vector<double> rest_ode;
                if (!rest_state.empty()) {
                    rest_ode = (rest_state.size() == n_ode)
                        ? rest_state
                        : extract_ode_state_from_twave(rest_state, diffusion_loaded, n_ode);
                }
                else {
                    rest_ode = load_transformed_ode_rest_state(doc);
                }

                pulse = TWIST::PulseCollocator::initFromODEWithRadau(
                    use_ncol, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
                    n_ode, init_num_space, rest_ode.data(), tf_ode_val,
                    { use_stim_time, stim_dur, stim_amp },
                    diffusion_loaded, L_use, p.size(), p.data(), radau_cfg,
                    yhat_ptr, use_free_length, eps0_req, eps1_req, !no_center, init_refine_rest_state);
            }
            else {
                const std::string init_h5_path = fmt::format(".cache/models/init_data/{}-{}.h5", name_loaded, parameter_set);
                if (!std::filesystem::exists(init_h5_path)) {
                    dlclose(lib);
                    throw std::runtime_error(fmt::format("No --time-ode specified and cached initial data '{}' does not exist. Provide --time-ode <duration> or run `twist initialize` first.", init_h5_path));
                }
                double *t_init = nullptr;
                double *y_init = nullptr;
                size_t nnodes_init = 0;
                double wave_speed_init = 0.0;
                {
                    H5::H5File h5_file(init_h5_path, H5F_ACC_RDONLY);
                    H5::Group group = h5_file.openGroup("data");
                    deserialize(group, "nnodes", nnodes_init);
                    deserialize(group, "wave_speed", wave_speed_init);
                    deserialize(group, "t", t_init);
                    deserialize(group, "y", y_init);
                }
                pulse = TWIST::PulseCollocator::initFromNodalDAEWithRadau(
                    use_ncol, func, fjac, pjac, fpjac, fhess_vec,
                    node_loaded, nnodes_init, t_init, y_init, wave_speed_init,
                    diffusion_loaded, L_use, p.size(), p.data(), radau_cfg,
                    yhat_ptr, use_free_length, eps0_req, eps1_req, !no_center);
                free(t_init);
                free(y_init);
            }
            pulse.setLibHandle(lib);
        }
    }
    else {
        if (from_data.size() > 2) {
            puts("--from-data keyword must have the form '--from-data <path> [index]'");
            return 1;
        }
        verify_hdf5_file(from_data[0]);
        H5::H5File h5data(from_data[0], H5F_ACC_RDONLY);
        int ftype = TWIST::FileType::continuation;
        if (h5data.nameExists("meta_data/file_type")) {
            H5::Group mg = h5data.openGroup("meta_data");
            deserialize(mg, "file_type", ftype);
        }
        const int nsolutions = get_number_of_solutions(h5data);
        if (nsolutions <= 0) {
            throw std::runtime_error(fmt::format("no solutions found in '{}'", from_data[0]));
        }
        int solution_index = (from_data.size() == 2) ? atoi(from_data[1].c_str()) : -1;
        solution_index = ((solution_index % nsolutions) + nsolutions) % nsolutions;

        if (effective_init_method == PulseInitMethod::DIRECT) {
            if (ftype == TWIST::FileType::pulse_continuation) {
                from_periodic_source = false;
                TWIST::PulseCollocator loaded(h5data, solution_index);
                h5data.close();
                void *lib = loaded.getLibHandle();
                loaded.clearLibHandle();
                pulse = loaded;
                pulse.setLibHandle(lib);
                if (fixed_length) {
                    pulse.setFreeLength(false);
                }
                if ((eps0_req > 0.0) || (eps1_req > 0.0)) {
                    pulse.setEndpointDistances(
                        eps0_req > 0.0 ? eps0_req : pulse.targetEps0(),
                        eps1_req > 0.0 ? eps1_req : pulse.targetEps1());
                }
            }
            else {
                void *lib = nullptr;
                const size_t use_ncol = ncol.has_value() ? (size_t)ncol.value() : (size_t)(-1);
                TWIST::Collocator col = load_collocator_from_h5data_and_index(h5data, solution_index, use_ncol, &lib);
                h5data.close();
                fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
                fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
                if (use_endpoint_avg) {
                    yhat_init.resize(node_twave);
                    const double *y0 = col.y();
                    const double *yn = &col.y()[col.NUnknowns() - node_twave];
                    for (size_t i = 0; i < node_twave; i++) {
                        yhat_init[i] = 0.5 * (y0[i] + yn[i]);
                    }
                }
                pulse = TWIST::PulseCollocator(col, fpjac, fhess_vec, yhat_init.data(), use_free_length, eps0_req, eps1_req, !no_center);
                pulse.setLibHandle(lib);
                col.clearLibHandle();
            }
        }
        else {
            const TWIST::RadauIVPConfig radau_cfg = build_radau_cfg(*this, effective_init_method);
            const double L_override = init_domain_length.has_value() ? init_domain_length.value() : 0.0;
            const double *yhat_ptr = use_endpoint_avg ? nullptr : yhat_init.data();
            if (ftype == TWIST::FileType::pulse_continuation) {
                TWIST::PulseCollocator loaded(h5data, solution_index);
                h5data.close();
                void *lib = loaded.getLibHandle();
                loaded.clearLibHandle();
                const size_t use_ncol = ncol.has_value() ? (size_t)ncol.value() : loaded.getNStages();
                const bool use_free = fixed_length ? false : loaded.freeLength();
                const double req0 = (eps0_req > 0.0) ? eps0_req : loaded.targetEps0();
                const double req1 = (eps1_req > 0.0) ? eps1_req : loaded.targetEps1();
                pulse = TWIST::PulseCollocator::initFromCollocatorWithRadau(
                    use_ncol, loaded, loaded.fpjac(), loaded.fhessVec(),
                    L_override, radau_cfg, yhat_ptr, use_free, req0, req1, !no_center);
                pulse.setLibHandle(lib);
            }
            else {
                TWIST::Collocator loaded(h5data, solution_index);
                h5data.close();
                void *lib = loaded.getLibHandle();
                loaded.clearLibHandle();
                fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
                fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
                const size_t use_ncol = ncol.has_value() ? (size_t)ncol.value() : loaded.getNStages();
                pulse = TWIST::PulseCollocator::initFromCollocatorWithRadau(
                    use_ncol, loaded, fpjac, fhess_vec,
                    L_override, radau_cfg, yhat_ptr, use_free_length, eps0_req, eps1_req, !no_center);
                pulse.setLibHandle(lib);
            }
        }
    }

    if (use_free_length) {
        if ((eps0_req > 0.0) || (eps1_req > 0.0)) {
            const double t0 = (eps0_req > 0.0) ? eps0_req : pulse.targetEps0();
            const double t1 = (eps1_req > 0.0) ? eps1_req : pulse.targetEps1();
            if (!pulse.prepareFreeLengthTarget(t0, t1, solve_tol, solve_min_damp, solve_max_iter, !quiet)) {
                fmt::println(COLOR_RED "Error: failed to reach target endpoint distance eps=({:.3e}, {:.3e})" COLOR_RESET, t0, t1);
                return 1;
            }
        }
        else if (from_periodic_source) {
            // Refine in Fixed-L first so periodic tails lock onto E^u(yhat) and E^s(yhat) before Free-L adaptation.
            pulse.setFreeLength(false);
            const bool fixed_failed = pulse.solveWithAdaptation(0, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, false);
            if (!fixed_failed) {
                double d0_settled = 0.0, d1_settled = 0.0;
                pulse.endpointDistances(d0_settled, d1_settled);
                const size_t npts = pulse.NUnknowns() / pulse.getNode();
                const size_t m_node = pulse.getNode();
                const double *y_ptr = pulse.y();
                const double *yhat_ptr = pulse.equilibrium();
                double peak_d2 = 0.0;
                for (size_t k = 0; k < npts; k++) {
                    double d2 = 0.0;
                    for (size_t j = 0; j < m_node; j++) {
                        const double diff_j = y_ptr[k * m_node + j] - yhat_ptr[j];
                        d2 += diff_j * diff_j;
                    }
                    peak_d2 = std::max(peak_d2, d2);
                }
                const double eps_floor = std::min(1e-6, 1e-3 * std::sqrt(peak_d2));
                if ((d0_settled < eps_floor) || (d1_settled < eps_floor)) {
                    const double t0 = std::max(d0_settled, eps_floor);
                    const double t1 = std::max(d1_settled, eps_floor);
                    pulse.setFreeLength(true);
                    if (parnum > 0) {
                        pulse.setContinuationParameter(parnum);
                    }
                    if (!pulse.prepareFreeLengthTarget(t0, t1, solve_tol, solve_min_damp, solve_max_iter, !quiet)) {
                        fmt::println(COLOR_RED "Error: failed to condition Free-L endpoint distance eps=({:.3e}, {:.3e})" COLOR_RESET, t0, t1);
                        return 1;
                    }
                }
                else {
                    pulse.setEndpointDistances(d0_settled, d1_settled);
                    pulse.setFreeLength(true);
                    if (parnum > 0) {
                        pulse.setContinuationParameter(parnum);
                    }
                }
            }
            else {
                pulse.setFreeLength(true);
                if (parnum > 0) {
                    pulse.setContinuationParameter(parnum);
                }
            }
        }
    }

    const bool failed = pulse.solveWithAdaptation(solve_nadapt, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, !quiet);
    if (failed) {
        fmt::println(COLOR_RED "Error: initial traveling pulse solve failed to converge" COLOR_RESET);
        return 1;
    }

    double d0 = 0.0, d1 = 0.0;
    pulse.endpointDistances(d0, d1);
    if (!quiet) {
        fmt::println(
            COLOR_CYAN "Pulse converged: c={:.6e}, L={:.6e}, eps=({:.3e}, {:.3e}), ns={}, nu={}, nodes={}, unknowns={}" COLOR_RESET,
            pulse.waveSpeed(),
            pulse.spatialPeriod(),
            d0,
            d1,
            pulse.stableDim(),
            pulse.unstableDim(),
            pulse.getNNodes(),
            pulse.NUnknowns());
    }

    if (solve_only) {
        if (plot) {
            std::vector<double> tc = pulse.plottablePoints();
            std::vector<double> td;
            double *yd = nullptr;
            if (plot_dense) {
                td = linspace(0.0, 1.0, 10000);
                yd = (double *)malloc(10000 * pulse.getNode() * sizeof(double));
                pulse.denseOutput(td.data(), td.size(), yd);
            }
            std::vector<std::string> var_names;
            int idx = 0;
            for (const auto &[vname, _] : system) {
                var_names.emplace_back(vname);
                for (const auto &[loc, __] : diffusion) {
                    if (loc == idx) {
                        var_names.emplace_back(fmt::format(R"(\$\\frac{{\\partial}}{{\\partial\\xi}}\${})", vname));
                        break;
                    }
                }
                idx++;
            }
            solve_plot(true, plot_dense, false, (int)pulse.NUnknowns(), (int)pulse.getNode(), (int)pulse.getNStages(), (int)pulse.getNNodes(), pulse.t(), tc.data(), pulse.y(), td.data(), yd, {}, {}, {}, var_names);
            if (yd != nullptr) {
                free(yd);
            }
        }
        return 0;
    }

    const double ds_signed = std::abs(ds) * (backward ? -1.0 : 1.0);
    TWIST::ContinuationBounds bounds{ ds_signed, dsmin, dsmax, parmin.value(), parmax.value(), solve_geps, solve_min_nodes, solve_max_nodes, 1 };
    TWIST::pulse_continuation_work_loop(pulse, parnum, bounds, max_steps, name, parameter_set, parameter.value(), tag, prefix, true, verbose);
    return 0;
}

void PulseArgs::welcome()
{
    fmt::println("Compute and continue traveling pulses using projection boundary conditions");
}

#endif
