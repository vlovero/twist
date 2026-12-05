#include "cli/cli_pulse.h"

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/colors.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "libloader.h"
#include "numpy_like.h"
#include "python/plotting.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace
{
    int resolve_pulse_parameter_index(const std::vector<std::string> &params, const std::string &param_name)
    {
        if ((param_name == "sps") || (param_name == "spatial_period_scale")) {
            return (int)params.size() + 1;
        }
#ifdef TEST_WAVE_NUMBER_PARAM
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

    void configure_loaded_pulse_mode(
        TWIST::PulseCollocator &pulse,
        const int parnum,
        const int sps_idx,
        const bool fixed_length,
        const bool use_free_length)
    {
        const bool target_free = (parnum == sps_idx) ? false : (fixed_length ? false : use_free_length);
        pulse.setFreeLength(target_free);
        if (parnum > 0) {
            pulse.setContinuationParameter(parnum);
        }
    }
} // namespace

namespace TWIST::PulseCLI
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

    std::vector<double> resolve_twave_yhat_init(
        const simdjson::dom::element &doc,
        const diffusion_t &diffusion,
        const size_t n_ode,
        const size_t node_twave,
        const std::vector<double> &rest_state,
        const bool rest_from_endpoints,
        bool &use_endpoint_avg)
    {
        use_endpoint_avg = rest_from_endpoints;
        if (!rest_state.empty()) {
            use_endpoint_avg = false;
            if (rest_state.size() == node_twave) {
                return rest_state;
            }
            if (rest_state.size() == n_ode) {
                return expand_ode_state_to_twave(rest_state, diffusion, node_twave);
            }
            throw std::runtime_error(fmt::format("--rest-state length ({}) must be {} (ODE) or {} (traveling-wave)", rest_state.size(), n_ode, node_twave));
        }
        if (!use_endpoint_avg) {
            return expand_ode_state_to_twave(load_transformed_ode_rest_state(doc), diffusion, node_twave);
        }
        return {};
    }

    void load_pulse_collocator_safely(const H5::H5File &h5data, const int solution_index, TWIST::PulseCollocator &dst)
    {
        TWIST::PulseCollocator loaded(h5data, solution_index);
        void *lib = loaded.getLibHandle();
        loaded.clearLibHandle();
        dst = loaded;
        dst.setLibHandle(lib);
    }

    void build_pulse_from_periodic_collocator(
        TWIST::Collocator &col,
        void *lib,
        const std::vector<double> &yhat_init,
        const bool use_endpoint_avg,
        const bool use_free_length,
        const double eps0_req,
        const double eps1_req,
        const bool center_tail,
        TWIST::PulseCollocator &dst)
    {
        if (lib == nullptr) {
            lib = col.getLibHandle();
            col.clearLibHandle();
        }
        fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
        fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");

        std::vector<double> yhat_local = yhat_init;
        const size_t node_twave = col.getNode();
        if (use_endpoint_avg || yhat_local.empty()) {
            yhat_local.resize(node_twave);
            const double *y0 = col.y();
            const double *yn = &col.y()[col.NUnknowns() - node_twave];
            for (size_t i = 0; i < node_twave; i++) {
                yhat_local[i] = 0.5 * (y0[i] + yn[i]);
            }
        }

        dst = TWIST::PulseCollocator(col, fpjac, fhess_vec, yhat_local.data(), use_free_length, eps0_req, eps1_req, center_tail);
        dst.setLibHandle(lib);
        col.clearLibHandle();
    }

    bool refine_and_report_pulse(
        TWIST::PulseCollocator &pulse,
        const bool use_free_length,
        const bool from_periodic_source,
        const double eps0_req,
        const double eps1_req,
        const int parnum,
        const int solve_nadapt,
        const double solve_geps,
        const int solve_min_nodes,
        const int solve_max_nodes,
        const double solve_tol,
        const double solve_min_damp,
        const int solve_max_iter,
        const bool quiet,
        const bool auto_select_eps,
        const double eps_rel,
        const bool skip_if_converged)
    {
        bool already_converged = false;
        if ((eps0_req > 0.0) || (eps1_req > 0.0)) {
            const double t0 = (eps0_req > 0.0) ? eps0_req : std::max(pulse.targetEps0(), 1e-6);
            const double t1 = (eps1_req > 0.0) ? eps1_req : std::max(pulse.targetEps1(), 1e-6);
            if (use_free_length) {
                if (!pulse.prepareFreeLengthTarget(t0, t1, solve_tol, solve_min_damp, solve_max_iter, !quiet)) {
                    fmt::println(COLOR_RED "Error: failed to reach target endpoint distance eps=({:.3e}, {:.3e})" COLOR_RESET, t0, t1);
                    return false;
                }
            }
            else {
                if (!pulse.continueSpsUntilEndpoints(eps0_req, eps1_req, solve_tol, solve_geps, solve_min_nodes, solve_max_nodes, solve_min_damp, solve_max_iter, !quiet)) {
                    fmt::println(COLOR_RED "Error: failed to reach target endpoint distance via sps continuation" COLOR_RESET);
                    return false;
                }
                if (parnum > 0) {
                    pulse.setContinuationParameter(parnum);
                }
            }
        }
        else if (auto_select_eps) {
            TWIST::PulseAutoInitConfig cfg;
            cfg.eps_rel = eps_rel;
            cfg.solve_tol = solve_tol;
            cfg.solve_geps = solve_geps;
            cfg.solve_min_nodes = solve_min_nodes;
            cfg.solve_max_nodes = solve_max_nodes;
            cfg.min_damp = solve_min_damp;
            cfg.max_iter = solve_max_iter;
            cfg.verbose = !quiet;
            if (!pulse.autoInitializePulse(cfg, use_free_length, parnum)) {
                fmt::println(COLOR_RED "Error: automatic traveling pulse initialization failed" COLOR_RESET);
                return false;
            }
        }
        else if (use_free_length && from_periodic_source) {
            pulse.warmupFreeLengthFromPeriodic(solve_tol, solve_min_damp, solve_max_iter, parnum, !quiet);
        }
        else if (skip_if_converged) {
            const size_t n_solve = pulse.freeLength() ? 2 : 1;
            const size_t N = pulse.NUnknowns() + n_solve;
            const double tol = (solve_tol > 0.0) ? solve_tol : ((double)N * std::numeric_limits<double>::epsilon());
            double *res_buf = (double *)calloc(N, sizeof(double));
            double *yp_buf = (double *)calloc(N, sizeof(double));
            pulse.evaluatePulseResidual(res_buf, yp_buf);
            const double rnorm = norm2(res_buf, N);
            free(res_buf);
            free(yp_buf);
            if (std::isfinite(rnorm) && (rnorm < tol)) {
                already_converged = true;
            }
        }

        if (!already_converged) {
            if (pulse.solveWithAdaptation(solve_nadapt, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, !quiet)) {
                fmt::println(COLOR_RED "Error: traveling pulse solve failed to converge" COLOR_RESET);
                return false;
            }
        }

        const TWIST::PulseTailMetrics tm = pulse.computeTailMetrics();
        if (!quiet) {
            fmt::println(
                COLOR_CYAN "Pulse converged: c={:.6e}, L={:.6e}, eps=({:.3e}, {:.3e}), eps/A=({:.2e}, {:.2e}), lin=({:.2e}, {:.2e}), ns={}, nu={}, nodes={}, unknowns={}" COLOR_RESET,
                pulse.waveSpeed(),
                pulse.spatialPeriod(),
                tm.d0,
                tm.d1,
                tm.rel_d0,
                tm.rel_d1,
                tm.lin_defect0,
                tm.lin_defect1,
                pulse.stableDim(),
                pulse.unstableDim(),
                pulse.getNNodes(),
                pulse.NUnknowns());
        }
        return true;
    }

    void plot_pulse_profile(
        TWIST::PulseCollocator &pulse,
        const simdjson::dom::element &doc,
        const diffusion_t &diffusion,
        const bool plot_wave,
        const bool plot_dense,
        const bool plot_spectrum,
        const std::vector<double> &alphar,
        const std::vector<double> &alphai,
        const std::vector<double> &beta,
        const std::vector<double> &ess_real,
        const std::vector<double> &ess_imag)
    {
        if (!(plot_wave || plot_spectrum)) {
            return;
        }
        std::vector<double> tc;
        std::vector<double> td;
        double *yd = nullptr;
        std::vector<std::string> var_names;
        if (plot_wave) {
            const auto system = entry_to_map("system", doc);
            tc = pulse.plottablePoints();
            if (plot_dense) {
                td = linspace(0.0, 1.0, 10000);
                yd = (double *)malloc(10000 * pulse.getNode() * sizeof(double));
                pulse.denseOutput(td.data(), td.size(), yd);
            }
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
        }
        solve_plot(plot_wave, plot_wave && plot_dense, plot_spectrum, (int)pulse.NUnknowns(), (int)pulse.getNode(), (int)pulse.getNStages(), (int)pulse.getNNodes(), pulse.t(), tc.data(), pulse.y(), td.data(), yd, alphar, alphai, beta, var_names, ess_real, ess_imag);
        if (yd != nullptr) {
            free(yd);
        }
    }
} // namespace TWIST::PulseCLI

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
    if (eps_rel <= 0.0) {
        throw std::runtime_error("--eps-rel must be positive");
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
    const size_t n_ode = entry_to_map("system", doc).size();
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

    bool use_endpoint_avg = false;
    const std::vector<double> yhat_init = TWIST::PulseCLI::resolve_twave_yhat_init(doc, diffusion, n_ode, node_twave, rest_state, rest_from_endpoints, use_endpoint_avg);

    TWIST::PulseCollocator pulse;
    bool from_periodic_source = false;
    bool mode_changed = false;

    if (from_data.empty()) {
        const std::string pulse_init_path = fmt::format(".cache/models/pulse_init/{}-{}.h5", name, parameter_set);
        if (!std::filesystem::exists(pulse_init_path)) {
            fmt::println(COLOR_RED "Error: initialized pulse '{}' does not exist. Run `twist initialize-pulse {}` first or pass --from-data." COLOR_RESET, pulse_init_path, model);
            return 1;
        }
        verify_hdf5_file(pulse_init_path);
        H5::H5File h5data(pulse_init_path, H5F_ACC_RDONLY);
        TWIST::PulseCLI::load_pulse_collocator_safely(h5data, 0, pulse);
        h5data.close();
        const bool loaded_free_length = pulse.freeLength();
        configure_loaded_pulse_mode(pulse, parnum, sps_idx, fixed_length, use_free_length);
        mode_changed = (pulse.freeLength() != loaded_free_length);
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

        if (ftype == TWIST::FileType::pulse_continuation) {
            TWIST::PulseCLI::load_pulse_collocator_safely(h5data, solution_index, pulse);
            h5data.close();
            const bool loaded_free_length = pulse.freeLength();
            configure_loaded_pulse_mode(pulse, parnum, sps_idx, fixed_length, use_free_length);
            mode_changed = (pulse.freeLength() != loaded_free_length);
        }
        else {
            void *lib = nullptr;
            const size_t use_ncol = ncol.has_value() ? (size_t)ncol.value() : (size_t)(-1);
            TWIST::Collocator col = load_collocator_from_h5data_and_index(h5data, solution_index, use_ncol, &lib);
            h5data.close();
            TWIST::PulseCLI::build_pulse_from_periodic_collocator(col, lib, yhat_init, use_endpoint_avg, use_free_length, eps0_req, eps1_req, !no_center, pulse);
            from_periodic_source = true;
        }
    }

    const bool auto_select_eps = from_periodic_source && (eps0_req <= 0.0) && (eps1_req <= 0.0);
    const bool skip_if_converged = (!from_periodic_source) && (eps0_req <= 0.0) && (eps1_req <= 0.0) && (!mode_changed) && (solve_geps == 1e-12) && (solve_nadapt == 2);
    if (!TWIST::PulseCLI::refine_and_report_pulse(pulse, use_free_length, from_periodic_source, eps0_req, eps1_req, parnum, solve_nadapt, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, quiet, auto_select_eps, eps_rel, skip_if_converged)) {
        return 1;
    }

    if (solve_only) {
        std::vector<double> alphar, alphai, beta;
        std::vector<double> ess_real, ess_imag;
        if (spectrum) {
            auto run_spectrum = [&]() {
                pulse.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            };
            if (quiet) {
                run_spectrum();
            }
            else {
                TWIST::time_code("spectrum", run_spectrum);
            }

            const size_t n_eigs = beta.size();
            const double thresh = (double)n_eigs * std::numeric_limits<double>::epsilon();
            double max_im = 0.0;
            for (size_t i = 0; i < n_eigs; i++) {
                if (std::abs(beta[i]) <= thresh) {
                    continue;
                }
                const double re = alphar[i] / beta[i];
                const double im = alphai[i] / beta[i];
                if (std::isfinite(re) && std::isfinite(im)) {
                    max_im = std::max(max_im, std::abs(im));
                }
            }
            max_im = std::clamp(max_im, 1.0, 200.0);
            const double k_max = std::min(200.0, std::max(5.0, 1.2 * max_im / std::max(std::abs(pulse.waveSpeed()), 1e-3)));
            pulse.essentialSpectrumCurve(ess_real, ess_imag, 400, k_max);
            if (!quiet && !ess_real.empty()) {
                double max_ess_re = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < ess_real.size(); i++) {
                    max_ess_re = std::max(max_ess_re, ess_real[i]);
                }
                fmt::println(COLOR_CYAN "Essential spectrum: max Re(lambda) = {:.6e} ({} points)" COLOR_RESET, max_ess_re, ess_real.size());
            }
        }
        if (plot || spectrum) {
            TWIST::PulseCLI::plot_pulse_profile(pulse, doc, diffusion, plot, plot && plot_dense, spectrum, alphar, alphai, beta, ess_real, ess_imag);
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
