#include "cli/cli_initialize_pulse.h"

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/cli_pulse.h"
#include "cli/colors.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "libloader.h"
#include "preprocess/radau_ivp_init.h"
#include "pulse/pulse_collocator.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <omp.h>
#include <stdexcept>

namespace
{
    TWIST::RadauIVPConfig build_radau_cfg(const InitializePulseArgs &args, const PulseInitMethod method)
    {
        TWIST::RadauIVPConfig cfg;
        cfg.st = (method == PulseInitMethod::RADAU_DG1) ? 2 : ((method == PulseInitMethod::RADAU_DG3) ? 4 : 3);
        cfg.ncol = args.ncol;
        cfg.min_nodes = args.min_nodes;
        cfg.max_nodes = args.max_nodes;
        cfg.geps = args.geps;
        cfg.steady_tol = args.steady_tol;
        cfg.rtol = args.rtol;
        cfg.atol = args.atol;
        cfg.max_time = args.max_time;
        cfg.max_steps = args.max_steps;
        cfg.init_speed = args.init_speed;
        cfg.allow_adapt = !args.no_adapt;
        cfg.center_wave = false;
        cfg.verbose = args.verbose;
        cfg.quiet = args.quiet;
        return cfg;
    }
} // namespace

int InitializePulseArgs::run()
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
    if (time_ode.has_value() && time_ode.value() <= 0.0) {
        throw std::runtime_error("--time-ode must be positive");
    }
    if (domain_length.has_value() && domain_length.value() <= 0.0) {
        throw std::runtime_error("--domain-length must be positive");
    }
    if (eps_rel <= 0.0) {
        throw std::runtime_error("--eps-rel must be positive");
    }

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    verified_json_load(model, doc, parser);
    const std::string name{ get_json_string(doc, "name") };
    const auto diffusion = load_diffusion(doc);
    const size_t n_ode = entry_to_map("system", doc).size();
    const size_t node_twave = n_ode + diffusion.size();

    const PulseInitMethod effective_method = method.has_value()
        ? method.value()
        : (from_data.empty() ? PulseInitMethod::RADAU_DG2 : PulseInitMethod::DIRECT);

    const bool use_free_length = !fixed_length;
    const double eps0_req = eps0.has_value() ? eps0.value() : (eps.has_value() ? eps.value() : 0.0);
    const double eps1_req = eps1.has_value() ? eps1.value() : (eps.has_value() ? eps.value() : 0.0);

    bool use_endpoint_avg = false;
    const std::vector<double> yhat_init = TWIST::PulseCLI::resolve_twave_yhat_init(doc, diffusion, n_ode, node_twave, rest_state, rest_from_endpoints, use_endpoint_avg);

    TWIST::PulseCollocator pulse;
    bool from_periodic_source = true;

    if (from_data.empty()) {
        const size_t use_ncol = pulse_ncol.has_value() ? (size_t)pulse_ncol.value() : 10;
        if (effective_method == PulseInitMethod::DIRECT) {
            void *lib = nullptr;
            TWIST::Collocator col = load_collocator_from_spec_and_init(use_ncol, model, parameter_set, &lib);
            TWIST::PulseCLI::build_pulse_from_periodic_collocator(col, lib, yhat_init, use_endpoint_avg, use_free_length, eps0_req, eps1_req, !no_center, pulse);
        }
        else {
            auto [name_loaded, func, fjac, pjac, node_loaded, p, diffusion_loaded, L_spec, lib] = load_base_twave_data_from_spec(model, parameter_set);
            fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
            fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
            if ((fpjac == nullptr) || (fhess_vec == nullptr)) {
                if (lib != nullptr) {
                    dlclose(lib);
                }
                throw std::runtime_error(fmt::format("Model library is missing 'fpjac' or 'fhess_vec'. Rebuild it with `twist build {}`.", model));
            }
            const double L_use = domain_length.has_value() ? domain_length.value() : L_spec;
            const double *yhat_ptr = use_endpoint_avg ? nullptr : yhat_init.data();
            const TWIST::RadauIVPConfig radau_cfg = build_radau_cfg(*this, effective_method);

            if (time_ode.has_value()) {
                func_t func_ode = (func_t)dlsym(lib, "func_ode");
                func_t fjac_ode = (func_t)dlsym(lib, "fjac_ode");
                const double tf_ode_val = time_ode.value();
                const double use_stim_time = std::isinf(stim_time) ? (0.1 * tf_ode_val) : stim_time;
                std::vector<double> rest_ode;
                if (!rest_state.empty()) {
                    rest_ode = (rest_state.size() == n_ode)
                        ? rest_state
                        : TWIST::PulseCLI::extract_ode_state_from_twave(rest_state, diffusion_loaded, n_ode);
                }
                else {
                    rest_ode = TWIST::PulseCLI::load_transformed_ode_rest_state(doc);
                }

                pulse = TWIST::PulseCollocator::initFromODEWithRadau(
                    use_ncol, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
                    n_ode, num_space, rest_ode.data(), tf_ode_val,
                    { use_stim_time, stim_dur, stim_amp },
                    diffusion_loaded, L_use, p.size(), p.data(), radau_cfg,
                    yhat_ptr, use_free_length, eps0_req, eps1_req, !no_center, refine_rest_state);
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

        if (effective_method == PulseInitMethod::DIRECT) {
            if (ftype == TWIST::FileType::pulse_continuation) {
                from_periodic_source = false;
                TWIST::PulseCLI::load_pulse_collocator_safely(h5data, solution_index, pulse);
                h5data.close();
                if (fixed_length) {
                    pulse.setFreeLength(false);
                }
            }
            else {
                void *lib = nullptr;
                const size_t use_ncol = pulse_ncol.has_value() ? (size_t)pulse_ncol.value() : (size_t)(-1);
                TWIST::Collocator col = load_collocator_from_h5data_and_index(h5data, solution_index, use_ncol, &lib);
                h5data.close();
                TWIST::PulseCLI::build_pulse_from_periodic_collocator(col, lib, yhat_init, use_endpoint_avg, use_free_length, eps0_req, eps1_req, !no_center, pulse);
            }
        }
        else {
            const TWIST::RadauIVPConfig radau_cfg = build_radau_cfg(*this, effective_method);
            const double L_override = domain_length.has_value() ? domain_length.value() : 0.0;
            const double *yhat_ptr = use_endpoint_avg ? nullptr : yhat_init.data();
            if (ftype == TWIST::FileType::pulse_continuation) {
                TWIST::PulseCollocator loaded;
                TWIST::PulseCLI::load_pulse_collocator_safely(h5data, solution_index, loaded);
                h5data.close();
                void *lib = loaded.getLibHandle();
                loaded.clearLibHandle();
                const size_t use_ncol = pulse_ncol.has_value() ? (size_t)pulse_ncol.value() : loaded.getNStages();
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
                if ((fpjac == nullptr) || (fhess_vec == nullptr)) {
                    if (lib != nullptr) {
                        dlclose(lib);
                    }
                    throw std::runtime_error(fmt::format("Model library is missing 'fpjac' or 'fhess_vec'. Rebuild it with `twist build {}`.", model));
                }
                const size_t use_ncol = pulse_ncol.has_value() ? (size_t)pulse_ncol.value() : loaded.getNStages();
                pulse = TWIST::PulseCollocator::initFromCollocatorWithRadau(
                    use_ncol, loaded, fpjac, fhess_vec,
                    L_override, radau_cfg, yhat_ptr, use_free_length, eps0_req, eps1_req, !no_center);
                pulse.setLibHandle(lib);
            }
        }
    }

    const bool auto_select_eps = from_periodic_source && (eps0_req <= 0.0) && (eps1_req <= 0.0);
    if (!TWIST::PulseCLI::refine_and_report_pulse(pulse, pulse.freeLength(), from_periodic_source, eps0_req, eps1_req, -1, solve_nadapt, solve_geps, solve_min_nodes, solve_max_nodes, solve_tol, solve_min_damp, solve_max_iter, quiet, auto_select_eps, eps_rel, false)) {
        return 1;
    }

    const std::string out_path = output.value_or(fmt::format(".cache/models/pulse_init/{}-{}.h5", name, parameter_set));
    pulse.serializePulseToFile(out_path, name);
    if (!quiet) {
        fmt::println(COLOR_GREEN "[initialize-pulse] Saved initial traveling pulse to '{}'" COLOR_RESET, out_path);
    }

    if (plot) {
        TWIST::PulseCLI::plot_pulse_profile(pulse, doc, diffusion, true, plot_dense);
    }
    return 0;
}

void InitializePulseArgs::welcome()
{
    fmt::println("Generate and refine an initial traveling pulse using projection boundary conditions");
}

#endif
