#include "cli/cli_simulate.h"
#include "collocator.h"
#include "libloader.h"
#include "preprocess/radau_dg_sim.h"
#include "python/plotting.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <omp.h>


int SimulateArgs::run()
{
    verify_hdf5_file(data);

    if (nthreads) {
        if (nthreads.value() <= 0) {
            throw std::runtime_error("number of threads must be positive");
        }
        omp_set_num_threads(nthreads.value());
    }

    H5::H5File h5_in(data, H5F_ACC_RDONLY);
    const TWIST::BranchInfo br = TWIST::resolve_branch(h5_in, branch);
    const int nsolutions = (int)br.nsolutions;
    if (nsolutions <= 0) {
        throw std::runtime_error(fmt::format("Branch '{}' in '{}' contains no solutions", br.name, data));
    }
    index = ((index % nsolutions) + nsolutions) % nsolutions;
    TWIST::Collocator collocator(h5_in, br.group_path, index);
    h5_in.close();
    const ptrdiff_t node = collocator.getNode();
    const TWIST::LibHandle &lib = collocator.getLibHandle();

    if (simulate_nloops < 0.0) {
        throw std::runtime_error("--nloops keyword must be non-negative");
    }

    const double wave_speed = collocator.waveSpeed();
    const double L = collocator.spatialPeriod();
    const double *p = collocator.p();
    auto diffusion = collocator.getDiffusion();
    std::filesystem::path save_path(simulate_save_path ? simulate_save_path.value() : ".cache/sim_res.h5");

    const size_t nx = simulate_nspace;
    const size_t nt = simulate_nsample;
    double sim_t_end = 0.0;
    if (simulate_time.has_value()) {
        if (simulate_time.value() <= 0.0) {
            throw std::runtime_error("--time must be strictly positive");
        }
        sim_t_end = simulate_time.value();
    }
    else if (std::abs(wave_speed) > 1e-12) {
        sim_t_end = simulate_nloops * (L / std::abs(wave_speed));
    }
    else {
        sim_t_end = simulate_nloops * L;
        fmt::println(COLOR_YELLOW "[Warning]: wave speed is ~0 (standing wave); simulating for t = {:.3e} (pass --time to override)." COLOR_RESET, sim_t_end);
    }
    if (TWIST::is_radau_dg_simulation_method(simulation_method) && collocator.isStandingWave() && (collocator.standingWaveContext().nalg > 0)) {
        throw std::runtime_error("RADAU_DG* simulation is not supported for partially diffusive standing waves (c = 0); use --method DIRK965 or IIF2.");
    }
    std::vector<double> x = linspace(0, 1, nx);
    std::vector<double> t = linspace(0, sim_t_end, nt);
    double *yeval = (double *)malloc(nx * node * nt * sizeof(double));
    double *ynov = nullptr;
    double *ywithv = nullptr;
    std::tuple<double *, double *, long, double> sim_result = { nullptr, nullptr, 0, wave_speed };

    if (TWIST::is_radau_dg_simulation_method(simulation_method)) {
        for (size_t i = 0; i < nx; i++) {
            x[i] *= L;
        }
        TWIST::RadauDGSimConfig cfg;
        cfg.st = TWIST::radau_dg_stages_for_simulation_method(simulation_method);
        cfg.atol = simulate_atol;
        cfg.rtol = simulate_rtol;
        cfg.geps = simulate_xeps;
        cfg.allow_adapt = simulate_adaptive_mesh;
        cfg.animate = simulate_animate;

        TWIST::RadauDGSimulator sim;
        sim.initFromCollocator(collocator, simulate_vscale, cfg);
        sim.run(t[nt - 1], nt, t.data(), nx, x.data(), yeval);
    }
    else {
        ptrdiff_t i, j, k;
        func_t func_ode = TWIST::load_symbol<func_t>(lib, "func_ode");
        func_t fjac_ode = TWIST::load_symbol<func_t>(lib, "fjac_ode");
        ynov = (double *)malloc(nx * (node - diffusion.size()) * sizeof(double));
        ywithv = (double *)malloc(node * sizeof(double));

        for (i = 0; i < (ptrdiff_t)nx; i++) {
            collocator.denseOutput(&x[i], 1, ywithv);
            x[i] *= L;

            for (j = 0, k = 0; j < (ptrdiff_t)node; j++, k++) {
                ynov[i * (node - diffusion.size()) + k] = ywithv[j];
                for (const auto &[loc, _] : diffusion) {
                    if (loc == k) {
                        j++;
                        break;
                    }
                }
            }
            ynov[i * (node - diffusion.size())] *= 1 + simulate_vscale;
        }

        switch (simulation_method) {
        case SimulationMethods::DIRK5:
            sim_result = rxdiff_simulate<TWIST::Simulation::Tables::DIRK5>(func_ode, fjac_ode, diffusion, nx, x.data(), node - diffusion.size(), ynov, p, t[nt - 1], simulate_xeps, simulate_atol, simulate_rtol, false, simulate_adaptive_mesh, nt, t.data(), nx, x.data(), yeval, simulate_animate);
            break;
        case SimulationMethods::DIRK865:
            sim_result = rxdiff_simulate<TWIST::Simulation::Tables::DIRK865>(func_ode, fjac_ode, diffusion, nx, x.data(), node - diffusion.size(), ynov, p, t[nt - 1], simulate_xeps, simulate_atol, simulate_rtol, false, simulate_adaptive_mesh, nt, t.data(), nx, x.data(), yeval, simulate_animate);
            break;
        case SimulationMethods::DIRK965:
            sim_result = rxdiff_simulate<TWIST::Simulation::Tables::DIRK965>(func_ode, fjac_ode, diffusion, nx, x.data(), node - diffusion.size(), ynov, p, t[nt - 1], simulate_xeps, simulate_atol, simulate_rtol, false, simulate_adaptive_mesh, nt, t.data(), nx, x.data(), yeval, simulate_animate);
            break;
        case SimulationMethods::DIRK1175:
            sim_result = rxdiff_simulate<TWIST::Simulation::Tables::DIRK1175>(func_ode, fjac_ode, diffusion, nx, x.data(), node - diffusion.size(), ynov, p, t[nt - 1], simulate_xeps, simulate_atol, simulate_rtol, false, simulate_adaptive_mesh, nt, t.data(), nx, x.data(), yeval, simulate_animate);
            break;
        case SimulationMethods::IIF2:
            sim_result = rxdiff_simulate_iif2(func_ode, fjac_ode, diffusion, nx, x.data(), node - diffusion.size(), ynov, p, t[nt - 1], -1, simulate_atol, simulate_rtol, false, nt, t.data(), nx, x.data(), yeval, simulate_animate);
            break;
        default:
            break;
        }
    }

    // make sure directories exist
    if (!save_path.parent_path().empty()) {
        std::filesystem::create_directories(save_path.parent_path());
    }

    {
        // local scope to ensure file is actually closed
        H5::H5File res_file(save_path.string(), H5F_ACC_TRUNC);
        H5::Group group = res_file.createGroup("meta_data");
        const std::string cmdline = get_program_argv();
        const std::string cwd = std::filesystem::current_path().string();
        // store simulation data
        serialize<double, 1>(res_file, "x", x.data(), { (hsize_t)x.size() });
        serialize<double, 1>(res_file, "t", t.data(), { (hsize_t)t.size() });
        serialize<double, 3>(res_file, "Y", yeval, { (hsize_t)t.size(), (hsize_t)x.size(), (hsize_t)(node - diffusion.size()) });

        // store meta data
        serialize<char, 1>(group, "cmdline", cmdline.data(), { cmdline.size() });
        serialize<char, 1>(group, "directory", cwd.data(), { cwd.size() });
        serialize<int>(group, "file_type", TWIST::FileType::simulation);
    }

    std::vector<std::string> args = { data, fmt::format("{}", index), save_path.string() };
    // add extra args here
    if (with_initial_profile) {
        args.emplace_back("--with-initial-profile");
    }
    if (plotting_colorbar) {
        args.emplace_back("--colorbar");
    }
    if (plotting_apply_transforms) {
        args.emplace_back("--apply-transforms");
    }
    if (plotting_hide_ticks) {
        args.emplace_back("--hide-ticks");
    }
    if (plotting_rc_file) {
        args.emplace_back("--rc-file");
        args.emplace_back(plotting_rc_file.value());
    }
    if (plotting_color_bar_label) {
        args.emplace_back("--colorbar-label");
        args.emplace_back(plotting_color_bar_label.value());
    }
    if (plotting_xlabel) {
        args.emplace_back("--xlabel");
        args.emplace_back(plotting_xlabel.value());
    }
    if (plotting_ylabel) {
        args.emplace_back("--ylabel");
        args.emplace_back(plotting_ylabel.value());
    }
    if (plotting_save_fig) {
        args.emplace_back("--save-fig");
        args.emplace_back(plotting_save_fig.value());
    }
    if (profile_ylabel) {
        args.emplace_back("--profile-ylabel");
        args.emplace_back(profile_ylabel.value());
    }

    const int py_code = run_python_script(TWIST::Python::simviz::get_script(), args);

    free(std::get<0>(sim_result));
    free(std::get<1>(sim_result));
    free(yeval);
    free(ynov);
    free(ywithv);

    return py_code;
}

void SimulateArgs::welcome()
{
    fmt::println("Simulate a traveling wave computed from continuation");
}
