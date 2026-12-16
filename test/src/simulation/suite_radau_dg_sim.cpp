#include "modulating/radau_dg.h"
#include "modulating/spatial_slice.h"
#include "numpy_like.h"
#include "preprocess/drxd.h"
#include "preprocess/preprocess.h"
#include "preprocess/radau_dg_sim.h"
#include "preprocess/radau_ivp_init.h"
#include "suites.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        // Manufactured oscillatory RD system with exact spatially uniform limit cycle (D = 1.0):
        //   v(t) = cos(omega * t), w(t) = sin(omega * t) when growth = 1.0
        void osc_func(const double *z, const double *p, double *out)
        {
            const double v = z[0];
            const double r = z[1];
            const double w = z[2];
            const double c = p[0];
            const double growth = p[1];
            const double omega = p[2];
            const double sps = p[3];
            const double r2 = v * v + w * w;
            const double f1 = growth * v - omega * w - r2 * v;
            const double f2 = omega * v + growth * w - r2 * w;
            out[0] = sps * r;
            out[1] = sps * (c * r - f1);
            out[2] = sps * f2 / c;
        }

        void osc_fjac(const double *z, const double *p, double *out)
        {
            const double v = z[0];
            const double w = z[2];
            const double c = p[0];
            const double growth = p[1];
            const double omega = p[2];
            const double sps = p[3];
            const double df1_dv = growth - 3.0 * v * v - w * w;
            const double df1_dw = -omega - 2.0 * v * w;
            const double df2_dv = omega - 2.0 * v * w;
            const double df2_dw = growth - v * v - 3.0 * w * w;
            out[0] = 0.0;
            out[1] = sps;
            out[2] = 0.0;
            out[3] = -sps * df1_dv;
            out[4] = sps * c;
            out[5] = -sps * df1_dw;
            out[6] = sps * df2_dv / c;
            out[7] = 0.0;
            out[8] = sps * df2_dw / c;
        }

        void osc_pjac(const double *, const double *, const int *, const int nparam, double *out)
        {
            memset(out, 0, 3 * (size_t)nparam * sizeof(double));
        }

        void test_enum_helpers(TestContext &)
        {
            TWIST_TEST_CHECK(!TWIST::is_radau_dg_simulation_method(SimulationMethods::DIRK5));
            TWIST_TEST_CHECK(!TWIST::is_radau_dg_simulation_method(SimulationMethods::DIRK865));
            TWIST_TEST_CHECK(!TWIST::is_radau_dg_simulation_method(SimulationMethods::DIRK965));
            TWIST_TEST_CHECK(!TWIST::is_radau_dg_simulation_method(SimulationMethods::DIRK1175));
            TWIST_TEST_CHECK(!TWIST::is_radau_dg_simulation_method(SimulationMethods::IIF2));

            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG1));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG2));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG3));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG4));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG5));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG6));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG7));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG8));
            TWIST_TEST_CHECK(TWIST::is_radau_dg_simulation_method(SimulationMethods::RADAU_DG9));

            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG1) == 2);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG2) == 3);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG3) == 4);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG4) == 5);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG5) == 6);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG6) == 7);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG7) == 8);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG8) == 9);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::RADAU_DG9) == 10);
            TWIST_TEST_CHECK(TWIST::radau_dg_stages_for_simulation_method(SimulationMethods::DIRK965) == 0);

            TWIST_TEST_CHECK(!is_radau_dg_preprocessing_method(PreprocessingMethods::DIRK965_N));
            TWIST_TEST_CHECK(is_radau_dg_preprocessing_method(PreprocessingMethods::RADAU_DG1));
            TWIST_TEST_CHECK(is_radau_dg_preprocessing_method(PreprocessingMethods::RADAU_DG9));
            TWIST_TEST_CHECK(radau_dg_stages_for_preprocessing_method(PreprocessingMethods::RADAU_DG6) == 7);
            TWIST_TEST_CHECK(radau_dg_stages_for_preprocessing_method(PreprocessingMethods::RADAU_DG7) == 8);
            TWIST_TEST_CHECK(radau_dg_stages_for_preprocessing_method(PreprocessingMethods::RADAU_DG8) == 9);
            TWIST_TEST_CHECK(radau_dg_stages_for_preprocessing_method(PreprocessingMethods::RADAU_DG9) == 10);
        }

        void test_manufactured_all_dg_orders(TestContext &)
        {
            const double L = 2.0 * M_PI;
            const double omega = 2.0;
            const double p[4] = { 1.5, 1.0, omega, 1.0 };
            const diffusion_t diffusion = { { 0, 1.0 } };

            const size_t nnodes = 6;
            std::vector<double> t_grid = linspace(0.0, 1.0, nnodes);
            TWIST::Modulating::SpatialSlice slice;
            slice.init(4, 3, nnodes, t_grid.data(), osc_func, osc_fjac, osc_pjac, diffusion, L);
            slice.updateMassMatrices(p[0], p[3]);

            std::vector<double> y0(slice.n_space, 0.0);
            for (size_t q = 0; q < slice.nPoints(); q++) {
                y0[q * 3 + 0] = 1.0;
                y0[q * 3 + 1] = 0.0;
                y0[q * 3 + 2] = 0.0;
            }

            const double tf = 2.5;
            const size_t nt = 51;
            const size_t nx = 21;
            std::vector<double> teval = linspace(0.0, tf, nt);
            std::vector<double> xeval = linspace(0.0, L, nx);
            std::vector<double> yeval(nt * nx * 2, 0.0);

            for (size_t st = 2; st <= TWIST::Modulating::MAX_RADAU_STAGES; st++) {
                TWIST::RadauDGSimConfig cfg;
                cfg.st = st;
                cfg.atol = 1e-9;
                cfg.rtol = 1e-7;
                cfg.max_dt = 0.25;
                cfg.allow_adapt = false;
                cfg.quiet = true;

                TWIST::RadauDGSimulator sim;
                sim.initFromSlice(slice, y0.data(), p, 4, cfg);
                const TWIST::RadauDGSimResult res = sim.run(tf, nt, teval.data(), nx, xeval.data(), yeval.data());

                TWIST_TEST_CHECK(!res.interrupted);
                TWIST_TEST_CHECK(res.steps_accepted > 0);
                TWIST_TEST_CHECK(std::abs(res.final_time - tf) < 1e-12);

                double max_err = 0.0;
                for (size_t it = 0; it < nt; it++) {
                    const double v_exact = std::cos(omega * teval[it]);
                    const double w_exact = std::sin(omega * teval[it]);
                    for (size_t ix = 0; ix < nx; ix++) {
                        const double v_num = yeval[(it * nx + ix) * 2 + 0];
                        const double w_num = yeval[(it * nx + ix) * 2 + 1];
                        max_err = std::max(max_err, std::abs(v_num - v_exact));
                        max_err = std::max(max_err, std::abs(w_num - w_exact));
                    }
                }
                fmt::println("RADAU_DG{} (st={}): steps={}, max_err={:.3e}", st - 1, st, res.steps_accepted, max_err);
                TWIST_TEST_CHECK(max_err < 1e-5);
            }

            // Edge case: tf == 0.0
            {
                TWIST::RadauDGSimConfig cfg;
                cfg.st = 3;
                cfg.quiet = true;
                TWIST::RadauDGSimulator sim;
                sim.initFromSlice(slice, y0.data(), p, 4, cfg);
                std::vector<double> t_zero(5, 0.0);
                std::vector<double> y_zero(5 * nx * 2, -99.0);
                const TWIST::RadauDGSimResult res = sim.run(0.0, 5, t_zero.data(), nx, xeval.data(), y_zero.data());
                TWIST_TEST_CHECK(res.steps_accepted == 0);
                TWIST_TEST_CHECK(std::abs(y_zero[0] - 1.0) < 1e-14);
                TWIST_TEST_CHECK(std::abs(y_zero[(4 * nx + nx - 1) * 2 + 1] - 0.0) < 1e-14);
            }
        }

        void test_fhn_traveling_wave_and_dirk_comparison(TestContext &)
        {
            const double L = 200.0;
            const double p_init[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
            const diffusion_t diffusion = { { 0, Models::FHN_D } };
            const size_t Nx_ode = 600;
            const double tf_ode = 500.0;
            const double rest[2] = { 0.0, 0.0 };
            std::vector<double> teval_ode = linspace(0.0, tf_ode, Nx_ode);
            std::vector<double> y_ode(Nx_ode * 2, 0.0);

            const bool ode_ok = run_local_ode_pulse(Models::fhn_func_ode, Models::fhn_fjac_ode, p_init, Nx_ode, 2, rest, tf_ode, { 0.1 * tf_ode, 2.0, 0.4 }, teval_ode, y_ode.data(), false, false, false);
            TWIST_TEST_CHECK(ode_ok);

            std::vector<double> x_ode = linspace(0.0, L, Nx_ode);
            TWIST::RadauIVPConfig icfg;
            icfg.st = 3;
            icfg.ncol = 8;
            icfg.min_nodes = 20;
            icfg.max_nodes = 100;
            icfg.geps = 1e-8;
            icfg.steady_tol = 1e-8;
            icfg.quiet = true;

            TWIST::RadauIVPInitializer init;
            init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diffusion, L, p_init, 5, Nx_ode, x_ode.data(), y_ode.data(), tf_ode, icfg);
            const TWIST::RadauIVPResult ires = init.run();
            TWIST_TEST_CHECK(ires.converged_steady);

            size_t nn_out = 0;
            double *t_out = nullptr, *y_out = nullptr, ws_out = 0.0;
            init.exportInitialData(nn_out, &t_out, &y_out, ws_out);

            double p_col[5];
            memcpy(p_col, p_init, sizeof(p_col));
            p_col[0] = ws_out;
            TWIST::Collocator col(10, Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 3, nn_out, t_out, y_out, 5, p_col, diffusion, 0.5 * L);
            const bool col_failed = col.solveWithAdaptation(2, 1e-12, 10, 200, 0.0, std::pow(0.5, 15), 50, false);
            free(t_out);
            free(y_out);
            TWIST_TEST_CHECK(!col_failed);

            const double c_wave = col.waveSpeed();
            const double p_wave[5] = { c_wave, 0.25, 5.0, 0.003, 1.0 };
            const double T_loop = L / std::abs(c_wave);

            const size_t nx = 201;
            const size_t nt = 41;
            std::vector<double> xeval = linspace(0.0, L, nx);
            std::vector<double> teval = linspace(0.0, T_loop, nt);
            std::vector<double> yeval_dg(nt * nx * 2, 0.0);

            for (size_t st = 2; st <= TWIST::Modulating::MAX_RADAU_STAGES; st++) {
                TWIST::RadauDGSimConfig cfg;
                cfg.st = st;
                cfg.atol = 1e-7;
                cfg.rtol = 1e-5;
                cfg.allow_adapt = false;
                cfg.quiet = true;

                TWIST::RadauDGSimulator sim;
                sim.initFromCollocator(col, 0.0, cfg);
                const TWIST::RadauDGSimResult res = sim.run(T_loop, nt, teval.data(), nx, xeval.data(), yeval_dg.data());
                TWIST_TEST_CHECK(!res.interrupted);
                TWIST_TEST_CHECK(res.steps_accepted > 0);

                double max_stationary_diff = 0.0;
                for (size_t it = 0; it < nt; it++) {
                    for (size_t ix = 0; ix < nx; ix++) {
                        for (size_t d = 0; d < 2; d++) {
                            const double y_start = yeval_dg[(0 * nx + ix) * 2 + d];
                            const double y_curr = yeval_dg[(it * nx + ix) * 2 + d];
                            max_stationary_diff = std::max(max_stationary_diff, std::abs(y_curr - y_start));
                        }
                    }
                }
                fmt::println("FHN steady RADAU_DG{}: steps={}, max_stationary_diff={:.3e}", st - 1, res.steps_accepted, max_stationary_diff);
                TWIST_TEST_CHECK(max_stationary_diff < 1e-10);
            }

            // Compare perturbed FHN wave between co-moving RADAU_DG2 and lab-frame DIRK965
            const double vscale = 0.08;
            const double tf_cmp = 0.25 * T_loop;
            std::vector<double> teval_cmp = linspace(0.0, tf_cmp, 21);
            const size_t nx_dirk = 1200;
            std::vector<double> x_dirk = linspace(0.0, L, nx_dirk);
            std::vector<double> yeval_dg_cmp(21 * nx_dirk * 2, 0.0);
            std::vector<double> yeval_dirk_cmp(21 * nx_dirk * 2, 0.0);

            TWIST::RadauDGSimConfig cfg_cmp;
            cfg_cmp.st = 3;
            cfg_cmp.atol = 1e-6;
            cfg_cmp.rtol = 1e-4;
            cfg_cmp.allow_adapt = false;
            cfg_cmp.quiet = true;

            TWIST::RadauDGSimulator sim_cmp;
            sim_cmp.initFromCollocator(col, vscale, cfg_cmp);
            const TWIST::RadauDGSimResult res_cmp = sim_cmp.run(tf_cmp, 21, teval_cmp.data(), nx_dirk, x_dirk.data(), yeval_dg_cmp.data());
            TWIST_TEST_CHECK(!res_cmp.interrupted);
            TWIST_TEST_CHECK(res_cmp.steps_accepted > 0);

            std::vector<double> y0_dirk(nx_dirk * 2);
            memcpy(y0_dirk.data(), yeval_dg_cmp.data(), nx_dirk * 2 * sizeof(double));

            auto dirk_res = rxdiff_simulate<TWIST::Simulation::Tables::DIRK965>(Models::fhn_func_ode, Models::fhn_fjac_ode, diffusion, (ptrdiff_t)nx_dirk, x_dirk.data(), 2, y0_dirk.data(), p_wave, tf_cmp, 2e-3, 1e-6, 1e-4, false, false, 21, teval_cmp.data(), (ptrdiff_t)nx_dirk, x_dirk.data(), yeval_dirk_cmp.data(), false);
            free(std::get<0>(dirk_res));
            free(std::get<1>(dirk_res));

            double max_cmp_diff = 0.0;
            double rms_cmp_diff = 0.0;
            const size_t total_vals = 21 * nx_dirk * 2;
            const double dx_dirk = L / (double)(nx_dirk - 1);
            for (size_t it = 0; it < 21; it++) {
                const double shift = c_wave * teval_cmp[it];
                for (size_t ix = 0; ix < nx_dirk; ix++) {
                    const double u = (x_dirk[ix] + shift) / L;
                    double xi = u - std::floor(u);
                    if (xi >= 1.0 || xi < 0.0) {
                        xi = 0.0;
                    }
                    const double fidx = (xi * L) / dx_dirk;
                    const size_t i0 = std::min((size_t)fidx, nx_dirk - 2);
                    const double alpha = fidx - (double)i0;
                    for (size_t d = 0; d < 2; d++) {
                        const double y_dg = (1.0 - alpha) * yeval_dg_cmp[(it * nx_dirk + i0) * 2 + d] + alpha * yeval_dg_cmp[(it * nx_dirk + i0 + 1) * 2 + d];
                        const double y_dirk = yeval_dirk_cmp[(it * nx_dirk + ix) * 2 + d];
                        const double diff = std::abs(y_dg - y_dirk);
                        max_cmp_diff = std::max(max_cmp_diff, diff);
                        rms_cmp_diff += diff * diff;
                    }
                }
            }
            rms_cmp_diff = std::sqrt(rms_cmp_diff / (double)total_vals);
            fmt::println("FHN perturbed co-moving RADAU_DG2 vs lab DIRK965: rms={:.3e}, max={:.3e}", rms_cmp_diff, max_cmp_diff);
            TWIST_TEST_CHECK(rms_cmp_diff < 5e-3);
            TWIST_TEST_CHECK(max_cmp_diff < 5e-2);

            // Spatial AMR from coarse uniform mesh
            {
                const size_t nn_coarse = 16;
                std::vector<double> t_coarse = linspace(0.0, 1.0, nn_coarse);
                TWIST::Modulating::SpatialSlice slice_coarse;
                slice_coarse.init(6, 3, nn_coarse, t_coarse.data(), Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, diffusion, L);
                slice_coarse.updateMassMatrices(c_wave, 1.0);

                const size_t npts_c = slice_coarse.nPoints();
                std::vector<double> xi_c(npts_c);
                for (size_t q = 0; q < npts_c; q++) {
                    if (q < npts_c - 1) {
                        const size_t k = q / (slice_coarse.nstages + 1);
                        const size_t sub = q % (slice_coarse.nstages + 1);
                        xi_c[q] = (sub == 0) ? slice_coarse.t[k] : (slice_coarse.t[k] + slice_coarse.c_c[sub - 1] * slice_coarse.h[k]);
                    }
                    else {
                        xi_c[q] = 1.0;
                    }
                }
                std::vector<double> y_coarse(slice_coarse.n_space);
                col.denseOutput(xi_c.data(), npts_c, y_coarse.data());
                memcpy(&y_coarse[(npts_c - 1) * 3], y_coarse.data(), 3 * sizeof(double));

                TWIST::RadauDGSimConfig cfg_amr;
                cfg_amr.st = 3;
                cfg_amr.atol = 1e-6;
                cfg_amr.rtol = 1e-4;
                cfg_amr.allow_adapt = true;
                cfg_amr.geps = 1e-6;
                cfg_amr.min_nodes = 16;
                cfg_amr.max_nodes = 80;
                cfg_amr.quiet = true;

                std::vector<double> yeval_amr(nt * nx * 2, 0.0);
                TWIST::RadauDGSimulator sim_amr;
                sim_amr.initFromSlice(slice_coarse, y_coarse.data(), p_wave, 5, cfg_amr);
                const TWIST::RadauDGSimResult res_amr = sim_amr.run(T_loop, nt, teval.data(), nx, xeval.data(), yeval_amr.data());
                TWIST_TEST_CHECK(!res_amr.interrupted);
                TWIST_TEST_CHECK(res_amr.num_remeshes > 0);

                double max_amr_diff = 0.0;
                for (size_t ix = 0; ix < nx; ix++) {
                    for (size_t d = 0; d < 2; d++) {
                        const double y_ref = yeval_dg[((nt - 1) * nx + ix) * 2 + d];
                        const double y_num = yeval_amr[((nt - 1) * nx + ix) * 2 + d];
                        max_amr_diff = std::max(max_amr_diff, std::abs(y_num - y_ref));
                    }
                }
                fmt::println("FHN AMR RADAU_DG2: remeshes={}, nnodes={}->{}, max_diff={:.3e}", res_amr.num_remeshes, nn_coarse, res_amr.nnodes_final, max_amr_diff);
                TWIST_TEST_CHECK(max_amr_diff < 5e-3);
            }
        }
    } // namespace

    TestSuite make_radau_dg_sim_suite()
    {
        return TestSuite{
            "radau_dg_sim",
            "Radau DG PDE simulator (method enums, manufactured orders, FHN vs DIRK965, spatial AMR)",
            {
            { "enum_helpers", test_enum_helpers, false },
            { "manufactured_all_dg_orders", test_manufactured_all_dg_orders, false },
            { "fhn_traveling_wave_and_dirk_comparison", test_fhn_traveling_wave_and_dirk_comparison, false },
            },
        };
    }
} // namespace TWIST::Tests
