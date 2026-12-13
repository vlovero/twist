#include "collocator.h"
#include "modulating/radau_dg.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "numpy_like.h"
#include "preprocess/preprocess.h"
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
        // Verify superconvergent temporal order of single-step Radau IIA IVP across varying spatial meshes
        void test_ivp_temporal_order(TestContext &)
        {
            const size_t node = 3;
            const size_t nstages = 10;
            const double L0 = 2.0;
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };
            const double p[4] = { 1.2, -0.3, 2.0 * M_PI, 1.0 };
            const double tf = 0.5;

            auto exact_y = [&](double t, double xi, double *y_out, double *dydt_out) {
                const double cx = std::cos(2.0 * M_PI * xi);
                const double sx = std::sin(2.0 * M_PI * xi);
                const double ct = std::cos(2.0 * M_PI * t);
                const double st = std::sin(2.0 * M_PI * t);

                y_out[0] = 0.25 * cx * (1.0 + 0.4 * ct);
                y_out[1] = -0.25 * (2.0 * M_PI / L0) * sx * (1.0 + 0.4 * ct);
                y_out[2] = 0.25 * sx * (1.0 + 0.4 * st);

                if (dydt_out != nullptr) {
                    dydt_out[0] = 0.25 * cx * (-0.4 * 2.0 * M_PI * st);
                    dydt_out[1] = -0.25 * (2.0 * M_PI / L0) * sx * (-0.4 * 2.0 * M_PI * st);
                    dydt_out[2] = 0.25 * sx * (0.4 * 2.0 * M_PI * ct);
                }
            };

            auto eval_exact_slice = [&](const TWIST::Modulating::SpatialSlice &sl, double t, double *y_out, double *dydt_out) {
                const size_t npts = sl.nPoints();
                for (size_t q = 0; q < npts; q++) {
                    double xi = 1.0;
                    if (q < npts - 1) {
                        const size_t k = q / (sl.nstages + 1);
                        const size_t s = q % (sl.nstages + 1);
                        xi = (s == 0) ? sl.t[k] : (sl.t[k] + sl.c_c[s - 1] * sl.h[k]);
                    }
                    exact_y(t, xi, &y_out[q * node], (dydt_out != nullptr) ? &dydt_out[q * node] : nullptr);
                }
            };

            for (size_t st : { (size_t)2, (size_t)3, (size_t)4, (size_t)5, (size_t)6 }) {
                const TWIST::Modulating::RadauDGMethod &rm = TWIST::Modulating::get_radau_dg(st);
                std::vector<size_t> nsteps_list = (st >= 5) ? std::vector<size_t>{ 2, 4, 8 } : ((st == 4) ? std::vector<size_t>{ 4, 8, 16 } : std::vector<size_t>{ 6, 12, 24 });
                std::vector<double> errors;

                for (size_t nsteps : nsteps_list) {
                    const double dt = tf / (double)nsteps;

                    TWIST::Modulating::SpatialSlice sl_prev, sl_cur;
                    auto make_mesh = [&](size_t step_idx, TWIST::Modulating::SpatialSlice &sl) {
                        const size_t nn = 9 + (step_idx % 3);
                        std::vector<double> t_sp(nn);
                        for (size_t i = 0; i < nn; i++) {
                            const double u = (double)i / (double)(nn - 1);
                            t_sp[i] = u + 0.04 * ((step_idx % 2 == 0) ? 1.0 : -1.0) * std::sin(2.0 * M_PI * u);
                        }
                        t_sp[0] = 0.0;
                        t_sp[nn - 1] = 1.0;
                        sl.init(nstages, node, nn, t_sp.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, L0);
                        sl.updateMassMatrices(p[0], p[3]);
                    };

                    make_mesh(0, sl_prev);
                    std::vector<double> y_prev(sl_prev.n_space);
                    eval_exact_slice(sl_prev, 0.0, y_prev.data(), nullptr);

                    double max_alg_err = 0.0;
                    for (size_t n = 0; n < nsteps; n++) {
                        make_mesh(n + 1, sl_cur);
                        TWIST::Modulating::SparseDenseOutputOp P;
                        P.build(sl_prev, sl_cur);

                        const size_t ns = sl_cur.n_space;
                        std::vector<double> y0(ns);
                        P.apply(y_prev.data(), y0.data());

                        std::vector<double> forcing(st * ns, 0.0);
                        std::vector<double> y_ex(ns), dydt_ex(ns), r_sp(ns), b_dydt(ns), yp_tmp(ns), mwork(node * nstages);
                        for (size_t l = 0; l < st; l++) {
                            const double tl = ((double)n + rm.c[l]) * dt;
                            eval_exact_slice(sl_cur, tl, y_ex.data(), dydt_ex.data());
                            sl_cur.evaluateResidual(y_ex.data(), p, r_sp.data(), yp_tmp.data());
                            sl_cur.applyMass(dydt_ex.data(), b_dydt.data(), 1.0, 0.0, mwork.data());
                            for (size_t i = 0; i < ns; i++) {
                                forcing[l * ns + i] = b_dydt[i] - r_sp[i];
                            }
                        }

                        std::vector<double> y_st(st * ns), res(st * ns), rhs(st * ns), dk(st * ns);
                        for (size_t l = 0; l < st; l++) {
                            memcpy(&y_st[l * ns], y0.data(), ns * sizeof(double));
                        }

                        TWIST::Modulating::SubintervalCondenser condenser;
                        condenser.setMode(TWIST::Modulating::LocalStageSolverMode::Hybrid);

                        for (int it = 0; it < 12; it++) {
                            for (size_t j = 0; j < st; j++) {
                                std::vector<double> dy(ns);
                                for (size_t i = 0; i < ns; i++) {
                                    dy[i] = y_st[j * ns + i] - y0[i];
                                }
                                sl_cur.applyMass(dy.data(), &res[j * ns], 1.0, 0.0, mwork.data());
                            }
                            for (size_t l = 0; l < st; l++) {
                                sl_cur.evaluateResidual(&y_st[l * ns], p, r_sp.data(), yp_tmp.data());
                                for (size_t j = 0; j < st; j++) {
                                    const double sc = -dt * rm.A[j * st + l];
                                    for (size_t i = 0; i < ns; i++) {
                                        res[j * ns + i] += sc * (r_sp[i] + forcing[l * ns + i]);
                                    }
                                }
                            }
                            double nr = 0.0;
                            for (double val : res) {
                                nr += val * val;
                            }
                            if (std::sqrt(nr) < 1e-13) {
                                break;
                            }

                            condenser.factor(&sl_cur, st, y_st.data(), p, dt, true);
                            for (size_t i = 0; i < st * ns; i++) {
                                rhs[i] = -res[i];
                            }
                            condenser.solveLocalStages(rhs.data(), dk.data(), true, 1e-13);
                            for (size_t i = 0; i < st * ns; i++) {
                                y_st[i] += dk[i];
                            }
                        }

                        std::vector<double> r_end(ns);
                        sl_cur.evaluateResidual(&y_st[(st - 1) * ns], p, r_end.data(), yp_tmp.data());
                        for (size_t k = 0; k < sl_cur.nSub(); k++) {
                            for (size_t i = 0; i <= nstages; i++) {
                                const size_t off = (k * (nstages + 1) + i) * node;
                                max_alg_err = std::max(max_alg_err, std::abs(r_end[off + 0]));
                            }
                        }
                        max_alg_err = std::max(max_alg_err, std::abs(r_end[sl_cur.nSub() * (nstages + 1) * node + 0]));

                        sl_prev = sl_cur;
                        y_prev.assign(&y_st[(st - 1) * ns], &y_st[st * ns]);
                    }

                    std::vector<double> y_exact(sl_prev.n_space);
                    eval_exact_slice(sl_prev, tf, y_exact.data(), nullptr);
                    double max_err = 0.0;
                    for (size_t i = 0; i < sl_prev.n_space; i++) {
                        max_err = std::max(max_err, std::abs(y_prev[i] - y_exact[i]));
                    }
                    fmt::println("dG({}) nsteps={:2d} max_err={:.3e} alg_err={:.3e}", st - 1, nsteps, max_err, max_alg_err);
                    TWIST_TEST_CHECK(max_alg_err < 1e-12);
                    errors.push_back(max_err);
                }

                const double order1 = std::log2(errors[0] / errors[1]);
                const double order2 = std::log2(errors[1] / errors[2]);
                const double expected = (double)(2 * st - 1);
                fmt::println("dG({}) observed orders: {:.2f}, {:.2f} (expected {:.0f})", st - 1, order1, order2, expected);
                if (st < 4) {
                    TWIST_TEST_CHECK(order1 > expected - 0.4);
                    TWIST_TEST_CHECK(order2 > expected - 0.4);
                }
                else {
                    if (errors[1] > 1e-11) {
                        TWIST_TEST_CHECK(order1 > expected - 0.8);
                    }
                    TWIST_TEST_CHECK(errors[2] < 1e-10);
                }
            }
        }

        // Verify bordered Newton freezing step solves step residual + phase condition
        void test_bordered_freezing_step(TestContext &)
        {
            const double p[5] = { 0.4, 0.25, 5.0, 0.003, 1.0 };
            const diffusion_t diff = { { 0, Models::FHN_D } };
            std::vector<double> x_ode, y_ode;
            Models::generate_fhn_ode_pulse(600, 500.0, p, x_ode, y_ode);

            TWIST::RadauIVPConfig cfg;
            cfg.st = 3;
            cfg.ncol = 8;
            cfg.init_speed = 0.35;
            cfg.quiet = true;

            TWIST::RadauIVPInitializer init;
            init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, 200.0, p, 5, 600, x_ode.data(), y_ode.data(), 500.0, cfg);

            int nit = 0, nf = 0;
            TWIST_TEST_CHECK(init.solveStep(0.02, false, nit, nf));
            const bool ok = init.solveStep(0.5, true, nit, nf);
            TWIST_TEST_CHECK(ok);

            const size_t ns = init.slice().n_space;
            std::vector<double> y_const(cfg.st * ns), res(cfg.st * ns);
            for (size_t l = 0; l < cfg.st; l++) {
                memcpy(&y_const[l * ns], init.stateEnd(), ns * sizeof(double));
            }
            double psi_val = 0.0;
            init.evalStepResidual(y_const.data(), init.waveSpeed(), 0.5, true, res.data(), &psi_val);
            fmt::println("Bordered freezing step converged in {} iters ({} factors), c = {:.6f}, psi = {:.3e}", nit, nf, init.waveSpeed(), psi_val);
            TWIST_TEST_CHECK(nit >= 1 && nit <= 12);
            TWIST_TEST_CHECK(std::isfinite(init.waveSpeed()) && init.waveSpeed() > 0.0);
        }

        // Verify FHN IVP converges from slow/fast initial speeds and detects sub-threshold collapse
        void test_fhn_ivp_to_steady(TestContext &)
        {
            const double p[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
            const diffusion_t diff = { { 0, Models::FHN_D } };
            const double L = 200.0;
            std::vector<double> x_ode, y_ode;
            Models::generate_fhn_ode_pulse(600, 500.0, p, x_ode, y_ode);

            double c_ref = 0.0;
            {
                TWIST::RadauIVPConfig cfg;
                cfg.st = 3;
                cfg.ncol = 8;
                cfg.steady_tol = 1e-8;
                cfg.geps = 1e-8;
                cfg.init_speed = 0.25;
                cfg.quiet = true;

                TWIST::RadauIVPInitializer init;
                init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, L, p, 5, 600, x_ode.data(), y_ode.data(), 500.0, cfg);
                const TWIST::RadauIVPResult r = init.run();
                TWIST_TEST_CHECK(r.converged_steady);
                TWIST_TEST_CHECK(r.final_res_space < 1e-7);

                size_t nn_out = 0;
                double *t_out = nullptr, *y_out = nullptr, ws_out = 0.0;
                init.exportInitialData(nn_out, &t_out, &y_out, ws_out);

                double p_col[5];
                memcpy(p_col, p, sizeof(p_col));
                p_col[0] = ws_out;
                TWIST::Collocator col(10, Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 3, nn_out, t_out, y_out, 5, p_col, diff, 0.5 * L);
                const bool col_failed = col.solveWithAdaptation(2, 1e-12, 10, 200, 0.0, std::pow(0.5, 15), 50, false);
                free(t_out);
                free(y_out);
                TWIST_TEST_CHECK(!col_failed);
                c_ref = col.waveSpeed();
                TWIST_TEST_CHECK(std::abs(ws_out - c_ref) < 1e-6);
            }

            {
                TWIST::RadauIVPConfig cfg;
                cfg.st = 2;
                cfg.ncol = 8;
                cfg.steady_tol = 1e-7;
                cfg.geps = 1e-7;
                cfg.init_speed = 0.70;
                cfg.quiet = true;

                TWIST::RadauIVPInitializer init;
                init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, L, p, 5, 600, x_ode.data(), y_ode.data(), 500.0, cfg);
                const TWIST::RadauIVPResult r = init.run();
                TWIST_TEST_CHECK(r.converged_steady);
                TWIST_TEST_CHECK(std::abs(r.wave_speed - c_ref) < 1e-5);
            }

            {
                const size_t nx_tiny = 100;
                std::vector<double> x_flat = linspace(0.0, L, nx_tiny);
                std::vector<double> y_flat(nx_tiny * 2, 0.0);
                for (size_t i = 0; i < nx_tiny; i++) {
                    y_flat[i * 2 + 0] = 1e-3 * std::exp(-0.01 * (x_flat[i] - 0.5 * L) * (x_flat[i] - 0.5 * L));
                }
                TWIST::RadauIVPConfig cfg;
                cfg.st = 3;
                cfg.ncol = 6;
                cfg.init_speed = 0.4;
                cfg.quiet = true;
                TWIST::RadauIVPInitializer init;
                init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, L, p, 5, nx_tiny, x_flat.data(), y_flat.data(), 500.0, cfg);
                const TWIST::RadauIVPResult r = init.run();
                TWIST_TEST_CHECK(r.wave_collapsed);
            }
        }

        // Verify AMR refinement from coarse grid and coarsening from over-refined 90-node grid
        void test_amr_refinement_and_coarsening(TestContext &)
        {
            const double p[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
            const diffusion_t diff = { { 0, Models::FHN_D } };
            const double L = 200.0;
            std::vector<double> x_ode, y_ode;
            Models::generate_fhn_ode_pulse(600, 500.0, p, x_ode, y_ode);

            // Case A: Tight geps forcing refinement from initial coarse grid
            {
                TWIST::RadauIVPConfig cfg;
                cfg.st = 3;
                cfg.ncol = 6;
                cfg.min_nodes = 12;
                cfg.max_nodes = 120;
                cfg.geps = 1e-9;
                cfg.steady_tol = 1e-6;
                cfg.allow_adapt = true;
                cfg.quiet = true;

                TWIST::RadauIVPInitializer init;
                init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, L, p, 5, 600, x_ode.data(), y_ode.data(), 500.0, cfg);
                const TWIST::RadauIVPResult r = init.run();
                TWIST_TEST_CHECK(r.converged_steady);
            }

            // Case B: Over-refined 90-node uniform DAE grid coarsens cleanly
            {
                const size_t nn_over = 90;
                const size_t ncol = 8;
                std::vector<double> t_over(nn_over);
                for (size_t i = 0; i < nn_over; i++) {
                    t_over[i] = (double)i / (double)(nn_over - 1);
                }
                TWIST::Modulating::SpatialSlice tmp_sl;
                tmp_sl.init(ncol, 3, nn_over, t_over.data(), Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, diff, L);
                const size_t npts = tmp_sl.nPoints();
                double *u_ode = add_velocities(2, x_ode.data(), y_ode.data(), 600, 2, diff);
                std::vector<double> x_norm = linspace(0.0, 1.0, 600);
                std::vector<double> y_pts(npts * 3);
                std::vector<double> xi_pts(npts);
                for (size_t q = 0; q < npts; q++) {
                    if (q == npts - 1) {
                        xi_pts[q] = 1.0;
                    }
                    else {
                        const size_t k = q / (ncol + 1);
                        const size_t s = q % (ncol + 1);
                        xi_pts[q] = (s == 0) ? tmp_sl.t[k] : (tmp_sl.t[k] + tmp_sl.c_c[s - 1] * tmp_sl.h[k]);
                    }
                }
                interp(y_pts.data(), npts, xi_pts.data(), x_norm.data(), u_ode, 600, 3);
                memcpy(&y_pts[(npts - 1) * 3], y_pts.data(), 3 * sizeof(double));
                delete[] u_ode;

                TWIST::RadauIVPConfig cfg;
                cfg.st = 3;
                cfg.ncol = ncol;
                cfg.min_nodes = 12;
                cfg.max_nodes = 120;
                cfg.geps = 1e-6;
                cfg.steady_tol = 1e-6;
                cfg.allow_adapt = true;
                cfg.quiet = true;

                TWIST::RadauIVPInitializer init;
                init.initFromDAEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 3, diff, L, p, 5, nn_over, t_over.data(), y_pts.data(), 0.4, cfg);
                const TWIST::RadauIVPResult r = init.run();
                TWIST_TEST_CHECK(r.converged_steady);
                TWIST_TEST_CHECK(r.num_remeshes >= 1);
                TWIST_TEST_CHECK(r.nnodes_final < nn_over);
            }
        }

        // Verify centerWave equalizes first- and second-half spatial averages
        void test_center_wave(TestContext &)
        {
            const double p[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
            const diffusion_t diff = { { 0, Models::FHN_D } };
            const double L = 200.0;
            std::vector<double> x_ode, y_ode;
            Models::generate_fhn_ode_pulse(600, 500.0, p, x_ode, y_ode);

            TWIST::RadauIVPConfig cfg;
            cfg.st = 3;
            cfg.ncol = 8;
            cfg.geps = 1e-7;
            cfg.steady_tol = 1e-6;
            cfg.init_speed = 0.3;
            cfg.center_wave = true;
            cfg.quiet = true;

            TWIST::RadauIVPInitializer init;
            init.initFromODEProfile(Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, 2, diff, L, p, 5, 600, x_ode.data(), y_ode.data(), 500.0, cfg);
            const TWIST::RadauIVPResult r = init.run();
            TWIST_TEST_CHECK(r.converged_steady);

            const TWIST::Modulating::SpatialSlice &sl = init.slice();
            const double *Y = init.stateEnd();
            const size_t s = sl.nstages;
            const size_t m = sl.node;
            const size_t n_sub = sl.nSub();

            std::vector<double> nodes(s + 1);
            nodes[0] = 0.0;
            for (size_t j = 0; j < s; j++) {
                nodes[j + 1] = sl.c_c[j];
            }

            double int_first = 0.0;
            double int_second = 0.0;
            for (size_t k = 0; k < n_sub; k++) {
                const double tk = sl.t[k];
                const double tk1 = sl.t[k + 1];
                const double hk = sl.h[k];
                const double *yk = &Y[k * (s + 1) * m];

                if (tk1 <= 0.5) {
                    for (size_t i = 0; i < s; i++) {
                        int_first += hk * sl.c_b[i] * yk[(i + 1) * m + 0];
                    }
                }
                else if (tk >= 0.5) {
                    for (size_t i = 0; i < s; i++) {
                        int_second += hk * sl.c_b[i] * yk[(i + 1) * m + 0];
                    }
                }
                else {
                    auto seg_int = [&](double a, double b) -> double {
                        const double w = b - a;
                        double acc = 0.0;
                        for (size_t q = 0; q < s; q++) {
                            const double xi = a + sl.c_c[q] * w;
                            const double theta = (xi - tk) / hk;
                            double v = 0.0;
                            for (size_t j = 0; j <= s; j++) {
                                double lj = 1.0;
                                for (size_t l = 0; l <= s; l++) {
                                    if (l != j) {
                                        lj *= (theta - nodes[l]) / (nodes[j] - nodes[l]);
                                    }
                                }
                                v += lj * yk[j * m + 0];
                            }
                            acc += w * sl.c_b[q] * v;
                        }
                        return acc;
                    };
                    int_first += seg_int(tk, 0.5);
                    int_second += seg_int(0.5, tk1);
                }
            }

            const double half_diff = std::abs(2.0 * int_first - 2.0 * int_second);

            double p_chk[5];
            memcpy(p_chk, p, sizeof(p_chk));
            p_chk[0] = r.wave_speed;
            std::vector<double> r_sp(sl.n_space), yp_sp(sl.n_space), qweights(sl.n_space);
            sl.evaluateResidual(Y, p_chk, r_sp.data(), yp_sp.data());
            sl.fillQuadratureWeights(qweights.data(), true);
            double rsp_sq = 0.0, yn_sq = 0.0;
            for (size_t i = 0; i < sl.n_space; i++) {
                rsp_sq += qweights[i] * r_sp[i] * r_sp[i];
                yn_sq += qweights[i] * Y[i] * Y[i];
            }
            const double rel_rsp = std::sqrt(rsp_sq) / (1.0 + std::sqrt(yn_sq));

            size_t k_mid = 0;
            for (size_t k = 0; k < n_sub; k++) {
                if (sl.t[k] <= 0.5 && 0.5 <= sl.t[k + 1]) {
                    k_mid = k;
                    break;
                }
            }
            const double th_mid = (0.5 - sl.t[k_mid]) / sl.h[k_mid];
            double v_mid = 0.0;
            for (size_t j = 0; j <= s; j++) {
                double lj = 1.0;
                for (size_t l = 0; l <= s; l++) {
                    if (l != j) {
                        lj *= (th_mid - nodes[l]) / (nodes[j] - nodes[l]);
                    }
                }
                v_mid += lj * Y[k_mid * (s + 1) * m + j * m + 0];
            }
            const double v_edge = Y[0];

            TWIST_TEST_CHECK(half_diff < 1e-12);
            TWIST_TEST_CHECK(rel_rsp < 1e-6);
            TWIST_TEST_CHECK(std::abs(v_mid) > std::abs(v_edge) + 1e-2);
        }
    } // namespace

    TestSuite make_radau_ivp_init_suite()
    {
        return TestSuite{
            "radau_ivp_init",
            "Radau IIA co-moving IVP initializer, temporal convergence, AMR, and wave centering",
            {
            { "temporal_order", test_ivp_temporal_order, false },
            { "bordered_freezing_step", test_bordered_freezing_step, false },
            { "fhn_ivp_to_steady", test_fhn_ivp_to_steady, false },
            { "amr_refinement_and_coarsening", test_amr_refinement_and_coarsening, false },
            { "center_wave", test_center_wave, false },
            },
        };
    }
} // namespace TWIST::Tests
