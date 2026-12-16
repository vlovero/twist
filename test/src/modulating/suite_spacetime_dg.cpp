#include "krylov/gmres.h"
#include "linalg.h"
#include "modulating/radau_dg.h"
#include "modulating/spacetime_precond.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "suites.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        void eval_exact_periodic_y(const double L0, const double sps, const double tau, const double xi, double *y_out, double *dydt_out)
        {
            const double L = 2.0 * L0 * sps;
            const double cx = std::cos(2.0 * M_PI * xi);
            const double sx = std::sin(2.0 * M_PI * xi);
            const double ct = std::cos(2.0 * M_PI * tau);
            const double st = std::sin(2.0 * M_PI * tau);

            y_out[0] = 0.25 * cx * (1.0 + 0.4 * ct);
            y_out[1] = -0.25 * (2.0 * M_PI / L) * sx * (1.0 + 0.4 * ct);
            y_out[2] = 0.25 * sx * (1.0 + 0.4 * st);

            if (dydt_out != nullptr) {
                dydt_out[0] = 0.25 * cx * (-0.4 * 2.0 * M_PI * st);
                dydt_out[1] = -0.25 * (2.0 * M_PI / L) * sx * (-0.4 * 2.0 * M_PI * st);
                dydt_out[2] = 0.25 * sx * (0.4 * 2.0 * M_PI * ct);
            }
        }

        void eval_exact_slice(const TWIST::Modulating::SpatialSlice &sl, const double L0, const double sps, const double tau, double *y_out, double *dydt_out)
        {
            const size_t npts = sl.nPoints();
            for (size_t q = 0; q < npts; q++) {
                double xi = 1.0;
                if (q < npts - 1) {
                    const size_t k = q / (sl.nstages + 1);
                    const size_t s = q % (sl.nstages + 1);
                    xi = (s == 0) ? sl.t[k] : (sl.t[k] + sl.c_c[s - 1] * sl.h[k]);
                }
                eval_exact_periodic_y(L0, sps, tau, xi, &y_out[q * sl.node], (dydt_out != nullptr) ? &dydt_out[q * sl.node] : nullptr);
            }
        }

        void test_sparse_mass_ops(TestContext &)
        {
            for (int case_id = 0; case_id < 2; case_id++) {
                const size_t node = (case_id == 0) ? 3 : 9;
                const size_t ncol = (case_id == 0) ? 10 : 8;
                const size_t nnodes = 19;
                const diffusion_t diff = (case_id == 0) ? diffusion_t{ { 0, Models::MFG_RD_D } } : diffusion_t{ { 0, 1e-3 }, { 3, 2e-3 } };
                std::vector<double> t(nnodes);
                for (size_t i = 0; i < nnodes; i++) {
                    t[i] = (double)i / (double)(nnodes - 1);
                }
                TWIST::Modulating::SpatialSlice slice;
                slice.init(ncol, node, nnodes, t.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 4.0);
                slice.updateMassMatrices(0.75, 0.6);

                const size_t ns = slice.n_space;
                std::vector<double> v(ns), out_dense(ns), out_sparse(ns), work(node * ncol + 32);
                for (size_t i = 0; i < ns; i++) {
                    v[i] = std::sin(0.17 * (double)(i + 1));
                    out_dense[i] = 0.3 * std::cos(0.11 * (double)i);
                    out_sparse[i] = out_dense[i];
                }
                slice.applyMassOp(slice.M, v.data(), out_dense.data(), 1.7, 0.5, work.data());
                slice.applyMass(v.data(), out_sparse.data(), 1.7, 0.5, work.data());
                double max_err = 0.0, max_mag = 1.0;
                for (size_t i = 0; i < ns; i++) {
                    max_err = std::max(max_err, std::abs(out_dense[i] - out_sparse[i]));
                    max_mag = std::max(max_mag, std::abs(out_dense[i]));
                }
                slice.applyMassOp(slice.dM_dc, v.data(), out_dense.data(), -0.9, 0.0, work.data());
                slice.applyMassDerivC(v.data(), out_sparse.data(), -0.9, 0.0, work.data());
                for (size_t i = 0; i < ns; i++) {
                    max_err = std::max(max_err, std::abs(out_dense[i] - out_sparse[i]));
                    max_mag = std::max(max_mag, std::abs(out_dense[i]));
                }
                const double rel_err = max_err / max_mag;
                fmt::println("case {}: sparse applyMass vs dense rel err = {:.3e} (abs = {:.3e})", case_id, rel_err, max_err);
                TWIST_TEST_CHECK(rel_err < 1e-14);
            }
        }

        // Verify algebraic identities for all Radau IIA dG tables (stages 2..10)
        void test_radau_dg_tables(TestContext &)
        {
            for (size_t st = 2; st <= TWIST::Modulating::MAX_RADAU_STAGES; st++) {
                const TWIST::Modulating::RadauDGMethod &rm = TWIST::Modulating::get_radau_dg(st);
                TWIST_TEST_CHECK(rm.st == st);
                TWIST_TEST_CHECK(rm.n_real + 2 * rm.n_complex == st);
                TWIST_TEST_CHECK(std::abs(rm.c[st - 1] - 1.0) < 1e-15);

                // Last row of A must equal quadrature weights b
                for (size_t j = 0; j < st; j++) {
                    TWIST_TEST_CHECK(std::abs(rm.A[(st - 1) * st + j] - rm.b[j]) < 1e-14);
                }

                // A * A_inv == I and A_inv * 1 == A_inv_ones
                double max_a_err = 0.0;
                double max_ones_err = 0.0;
                for (size_t i = 0; i < st; i++) {
                    double row_sum = 0.0;
                    for (size_t j = 0; j < st; j++) {
                        double prod = 0.0;
                        for (size_t k = 0; k < st; k++) {
                            prod += rm.A[i * st + k] * rm.A_inv[k * st + j];
                        }
                        max_a_err = std::max(max_a_err, std::abs(prod - ((i == j) ? 1.0 : 0.0)));
                        row_sum += rm.A_inv[i * st + j];
                    }
                    max_ones_err = std::max(max_ones_err, std::abs(row_sum - rm.A_inv_ones[i]));
                }
                TWIST_TEST_CHECK(max_a_err < 1e-11);
                TWIST_TEST_CHECK(max_ones_err < 1e-11);

                // T_inv * T == I and T_inv * A_inv * T == block_diag(real_eigs, [[re, im], [-im, re]])
                std::vector<double> expected(st * st, 0.0);
                size_t idx = 0;
                for (size_t r = 0; r < rm.n_real; r++) {
                    expected[idx * st + idx] = rm.real_eigs[r];
                    idx++;
                }
                for (size_t r = 0; r < rm.n_complex; r++) {
                    expected[idx * st + idx] = rm.complex_re[r];
                    expected[idx * st + (idx + 1)] = rm.complex_im[r];
                    expected[(idx + 1) * st + idx] = -rm.complex_im[r];
                    expected[(idx + 1) * st + (idx + 1)] = rm.complex_re[r];
                    idx += 2;
                }
                double max_t_err = 0.0;
                double max_diag_err = 0.0;
                for (size_t i = 0; i < st; i++) {
                    for (size_t j = 0; j < st; j++) {
                        double id_ij = 0.0;
                        double d_ij = 0.0;
                        for (size_t k = 0; k < st; k++) {
                            id_ij += rm.T_inv[i * st + k] * rm.T[k * st + j];
                            for (size_t m = 0; m < st; m++) {
                                d_ij += rm.T_inv[i * st + k] * rm.A_inv[k * st + m] * rm.T[m * st + j];
                            }
                        }
                        max_t_err = std::max(max_t_err, std::abs(id_ij - ((i == j) ? 1.0 : 0.0)));
                        max_diag_err = std::max(max_diag_err, std::abs(d_ij - expected[i * st + j]));
                    }
                }
                TWIST_TEST_CHECK(max_t_err < 1e-10);
                TWIST_TEST_CHECK(max_diag_err < 1e-9);

                // Quadrature exactness: sum_j b_j c_j^k == 1/(k+1) for k = 0..2*st-2
                double max_quad_err = 0.0;
                for (size_t k = 0; k <= 2 * st - 2; k++) {
                    double q = 0.0;
                    for (size_t j = 0; j < st; j++) {
                        q += rm.b[j] * std::pow(rm.c[j], (int)k);
                    }
                    max_quad_err = std::max(max_quad_err, std::abs(q - 1.0 / (double)(k + 1)));
                }
                TWIST_TEST_CHECK(max_quad_err < 1e-13);

                // Dense output weights reproduce polynomial x^st at theta = 0.37
                double w_dense[TWIST::Modulating::MAX_RADAU_STAGES + 1];
                const double theta = 0.37;
                TWIST::Modulating::radau_dense_weights(st, theta, w_dense);
                double poly_val = w_dense[0] * 0.0;
                for (size_t j = 0; j < st; j++) {
                    poly_val += w_dense[j + 1] * std::pow(rm.c[j], (int)st);
                }
                TWIST_TEST_CHECK(std::abs(poly_val - std::pow(theta, (int)st)) < 1e-12);
                fmt::println("dG({}) (st={:2d}): A_inv err={:.2e}, diag err={:.2e}, quad err={:.2e}", st - 1, st, max_a_err, max_diag_err, max_quad_err);
            }
        }

        // Verify dG(1..9) superconvergent temporal orders and algebraic constraints across spatial mesh jumps
        void test_temporal_order_and_mesh_jumps(TestContext &)
        {
            const size_t node = 3;
            const size_t nstages = 8;
            const double L0 = 1.0;
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };
            const double omega = 2.0 * M_PI;
            const double T = 1.0;
            const double p[4] = { 1.2, -0.3, omega, 1.0 };

            for (size_t st = 2; st <= TWIST::Modulating::MAX_RADAU_STAGES; st++) {
                const TWIST::Modulating::RadauDGMethod &rm = TWIST::Modulating::get_radau_dg(st);
                std::vector<double> errors;
                std::vector<size_t> nts = { 6, 12, 24 };
                if (st == 4) {
                    nts = { 4, 8, 16 };
                }
                else if (st >= 5) {
                    nts = { 2, 4, 8 };
                }

                for (size_t nt : nts) {
                    std::vector<TWIST::Modulating::SpatialSlice> slices(nt);
                    std::vector<TWIST::Modulating::SparseDenseOutputOp> transfers(nt);
                    std::vector<TWIST::Modulating::SubintervalCondenser> condensers(nt);
                    std::vector<double> dtau(nt, 1.0 / (double)nt);

                    for (size_t n = 0; n < nt; n++) {
                        const size_t nn = 9 + (n % 3);
                        std::vector<double> t_sp(nn);
                        for (size_t i = 0; i < nn; i++) {
                            const double u = (double)i / (double)(nn - 1);
                            t_sp[i] = u + 0.05 * ((n % 2 == 0) ? 1.0 : -1.0) * std::sin(2.0 * M_PI * u);
                        }
                        t_sp[0] = 0.0;
                        t_sp[nn - 1] = 1.0;
                        slices[n].init(nstages, node, nn, t_sp.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 2.0 * L0);
                        slices[n].updateMassMatrices(p[0], p[3]);
                    }
                    for (size_t n = 0; n < nt; n++) {
                        transfers[n].build(slices[(n + nt - 1) % nt], slices[n]);
                    }

                    std::vector<size_t> end_off(nt + 1, 0), st_off(nt + 1, 0);
                    for (size_t n = 0; n < nt; n++) {
                        end_off[n + 1] = end_off[n] + slices[n].n_space;
                        st_off[n + 1] = st_off[n] + st * slices[n].n_space;
                    }
                    const size_t total_end = end_off[nt];
                    const size_t total_stages = st_off[nt];

                    std::vector<double> y_ex_stages(total_stages), f_man_stages(total_stages), y_stages(total_stages, 0.0);
                    for (size_t n = 0; n < nt; n++) {
                        const size_t ns = slices[n].n_space;
                        const double tau0 = (double)n * dtau[n];
                        std::vector<double> dydt(ns), R_sp(ns), yp(ns), B_dydt(ns), mwork(node * nstages);
                        for (size_t l = 0; l < st; l++) {
                            const double tau_l = tau0 + rm.c[l] * dtau[n];
                            double *yl = &y_ex_stages[st_off[n] + l * ns];
                            eval_exact_slice(slices[n], L0, p[3], tau_l, yl, dydt.data());
                            slices[n].evaluateResidual(yl, p, R_sp.data(), yp.data());
                            slices[n].applyMass(dydt.data(), B_dydt.data(), 1.0, 0.0, mwork.data());
                            double *fl = &f_man_stages[st_off[n] + l * ns];
                            for (size_t i = 0; i < ns; i++) {
                                fl[i] = B_dydt[i] - R_sp[i];
                            }
                        }
                    }

                    for (size_t i = 0; i < total_stages; i++) {
                        y_stages[i] = y_ex_stages[i] + 0.05 * std::sin(0.13 * (double)(i + 1));
                    }

                    TWIST::Modulating::RealSchurSpaceTimePrecond precond;
                    std::vector<double> weights_end(total_end);
                    for (size_t n = 0; n < nt; n++) {
                        slices[n].fillQuadratureWeights(&weights_end[end_off[n]], true);
                        for (size_t i = 0; i < slices[n].n_space; i++) {
                            weights_end[end_off[n] + i] *= dtau[n];
                        }
                    }
                    std::vector<double> gmres_work(TWIST::Krylov::gmres_lwork(total_end, 40));

                    for (int it = 0; it < 12; it++) {
                        std::vector<double> G(total_stages), b_Y(total_end), sol_Y(total_end, 0.0);
                        for (size_t n = 0; n < nt; n++) {
                            const size_t ns = slices[n].n_space;
                            const size_t prev = (n + nt - 1) % nt;
                            const double *y_prev = &y_stages[st_off[prev] + (st - 1) * slices[prev].n_space];
                            const double *yn = &y_stages[st_off[n]];
                            std::vector<double> y_in(ns), r_sp(st * ns), yp(ns), tmp(ns), mwork(node * nstages);
                            transfers[n].apply(y_prev, y_in.data());
                            for (size_t l = 0; l < st; l++) {
                                slices[n].evaluateResidual(&yn[l * ns], p, &r_sp[l * ns], yp.data());
                                for (size_t i = 0; i < ns; i++) {
                                    r_sp[l * ns + i] += f_man_stages[st_off[n] + l * ns + i];
                                }
                            }
                            const double dtT = dtau[n] * T;
                            for (size_t j = 0; j < st; j++) {
                                double *Gnj = &G[st_off[n] + j * ns];
                                for (size_t i = 0; i < ns; i++) {
                                    tmp[i] = yn[j * ns + i] - y_in[i];
                                }
                                slices[n].applyMass(tmp.data(), Gnj, 1.0, 0.0, mwork.data());
                                for (size_t l = 0; l < st; l++) {
                                    const double sc = -dtT * rm.A[j * st + l];
                                    for (size_t i = 0; i < ns; i++) {
                                        Gnj[i] += sc * r_sp[l * ns + i];
                                    }
                                }
                            }
                        }

                        const double rnorm = norm2(G.data(), total_stages);
                        if (rnorm < 1e-13) {
                            break;
                        }

                        for (size_t n = 0; n < nt; n++) {
                            const size_t ns = slices[n].n_space;
                            condensers[n].factor(&slices[n], st, &y_stages[st_off[n]], p, dtau[n] * T, true);
                            std::vector<double> rhs_n(st * ns), dk_n(st * ns);
                            for (size_t i = 0; i < st * ns; i++) {
                                rhs_n[i] = -G[st_off[n] + i];
                            }
                            condensers[n].solveLocalStages(rhs_n.data(), dk_n.data(), true);
                            memcpy(&b_Y[end_off[n]], &dk_n[(st - 1) * ns], ns * sizeof(double));
                        }

                        std::vector<double> y_end(total_end);
                        for (size_t n = 0; n < nt; n++) {
                            const size_t ns = slices[n].n_space;
                            memcpy(&y_end[end_off[n]], &y_stages[st_off[n] + (st - 1) * ns], ns * sizeof(double));
                        }
                        precond.update(nt, slices.data(), condensers.data(), y_end.data(), dtau.data(), T, p, 1.0);

                        auto A_op = [&](const RP(double) x, RP(double) y, size_t) -> int {
                            for (size_t n = 0; n < nt; n++) {
                                const size_t ns = slices[n].n_space;
                                const size_t prev = (n + nt - 1) % nt;
                                condensers[n].applyCondensedC(&x[end_off[prev]], transfers[n], &y[end_off[n]], true);
                                for (size_t i = 0; i < ns; i++) {
                                    y[end_off[n] + i] = x[end_off[n] + i] - y[end_off[n] + i];
                                }
                            }
                            return 0;
                        };
                        auto M_op = [&](const RP(double) r, RP(double) z, size_t) -> int {
                            precond.apply(r, z);
                            return 0;
                        };
                        int gm_iters = 0;
                        (void)TWIST::Krylov::gmres(A_op, M_op, total_end, sol_Y.data(), b_Y.data(), weights_end.data(), gmres_work.data(), 40, 80, 1e-12, 1e-14, &gm_iters, false);

                        for (size_t n = 0; n < nt; n++) {
                            const size_t ns = slices[n].n_space;
                            const size_t prev = (n + nt - 1) % nt;
                            std::vector<double> rhs_n(st * ns), dk_n(st * ns), dy_in(ns), B_dy(ns), mwork(node * nstages);
                            transfers[n].apply(&sol_Y[end_off[prev]], dy_in.data());
                            slices[n].applyMass(dy_in.data(), B_dy.data(), 1.0, 0.0, mwork.data());
                            for (size_t j = 0; j < st; j++) {
                                for (size_t i = 0; i < ns; i++) {
                                    rhs_n[j * ns + i] = -G[st_off[n] + j * ns + i] + B_dy[i];
                                }
                            }
                            condensers[n].solveLocalStages(rhs_n.data(), dk_n.data(), true);
                            for (size_t i = 0; i < st * ns; i++) {
                                y_stages[st_off[n] + i] += dk_n[i];
                            }
                        }
                    }

                    double max_end_err = 0.0;
                    double max_alg_err = 0.0;
                    for (size_t n = 0; n < nt; n++) {
                        const size_t ns = slices[n].n_space;
                        const double *y_end_n = &y_stages[st_off[n] + (st - 1) * ns];
                        const double *y_ex_n = &y_ex_stages[st_off[n] + (st - 1) * ns];
                        for (size_t i = 0; i < ns; i++) {
                            max_end_err = std::max(max_end_err, std::abs(y_end_n[i] - y_ex_n[i]));
                        }
                        const double *y_st0 = &y_stages[st_off[n]];
                        std::vector<double> r_sp(ns), yp(ns);
                        slices[n].evaluateResidual(y_st0, p, r_sp.data(), yp.data());
                        const size_t nsub = slices[n].nSub();
                        for (size_t k = 0; k < nsub; k++) {
                            for (size_t j = 0; j <= nstages; j++) {
                                const size_t idx_v = (k * (nstages + 1) + j) * node + 0;
                                max_alg_err = std::max(max_alg_err, std::abs(r_sp[idx_v] + f_man_stages[st_off[n] + idx_v]));
                            }
                        }
                        for (size_t d = 0; d < node; d++) {
                            max_alg_err = std::max(max_alg_err, std::abs(r_sp[nsub * (nstages + 1) * node + d]));
                        }
                    }
                    errors.push_back(max_end_err);
                    fmt::println("dG({}) Nt={:2d}: endpoint err={:.3e}, alg err={:.3e}", st - 1, nt, max_end_err, max_alg_err);
                    TWIST_TEST_CHECK(max_alg_err < 1e-12);
                }

                const double order1 = std::log2(errors[0] / errors[1]);
                const double order2 = std::log2(errors[1] / errors[2]);
                const double expected_order = (double)(2 * st - 1);
                fmt::println("dG({}) observed orders: {:.2f}, {:.2f} (expected {:.1f})", st - 1, order1, order2, expected_order);
                if (errors[1] > 1e-9) {
                    TWIST_TEST_CHECK(order1 >= expected_order - 0.35);
                }
                else {
                    TWIST_TEST_CHECK(errors[2] < 1e-10);
                }
                if (errors[2] > 1e-9) {
                    TWIST_TEST_CHECK(order2 >= expected_order - 0.35);
                }
            }
        }

        // Verify RealSchurSpaceTimePrecond GMRES on a strongly unstable periodic BVP (|mu_max| > 1e10)
        // and verify computeCondensedMatrix matches applyCondensedC column-by-column
        void test_unstable_bvp_and_condensed_matrix(TestContext &)
        {
            const size_t node = 3;
            const size_t nstages = 8;
            const size_t nt = 24;
            const size_t st = 3;
            const double L0 = 1.0;
            const double T_unst = 1.0;
            const double p_unst[4] = { 1.2, 25.0, 2.0 * M_PI, 1.0 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };

            auto f_unst = [](const double *z, const double *pp, double *out) {
                const double v = z[0], r = z[1], w = z[2];
                const double c = pp[0], gr = pp[1], om = pp[2], sps = pp[3];
                const double f1 = gr * v - om * w;
                const double f2 = om * v - 2.0 * w;
                out[0] = sps * r;
                out[1] = sps * (c * r - f1) / Models::MFG_RD_D;
                out[2] = sps * f2 / c;
            };
            auto fj_unst = [](const double *, const double *pp, double *out) {
                const double c = pp[0], gr = pp[1], om = pp[2], sps = pp[3];
                out[0] = 0.0;
                out[1] = sps;
                out[2] = 0.0;
                out[3] = -sps * gr / Models::MFG_RD_D;
                out[4] = sps * c / Models::MFG_RD_D;
                out[5] = sps * om / Models::MFG_RD_D;
                out[6] = sps * om / c;
                out[7] = 0.0;
                out[8] = -sps * 2.0 / c;
            };

            std::vector<TWIST::Modulating::SpatialSlice> slices(nt);
            std::vector<TWIST::Modulating::SparseDenseOutputOp> transfers(nt);
            std::vector<TWIST::Modulating::SubintervalCondenser> condensers(nt);
            std::vector<double> dtau(nt, 1.0 / (double)nt);

            for (size_t n = 0; n < nt; n++) {
                const size_t nn = 10;
                std::vector<double> t_sp(nn);
                for (size_t i = 0; i < nn; i++) {
                    t_sp[i] = (double)i / (double)(nn - 1);
                }
                slices[n].init(nstages, node, nn, t_sp.data(), +f_unst, +fj_unst, Models::mfg_rd_pjac, diff, 2.0 * L0);
                slices[n].updateMassMatrices(p_unst[0], p_unst[3]);
            }
            for (size_t n = 0; n < nt; n++) {
                transfers[n].build(slices[(n + nt - 1) % nt], slices[n]);
            }

            const size_t ns = slices[0].n_space;
            const size_t total_end = nt * ns;
            std::vector<double> y_stages(nt * st * ns, 0.0), y_end(total_end, 0.0), weights_end(total_end);
            for (size_t n = 0; n < nt; n++) {
                slices[n].fillQuadratureWeights(&weights_end[n * ns], true);
                for (size_t i = 0; i < ns; i++) {
                    weights_end[n * ns + i] *= dtau[n];
                }
                condensers[n].factor(&slices[n], st, &y_stages[n * st * ns], p_unst, dtau[n] * T_unst, true);
            }

            TWIST::Modulating::RealSchurSpaceTimePrecond precond;
            precond.update(nt, slices.data(), condensers.data(), y_end.data(), dtau.data(), T_unst, p_unst, 0.55);

            std::vector<double> x_true(total_end), b_Y(total_end), x_sol(total_end, 0.0);
            for (size_t n = 0; n < nt; n++) {
                const double tau_e = (double)(n + 1) / (double)nt;
                eval_exact_slice(slices[n], L0, p_unst[3], tau_e, &x_true[n * ns], nullptr);
            }
            auto A_op = [&](const RP(double) x, RP(double) y, size_t) -> int {
                for (size_t n = 0; n < nt; n++) {
                    const size_t prev = (n + nt - 1) % nt;
                    condensers[n].applyCondensedC(&x[prev * ns], transfers[n], &y[n * ns], true);
                    for (size_t i = 0; i < ns; i++) {
                        y[n * ns + i] = x[n * ns + i] - y[n * ns + i];
                    }
                }
                return 0;
            };
            auto M_op = [&](const RP(double) r, RP(double) z, size_t) -> int {
                precond.apply(r, z);
                return 0;
            };
            A_op(x_true.data(), b_Y.data(), total_end);
            int gm_iters = 0;
            std::vector<double> gwork(TWIST::Krylov::gmres_lwork(total_end, 40));
            const int status = TWIST::Krylov::gmres(A_op, M_op, total_end, x_sol.data(), b_Y.data(), weights_end.data(), gwork.data(), 40, 40, 1e-9, 1e-12, &gm_iters, false);

            double max_err = 0.0;
            for (size_t i = 0; i < total_end; i++) {
                max_err = std::max(max_err, std::abs(x_sol[i] - x_true[i]));
            }
            fmt::println("Unstable periodic BVP (mu_max ~ 7.2e10): GMRES status={}, iters={}, err={:.3e}", status, gm_iters, max_err);
            TWIST_TEST_CHECK(status == 0);
            TWIST_TEST_CHECK(gm_iters < 15);
            TWIST_TEST_CHECK(max_err < 1e-8);

            std::vector<double> C_mat(ns * ns), e_col(ns, 0.0), ref_col(ns, 0.0);
            condensers[0].computeCondensedMatrix(transfers[0], C_mat.data());
            double max_cmat_err = 0.0;
            for (size_t j = 0; j < ns; j += 5) {
                e_col[j] = 1.0;
                condensers[0].applyCondensedC(e_col.data(), transfers[0], ref_col.data(), true);
                e_col[j] = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    max_cmat_err = std::max(max_cmat_err, std::abs(C_mat[j * ns + i] - ref_col[i]));
                }
            }
            fmt::println("computeCondensedMatrix vs applyCondensedC max err = {:.3e}", max_cmat_err);
            TWIST_TEST_CHECK(max_cmat_err < 1e-11);
        }
    } // namespace

    TestSuite make_spacetime_dg_suite()
    {
        return TestSuite{
            "spacetime_dg",
            "Space-time dG(q) mass operators, superconvergent temporal orders, and unstable periodic BVP",
            {
            { "sparse_mass_ops", test_sparse_mass_ops, false },
            { "radau_dg_tables", test_radau_dg_tables, false },
            { "temporal_order_and_mesh_jumps", test_temporal_order_and_mesh_jumps, false },
            { "unstable_bvp_and_condensed_matrix", test_unstable_bvp_and_condensed_matrix, false },
            },
        };
    }
} // namespace TWIST::Tests
