#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "pulse/projection_bc.h"
#include "pulse_test_helpers.h"
#include "suites.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace TWIST::Tests
{
    namespace PulseTests
    {
        namespace
        {
            // Model 1: 3D synthetic traveling-wave system with moving equilibrium
            inline double m1_r(const double mu)
            {
                return 0.3 * mu + 0.1 * mu * mu;
            }
            inline double m1_rp(const double mu)
            {
                return 0.3 + 0.2 * mu;
            }

            void m1_func(const double *z, const double *p, double *out)
            {
                const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
                const double u = z[0] - m1_r(mu);
                const double w = z[1];
                const double v = z[2] - mu;
                out[0] = sps * w;
                out[1] = sps * (c * w + u + 0.4 * u * u - 0.5 * v + 0.3 * u * v);
                out[2] = sps * (-(1.08 + 0.2 * gamma + 0.1 * mu) * v + 0.4 * u + 0.2 * v * v - 0.15 * u * w);
            }

            void m1_fjac(const double *z, const double *p, double *out)
            {
                const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
                const double u = z[0] - m1_r(mu);
                const double w = z[1];
                const double v = z[2] - mu;
                out[0] = 0.0;
                out[1] = sps * 1.0;
                out[2] = 0.0;

                out[3] = sps * (1.0 + 0.8 * u + 0.3 * v);
                out[4] = sps * c;
                out[5] = sps * (-0.5 + 0.3 * u);

                out[6] = sps * (0.4 - 0.15 * w);
                out[7] = sps * (-0.15 * u);
                out[8] = sps * (-(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v);
            }

            void m1_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
            {
                const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
                const double u = z[0] - m1_r(mu);
                const double w = z[1];
                const double v = z[2] - mu;
                const double rp = m1_rp(mu);
                for (int q = 0; q < nparam; q++) {
                    const int pid = pmask[q];
                    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                    if (pid == 0) {
                        d1 = sps * w;
                    }
                    else if (pid == 1) {
                        d1 = sps * ((1.0 + 0.8 * u + 0.3 * v) * (-rp) + (-0.5 + 0.3 * u) * (-1.0));
                        d2 = sps * ((0.4 - 0.15 * w) * (-rp) + (-(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v) * (-1.0) - 0.1 * v);
                    }
                    else if (pid == 2) {
                        d2 = sps * (-0.2 * v);
                    }
                    else if (pid == 3) {
                        d0 = w;
                        d1 = c * w + u + 0.4 * u * u - 0.5 * v + 0.3 * u * v;
                        d2 = -(1.08 + 0.2 * gamma + 0.1 * mu) * v + 0.4 * u + 0.2 * v * v - 0.15 * u * w;
                    }
                    out[0 * nparam + q] = d0;
                    out[1 * nparam + q] = d1;
                    out[2 * nparam + q] = d2;
                }
            }

            void m1_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
            {
                const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
                const double u = z[0] - m1_r(mu);
                const double w = z[1];
                const double v = z[2] - mu;
                const double rp = m1_rp(mu);
                memset(out, 0, (size_t)nparam * 9 * sizeof(double));
                for (int q = 0; q < nparam; q++) {
                    double *blk = &out[(size_t)q * 9];
                    const int pid = pmask[q];
                    if (pid == 0) {
                        blk[4] = sps * 1.0;
                    }
                    else if (pid == 1) {
                        blk[3] = sps * (0.8 * (-rp) + 0.3 * (-1.0));
                        blk[5] = sps * (0.3 * (-rp));
                        blk[7] = sps * (-0.15 * (-rp));
                        blk[8] = sps * (0.4 * (-1.0) - 0.1);
                    }
                    else if (pid == 2) {
                        blk[8] = sps * (-0.2);
                    }
                    else if (pid == 3) {
                        blk[1] = 1.0;
                        blk[3] = 1.0 + 0.8 * u + 0.3 * v;
                        blk[4] = c;
                        blk[5] = -0.5 + 0.3 * u;
                        blk[6] = 0.4 - 0.15 * w;
                        blk[7] = -0.15 * u;
                        blk[8] = -(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v;
                    }
                }
            }

            void m1_fhess_vec(const double *z, const double *p, const double *vec, double *out)
            {
                (void)z;
                const double sps = p[3];
                out[0] = 0.0;
                out[1] = 0.0;
                out[2] = 0.0;

                out[3] = sps * (0.8 * vec[0] + 0.3 * vec[2]);
                out[4] = 0.0;
                out[5] = sps * (0.3 * vec[0]);

                out[6] = sps * (-0.15 * vec[1]);
                out[7] = sps * (-0.15 * vec[0]);
                out[8] = sps * (0.4 * vec[2]);
            }

            // Model 2: Complex-conjugate eigenvalue crossing family
            void m2_fjac(const double *z, const double *p, double *out)
            {
                (void)z;
                const double c = p[0], mu = p[1], sps = p[2];
                out[0] = sps * (-1.0);
                out[1] = sps * (1.0 + 0.2 * mu);
                out[2] = sps * (0.3 + 0.15 * mu);
                out[3] = sps * mu;
                out[4] = sps * (-1.0);
                out[5] = sps * (0.2 - 0.1 * mu);
                out[6] = sps * (0.1 * mu);
                out[7] = 0.0;
                out[8] = sps * (1.5 + 0.1 * c);
            }

            void m2_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
            {
                const double c = p[0], mu = p[1], sps = p[2];
                for (int q = 0; q < nparam; q++) {
                    const int pid = pmask[q];
                    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                    if (pid == 0) {
                        d2 = sps * 0.1 * z[2];
                    }
                    else if (pid == 1) {
                        d0 = sps * (0.2 * z[1] + 0.15 * z[2]);
                        d1 = sps * (z[0] - 0.1 * z[2]);
                        d2 = sps * 0.1 * z[0];
                    }
                    else if (pid == 2) {
                        d0 = -z[0] + (1.0 + 0.2 * mu) * z[1] + (0.3 + 0.15 * mu) * z[2];
                        d1 = mu * z[0] - z[1] + (0.2 - 0.1 * mu) * z[2];
                        d2 = 0.1 * mu * z[0] + (1.5 + 0.1 * c) * z[2];
                    }
                    out[0 * nparam + q] = d0;
                    out[1 * nparam + q] = d1;
                    out[2 * nparam + q] = d2;
                }
            }

            void m2_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
            {
                (void)z;
                const double c = p[0], mu = p[1], sps = p[2];
                memset(out, 0, (size_t)nparam * 9 * sizeof(double));
                for (int q = 0; q < nparam; q++) {
                    double *blk = &out[(size_t)q * 9];
                    const int pid = pmask[q];
                    if (pid == 0) {
                        blk[8] = sps * 0.1;
                    }
                    else if (pid == 1) {
                        blk[1] = sps * 0.2;
                        blk[2] = sps * 0.15;
                        blk[3] = sps * 1.0;
                        blk[5] = sps * (-0.1);
                        blk[6] = sps * 0.1;
                    }
                    else if (pid == 2) {
                        blk[0] = -1.0;
                        blk[1] = 1.0 + 0.2 * mu;
                        blk[2] = 0.3 + 0.15 * mu;
                        blk[3] = mu;
                        blk[4] = -1.0;
                        blk[5] = 0.2 - 0.1 * mu;
                        blk[6] = 0.1 * mu;
                        blk[8] = 1.5 + 0.1 * c;
                    }
                }
            }

            void m2_fhess_vec(const double *, const double *, const double *, double *out)
            {
                memset(out, 0, 9 * sizeof(double));
            }
        } // namespace

        void test_analytical_jacobian_vs_fd(TestContext &)
        {
            constexpr size_t node = 3;
            constexpr size_t np = 4;
            const double L0 = 5.0;
            double p[np] = { 1.2, 0.5, 0.4, 1.3 };
            const int pmask[3] = { 0, 1, 3 };
            const double y0[node] = { m1_r(p[1]) + 0.08, -0.05, p[1] + 0.04 };
            const double yn[node] = { m1_r(p[1]) - 0.06, 0.07, p[1] - 0.03 };

            TWIST::Pulse::ProjectionBCWorkspace ws;
            ws.reserve(node, 3);
            double yhat[node] = { 0.0, 0.0, 0.0 };
            TWIST_TEST_CHECK_MSG(ws.refineEquilibrium(m1_func, m1_fjac, p, yhat), "refineEquilibrium failed");
            ws.evaluateSubspaces(m1_fjac, yhat, p, p[3]);
            ws.commitReferenceBases();

            double BCp[3 * node] = { 0 };
            double dyhat[3 * node] = { 0 };
            ws.computeLinearizationBCp(m1_fjac, m1_pjac, m1_fpjac, m1_fhess_vec, y0, yn, yhat, p, pmask, 3, 3, BCp, dyhat);

            const double fd_h = 1e-6;
            double max_bcp_err = 0.0;
            for (int q = 0; q < 3; q++) {
                double pp[np], pm[np];
                memcpy(pp, p, sizeof(p));
                memcpy(pm, p, sizeof(p));
                pp[pmask[q]] += fd_h;
                pm[pmask[q]] -= fd_h;

                TWIST::Pulse::ProjectionBCWorkspace wsp = ws;
                double yp[node] = { yhat[0], yhat[1], yhat[2] };
                TWIST_TEST_CHECK_MSG(wsp.refineEquilibrium(m1_func, m1_fjac, pp, yp), "wsp refineEquilibrium");
                wsp.evaluateSubspaces(m1_fjac, yp, pp, pp[3]);
                double rp[node] = { 0 };
                wsp.computeResidualBC(y0, yn, yp, rp);

                TWIST::Pulse::ProjectionBCWorkspace wsm = ws;
                double ym[node] = { yhat[0], yhat[1], yhat[2] };
                TWIST_TEST_CHECK_MSG(wsm.refineEquilibrium(m1_func, m1_fjac, pm, ym), "wsm refineEquilibrium");
                wsm.evaluateSubspaces(m1_fjac, ym, pm, pm[3]);
                double rm[node] = { 0 };
                wsm.computeResidualBC(y0, yn, ym, rm);

                for (size_t i = 0; i < node; i++) {
                    const double fd = (rp[i] - rm[i]) / (2.0 * fd_h);
                    max_bcp_err = std::max(max_bcp_err, std::abs(BCp[q * node + i] - fd));
                }
            }
            TWIST_TEST_CHECK_MSG(max_bcp_err < 1e-9, fmt::format("ProjectionBC BCp mismatch: {:.3e}", max_bcp_err));

            constexpr size_t ncol = 6;
            constexpr size_t nnodes = 12;
            TWIST::Pulse::PulseCollocator col = build_pulse_collocator(ncol, m1_func, m1_fjac, m1_pjac, m1_fpjac, m1_fhess_vec, node, nnodes, np, p, L0, yhat, true, 0.0, 0.0, [&](double xi, double *dst) {
                dst[0] = m1_r(p[1]) + 0.1 * std::exp(-0.2 * xi * xi) + 0.05 * std::sin(0.3 * xi);
                dst[1] = 0.04 * std::cos(0.4 * xi);
                dst[2] = p[1] + 0.06 * std::tanh(0.25 * xi);
            });
            col.setContinuationParameter(1);
            col.updatePulseJacobianColmat();
            const size_t N = col.NUnknowns();
            const size_t nvar = N + 2;

            std::mt19937_64 rng(42);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            std::vector<double> x(nvar), r_mat(nvar, 0.0), r_p(nvar, 0.0), r_m(nvar, 0.0), yp_tmp(nvar, 0.0);
            for (size_t i = 0; i < nvar; i++) {
                x[i] = dist(rng);
            }
            col.pulseJacobianGemv(0.0, r_mat.data(), 1.0, x.data());

            double max_gemv_err = 0.0;
            {
                const double h = 1e-6;
                TWIST::Pulse::PulseCollocator colp(col), colm(col);
                colp.p()[col.pmask()[0]] += h * x[N];
                colp.p()[col.pmask()[1]] += h * x[N + 1];
                colm.p()[col.pmask()[0]] -= h * x[N];
                colm.p()[col.pmask()[1]] -= h * x[N + 1];
                for (size_t i = 0; i < N; i++) {
                    colp.y()[i] += h * x[i];
                    colm.y()[i] -= h * x[i];
                }
                colp.updatePulseJacobianColmat();
                colm.updatePulseJacobianColmat();
                colp.evaluatePulseResidual(r_p.data(), yp_tmp.data());
                colm.evaluatePulseResidual(r_m.data(), yp_tmp.data());
                for (size_t i = 0; i < nvar; i++) {
                    const double fd = (r_p[i] - r_m[i]) / (2.0 * h);
                    max_gemv_err = std::max(max_gemv_err, std::abs(r_mat[i] - fd));
                }
            }
            TWIST_TEST_CHECK_MSG(max_gemv_err < 1e-8, fmt::format("ColMat::Matrix::gemv mismatch: {:.3e}", max_gemv_err));

            col.generateNullspace();
            const size_t nvar3 = N + 3;
            std::vector<double> x3(nvar3), mat3(nvar3, 0.0), rp3(nvar3, 0.0), rm3(nvar3, 0.0), yp3(nvar3, 0.0);
            for (size_t i = 0; i < nvar3; i++) {
                x3[i] = dist(rng);
            }
            x3[N + 2] = 1.0;
            col.updatePulseJacobianColmat(col.nullspace());
            col.pulseJacobianGemv(0.0, mat3.data(), 1.0, x3.data());
            {
                const double h = 1e-6;
                TWIST::Pulse::PulseCollocator cp(col), cm(col);
                for (int q = 0; q < 3; q++) {
                    cp.p()[col.pmask()[q]] += h * x3[N + q];
                    cm.p()[col.pmask()[q]] -= h * x3[N + q];
                }
                for (size_t i = 0; i < N; i++) {
                    cp.y()[i] += h * x3[i];
                    cm.y()[i] -= h * x3[i];
                }
                cp.updatePulseJacobianColmat(col.nullspace());
                cm.updatePulseJacobianColmat(col.nullspace());
                cp.evaluatePulseResidual(rp3.data(), yp3.data());
                cm.evaluatePulseResidual(rm3.data(), yp3.data());
                double max_cont_err = 0.0;
                for (size_t i = 0; i < nvar3 - 1; i++) {
                    const double fd = (rp3[i] - rm3[i]) / (2.0 * h);
                    max_cont_err = std::max(max_cont_err, std::abs(mat3[i] - fd));
                }
                TWIST_TEST_CHECK_MSG(max_cont_err < 1e-8, fmt::format("cont mu ColMat::Matrix mismatch: {:.3e}", max_cont_err));
            }

            std::vector<double> rhs(nvar3), sol(nvar3), res(nvar3);
            for (size_t i = 0; i < nvar3; i++) {
                rhs[i] = dist(rng);
            }
            col.pulseJacobianSolve(rhs.data(), sol.data());
            memcpy(res.data(), rhs.data(), nvar3 * sizeof(double));
            col.pulseJacobianGemv(1.0, res.data(), -1.0, sol.data());
            const double berr = norminf(res.data(), nvar3) / (1.0 + norminf(rhs.data(), nvar3));
            TWIST_TEST_CHECK_MSG(berr < 1e-13, fmt::format("ColMat::Matrix::solve backward error too large: {:.3e}", berr));
        }

        void test_complex_conjugate_crossing(TestContext &)
        {
            constexpr size_t node = 3;
            constexpr size_t np = 3;
            const double yhat[node] = { 0.0, 0.0, 0.0 };
            const double mus[5] = { -0.2, -0.05, 0.0, 0.05, 0.2 };

            TWIST::Pulse::ProjectionBCWorkspace ws_anchor;
            ws_anchor.reserve(node, 1);
            double p0[np] = { 0.3, mus[0], 1.1 };
            ws_anchor.evaluateSubspaces(m2_fjac, yhat, p0, p0[2]);
            ws_anchor.commitReferenceBases();
            TWIST_TEST_CHECK_MSG(ws_anchor.m_ns == 2 && ws_anchor.m_nu == 1, "Expected ns=2, nu=1");

            const int pmask[1] = { 1 };
            const double fd_h = 1e-6;
            double max_inv_res = 0.0;
            double max_deriv_err = 0.0;

            for (double mu : mus) {
                double p[np] = { 0.3, mu, 1.1 };
                TWIST::Pulse::ProjectionBCWorkspace ws = ws_anchor;
                ws.evaluateSubspaces(m2_fjac, yhat, p, p[2]);

                double B_col[9];
                m2_fjac(yhat, p, B_col);
                for (int r = 0; r < 9; r++) {
                    B_col[r] /= p[2];
                }
                double BQs[6] = { 0 };
                for (int c = 0; c < 2; c++) {
                    for (int i = 0; i < 3; i++) {
                        for (int j = 0; j < 3; j++) {
                            BQs[c * 3 + i] += B_col[j * 3 + i] * ws.m_Qs[c * 3 + j];
                        }
                    }
                }
                for (int c = 0; c < 2; c++) {
                    double p0c = 0.0, p1c = 0.0;
                    for (int i = 0; i < 3; i++) {
                        p0c += ws.m_Qs[0 * 3 + i] * BQs[c * 3 + i];
                        p1c += ws.m_Qs[1 * 3 + i] * BQs[c * 3 + i];
                    }
                    for (int i = 0; i < 3; i++) {
                        const double rem = BQs[c * 3 + i] - p0c * ws.m_Qs[0 * 3 + i] - p1c * ws.m_Qs[1 * 3 + i];
                        max_inv_res = std::max(max_inv_res, std::abs(rem));
                    }
                }

                for (int j = 0; j < 3; j++) {
                    double y0[3] = { 0.0, 0.0, 0.0 };
                    double yn[3] = { 0.0, 0.0, 0.0 };
                    y0[j] = 1.0;
                    yn[j] = 1.0;

                    double BCp[3] = { 0 }, dyhat[3] = { 0 };
                    ws.computeLinearizationBCp(m2_fjac, m2_pjac, m2_fpjac, m2_fhess_vec, y0, yn, yhat, p, pmask, 1, 2, BCp, dyhat);

                    double pp[np] = { 0.3, mu + fd_h, 1.1 };
                    double pm[np] = { 0.3, mu - fd_h, 1.1 };
                    TWIST::Pulse::ProjectionBCWorkspace wsp = ws_anchor;
                    TWIST::Pulse::ProjectionBCWorkspace wsm = ws_anchor;
                    wsp.evaluateSubspaces(m2_fjac, yhat, pp, pp[2]);
                    wsm.evaluateSubspaces(m2_fjac, yhat, pm, pm[2]);
                    double rp[3] = { 0 }, rm[3] = { 0 };
                    wsp.computeResidualBC(y0, yn, yhat, rp);
                    wsm.computeResidualBC(y0, yn, yhat, rm);

                    for (size_t k = 0; k < 3; k++) {
                        const double fd = (rp[k] - rm[k]) / (2.0 * fd_h);
                        max_deriv_err = std::max(max_deriv_err, std::abs(BCp[k] - fd));
                    }
                }
            }
            TWIST_TEST_CHECK_MSG(max_inv_res < 1e-13, fmt::format("Subspace invariance failed: {:.3e}", max_inv_res));
            TWIST_TEST_CHECK_MSG(max_deriv_err < 1e-9, fmt::format("Complex-conjugate crossing smoothness failed: {:.3e}", max_deriv_err));
        }
    } // namespace PulseTests

    TestSuite make_pulse_suite()
    {
        return TestSuite{
            "pulse",
            "Traveling-pulse projection BCs, synthetic homoclinic benchmarks, and compiled model regressions",
            {
            { "analytical_jacobian_vs_fd", PulseTests::test_analytical_jacobian_vs_fd, false },
            { "complex_conjugate_crossing", PulseTests::test_complex_conjugate_crossing, false },
            { "exact_sech2_pulse", PulseTests::test_exact_sech2_pulse, false },
            { "moving_equilibrium_continuation", PulseTests::test_moving_equilibrium_continuation, false },
            { "stiff_asymmetric_auto_init", PulseTests::test_stiff_asymmetric_auto_init, false },
            { "saddle_focus_auto_init", PulseTests::test_saddle_focus_auto_init, false },
            { "spectra_poschl_teller_exact", PulseTests::test_spectra_poschl_teller_exact, false },
            { "spectra_solver_strategies", PulseTests::test_spectra_solver_strategies, false },
            { "spectra_fhn_fast_vs_slow_fold", PulseTests::test_spectra_fhn_fast_vs_slow_fold, false },
            { "spectra_postprocess_hdf5", PulseTests::test_spectra_postprocess_hdf5, false },
            { "compiled_fhn_and_perf", PulseTests::test_compiled_fhn_and_perf, false },
            { "radau_ivp_initialization", PulseTests::test_radau_ivp_initialization, false },
            { "compiled_br_lca_end_to_end", PulseTests::test_compiled_br_lca_end_to_end, false },
            { "compiled_tp06_end_to_end", PulseTests::test_compiled_tp06_end_to_end, false },
            { "compiled_tnnp_full_end_to_end", PulseTests::test_compiled_tnnp_full_end_to_end, false },
            { "compiled_ap_multidiff_pulse", PulseTests::test_compiled_ap_multidiff_pulse, false },
            },
        };
    }
} // namespace TWIST::Tests

#endif // TWIST_INCLUDE_TRAVELING_PULSE
