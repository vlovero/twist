#include "krylov/gmres.h"
#include "krylov/periodic_krylov_schur.h"
#include "modulating/floquet.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "suites.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        constexpr double KS_D = 0.02;

        void ks_func(const double *z, const double *p, double *out)
        {
            const double v = z[0], r = z[1], w = z[2];
            const double c = p[0], growth = p[1], decay_w = p[2], sps = p[3];
            const double f1 = growth * v;
            const double f2 = -decay_w * w;
            out[0] = sps * r;
            out[1] = sps * (c * r - f1) / KS_D;
            out[2] = sps * f2 / c;
        }

        void ks_fjac(const double *, const double *p, double *out)
        {
            const double c = p[0], growth = p[1], decay_w = p[2], sps = p[3];
            out[0] = 0.0;
            out[1] = sps;
            out[2] = 0.0;
            out[3] = -sps * growth / KS_D;
            out[4] = sps * c / KS_D;
            out[5] = 0.0;
            out[6] = 0.0;
            out[7] = 0.0;
            out[8] = -sps * decay_w / c;
        }

        void ks_pjac(const double *, const double *, const int *, const int, double *out)
        {
            out[0] = 0.0;
        }

        void test_gmres_cgs2_dgks(TestContext &)
        {
            constexpr size_t N = 120;
            std::vector<double> A(N * N, 0.0), invD(N, 0.0), wts(N), x(N), x_true(N), b(N), res(N);
            for (size_t j = 0; j < N; j++) {
                const double diag = 2.0 + 0.5 * (double)j;
                A[j * N + j] = diag;
                invD[j] = 1.0 / diag;
                if (j + 1 < N) {
                    A[(j + 1) * N + j] = 0.8 * std::sin(0.3 * (double)j);
                }
                if (j > 0) {
                    A[(j - 1) * N + j] = -0.35;
                }
                wts[j] = 0.5 + 2.0 * std::pow(std::sin(0.11 * (double)j), 2);
                x_true[j] = std::cos(0.17 * (double)j) + 0.1 * (double)j / (double)N;
            }
            auto A_op = [&](const RP(double) v, RP(double) out, size_t n) -> int {
                for (size_t i = 0; i < n; i++) {
                    double s = 0.0;
                    for (size_t j = 0; j < n; j++) {
                        s += A[j * n + i] * v[j];
                    }
                    out[i] = s;
                }
                return 0;
            };
            auto M_op = [&](const RP(double) r_in, RP(double) z_out, size_t n) -> int {
                for (size_t i = 0; i < n; i++) {
                    z_out[i] = invD[i] * r_in[i];
                }
                return 0;
            };
            A_op(x_true.data(), b.data(), N);

            std::vector<double> work(TWIST::Krylov::gmres_lwork(N, 60));
            auto rel_w_err = [&]() -> double {
                A_op(x.data(), res.data(), N);
                double n2 = 0.0, b2 = 0.0;
                for (size_t i = 0; i < N; i++) {
                    const double d = res[i] - b[i];
                    n2 += wts[i] * d * d;
                    b2 += wts[i] * b[i] * b[i];
                }
                return std::sqrt(n2 / b2);
            };

            std::fill(x.begin(), x.end(), 0.0);
            int it1 = 0;
            const int st1 = TWIST::Krylov::gmres(A_op, M_op, N, x.data(), b.data(), wts.data(), work.data(), 60, 120, 1e-12, 1e-13, &it1, false, true);
            const double e1 = rel_w_err();
            TWIST_TEST_CHECK(st1 == 0);
            TWIST_TEST_CHECK(e1 < 1e-11);

            std::fill(x.begin(), x.end(), 0.0);
            int it2 = 0;
            const int st2 = TWIST::Krylov::gmres(A_op, M_op, N, x.data(), b.data(), wts.data(), work.data(), 60, 120, 1e-6, 1e-13, &it2, false, false);
            const double e2 = rel_w_err();
            TWIST_TEST_CHECK(st2 == 0);
            TWIST_TEST_CHECK(e2 < 1e-5);

            for (size_t i = 0; i < N; i++) {
                x[i] = 0.3 * x_true[i];
            }
            int it3 = 0;
            const int st3 = TWIST::Krylov::gmres(A_op, M_op, N, x.data(), b.data(), nullptr, work.data(), 60, 120, 1e-12, 1e-13, &it3, false, true);
            const double e3 = rel_w_err();
            TWIST_TEST_CHECK(st3 == 0);
            TWIST_TEST_CHECK(e3 < 1e-11);
            fmt::println("GMRES CGS2/DGKS: it1={} (err={:.2e}), it2={} (err={:.2e}), it3={} (err={:.2e})", it1, e1, it2, e2, it3, e3);
        }

        void test_fgmres_and_recycling(TestContext &)
        {
            const size_t n = 48;
            std::vector<double> A(n * n, 0.0), M_diag(n, 1.0), wts(n, 1.0);
            for (size_t i = 0; i < n; i++) {
                const double diag = (i < 3) ? (0.01 * (double)(i + 1)) : (1.0 + 0.1 * (double)(i - 3));
                A[i * n + i] = diag;
                M_diag[i] = (i < 3) ? 1.0 : diag;
                if (i + 1 < n) {
                    A[(i + 1) * n + i] = 0.25;
                }
                wts[i] = 1.0 + 0.5 * std::sin((double)i);
            }
            std::vector<double> b1(n), b2(n);
            for (size_t i = 0; i < n; i++) {
                b1[i] = std::cos(0.3 * (double)i) + ((i < 3) ? 5.0 : 0.2);
                b2[i] = std::sin(0.2 * (double)i) + ((i < 3) ? 4.0 : 0.3);
            }

            auto A_op = [&](const RP(double) x, RP(double) y, size_t nn, double) -> int {
                for (size_t r = 0; r < nn; r++) {
                    double s = 0.0;
                    for (size_t c = 0; c < nn; c++) {
                        s += A[c * nn + r] * x[c];
                    }
                    y[r] = s;
                }
                return 0;
            };
            auto M_op = [&](const RP(double) r, RP(double) z, size_t nn, double tol) -> int {
                const double t_eff = (tol > 0.0) ? tol : 1e-12;
                for (size_t i = 0; i < nn; i++) {
                    const double jitter = 1.0 + std::min(0.05, 100.0 * t_eff) * std::sin((double)i * 1.7);
                    z[i] = (r[i] / M_diag[i]) * jitter;
                }
                return 0;
            };

            auto rel_res = [&](const std::vector<double> &x, const std::vector<double> &b) -> double {
                std::vector<double> ax(n);
                A_op(x.data(), ax.data(), n, 1e-15);
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < n; i++) {
                    num += wts[i] * (b[i] - ax[i]) * (b[i] - ax[i]);
                    den += wts[i] * b[i] * b[i];
                }
                return std::sqrt(num / den);
            };

            const int restart = 12;
            const int maxiter = 120;
            int nit_gm = 0, nit_fgm = 0, nit_lgm1 = 0, nit_lgm2 = 0, nit_gc1 = 0, nit_gc2 = 0;
            std::vector<double> x_gm(n, 0.0), x_fgm(n, 0.0), x_lgm1(n, 0.0), x_lgm2(n, 0.0), x_gc1(n, 0.0), x_gc2(n, 0.0);
            std::vector<double> wk(TWIST::Krylov::fgmres_lwork(n, restart, 4));
            TWIST::Krylov::GmresRecycleState rec_lgm, rec_gc;

            const int st_gm = TWIST::Krylov::fgmres(A_op, M_op, n, x_gm.data(), b2.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_gm, TWIST::Krylov::KrylovMethod::GMRES, nullptr, 0, true, 1e-12);
            const int st_fgm = TWIST::Krylov::fgmres(A_op, M_op, n, x_fgm.data(), b1.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_fgm, TWIST::Krylov::KrylovMethod::FGMRES, nullptr, 0, true, 1e-12);
            const int st_lgm1 = TWIST::Krylov::fgmres(A_op, M_op, n, x_lgm1.data(), b1.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_lgm1, TWIST::Krylov::KrylovMethod::LGMRES, &rec_lgm, 4, true, 1e-12);
            const int st_lgm2 = TWIST::Krylov::fgmres(A_op, M_op, n, x_lgm2.data(), b2.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_lgm2, TWIST::Krylov::KrylovMethod::LGMRES, &rec_lgm, 4, false, 1e-12);
            const int st_gc1 = TWIST::Krylov::fgmres(A_op, M_op, n, x_gc1.data(), b1.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_gc1, TWIST::Krylov::KrylovMethod::GCRODR, &rec_gc, 4, true, 1e-12);
            const int st_gc2 = TWIST::Krylov::fgmres(A_op, M_op, n, x_gc2.data(), b2.data(), wts.data(), wk.data(), restart, maxiter, 1e-11, 1e-14, &nit_gc2, TWIST::Krylov::KrylovMethod::GCRODR, &rec_gc, 4, false, 1e-12);

            const double rr_gm = rel_res(x_gm, b2);
            const double rr_fgm = rel_res(x_fgm, b1);
            const double rr_lgm2 = rel_res(x_lgm2, b2);
            const double rr_gc1 = rel_res(x_gc1, b1);
            const double rr_gc2 = rel_res(x_gc2, b2);

            fmt::println("iters: gm={} (res={:.2e}), fgm={} (res={:.2e}), lgm=({},{}, res={:.2e}), gcrodr=({},{}, res1={:.2e}, res2={:.2e})", nit_gm, rr_gm, nit_fgm, rr_fgm, nit_lgm1, nit_lgm2, rr_lgm2, nit_gc1, nit_gc2, rr_gc1, rr_gc2);
            TWIST_TEST_CHECK(st_gm == 0 && rr_gm < 1e-10);
            TWIST_TEST_CHECK(st_fgm == 0 && rr_fgm < 1e-10);
            TWIST_TEST_CHECK(st_lgm1 == 0 && st_lgm2 == 0 && rr_lgm2 < 1e-10);
            TWIST_TEST_CHECK(st_gc1 == 0 && st_gc2 == 0 && rr_gc1 < 1e-10 && rr_gc2 < 1e-10);
            TWIST_TEST_CHECK(nit_gc2 < nit_gm);
        }

        // Synthetic periodic matrix product C_{p-1} * ... * C_0 with extreme dynamic range (|mu_max| = 1e12)
        void test_periodic_ks_synthetic(TestContext &)
        {
            const size_t p = 16;
            const size_t dim = 30;
            const size_t nsub = 16;
            const size_t neig = 6;

            std::vector<std::vector<double>> mats(p, std::vector<double>(dim * dim, 0.0));
            const double factor_huge = std::pow(1e12, 1.0 / (double)p);
            const double theta_step = 0.7 / (double)p;
            const double flip_mag = std::pow(0.8, 1.0 / (double)p);

            for (size_t n = 0; n < p; n++) {
                double *M = mats[n].data();
                M[0 * dim + 0] = factor_huge;
                M[1 * dim + 1] = 1.0;
                const double cs = std::cos(theta_step), sn = std::sin(theta_step);
                M[2 * dim + 2] = cs;
                M[3 * dim + 2] = -sn;
                M[2 * dim + 3] = sn;
                M[3 * dim + 3] = cs;
                M[4 * dim + 4] = (n == 0) ? -flip_mag : flip_mag;
                for (size_t i = 5; i < 10; i++) {
                    M[i * dim + i] = 0.1 * (double)(10 - i);
                }
                for (size_t i = 0; i < 9; i++) {
                    if (i == 2) {
                        continue;
                    }
                    M[(i + 1) * dim + i] += 0.05 * std::sin((double)(n + 1) * (double)(i + 1));
                }
            }

            std::vector<size_t> dims(p, dim);
            auto apply_op = [&](size_t n, const double *v_in, double *v_out) {
                const double *M = mats[n].data();
                for (size_t i = 0; i < dim; i++) {
                    double acc = 0.0;
                    for (size_t j = 0; j < dim; j++) {
                        acc += M[j * dim + i] * v_in[j];
                    }
                    v_out[i] = acc;
                }
            };

            TWIST::Krylov::PeriodicKSResult res;
            {
                std::vector<double> H_copy(p * dim * dim), Z_copy(p * dim * dim), wr_d(dim), wi_d(dim);
                std::vector<double *> Hp(p), Zp(p);
                for (size_t n = 0; n < p; n++) {
                    Hp[n] = H_copy.data() + n * dim * dim;
                    Zp[n] = Z_copy.data() + n * dim * dim;
                    std::copy(mats[n].begin(), mats[n].end(), Hp[n]);
                }
                TWIST::Krylov::periodic_real_schur(p, dim, Hp.data(), Zp.data(), wr_d.data(), wi_d.data());
            }
            TWIST::Krylov::periodic_krylov_schur(apply_op, p, dims.data(), nullptr, neig, nsub, res, 1e-12, true, 42, 60);

            std::vector<std::complex<double>> eigs;
            for (size_t i = 0; i < res.nconverged; i++) {
                eigs.emplace_back(res.wr[i], res.wi[i]);
            }
            auto closest_err = [&](std::complex<double> target) {
                double best = 1e30;
                for (const auto &e : eigs) {
                    best = std::min(best, std::abs(e - target));
                }
                return best;
            };

            const double err_huge = closest_err(std::complex<double>(1e12, 0.0)) / 1e12;
            const double err_one = closest_err(std::complex<double>(1.0, 0.0));
            const double err_ns = closest_err(std::complex<double>(std::cos(0.7), std::sin(0.7)));
            const double err_flip = closest_err(std::complex<double>(-0.8, 0.0));

            fmt::println("Synthetic Periodic KS: rel_err(1e12)={:.3e}, err(1)={:.3e}, err(NS)={:.3e}, err(-0.8)={:.3e}", err_huge, err_one, err_ns, err_flip);
            TWIST_TEST_CHECK(err_huge < 1e-12);
            TWIST_TEST_CHECK(err_one < 1e-11);
            TWIST_TEST_CHECK(err_ns < 1e-11);
            TWIST_TEST_CHECK(err_flip < 1e-11);
        }

        // Reaction-diffusion DAE condensed operator deflation and exact Floquet multipliers
        void test_periodic_ks_dae_floquet(TestContext &)
        {
            const size_t nt = 24;
            const size_t st = 3;
            const size_t node = 3;
            const size_t nstages = 8;
            const double L0 = 0.5;
            const double growth = KS_D * (4.0 * M_PI * M_PI);
            const double T_long = 35.0;
            const double decay_w = 1.0;
            const double c = 0.02;
            const double p[4] = { c, growth, decay_w, 1.0 };
            const diffusion_t diff = { { 0, KS_D } };

            std::vector<TWIST::Modulating::SpatialSlice> slices(nt);
            std::vector<TWIST::Modulating::SparseDenseOutputOp> transfers(nt);
            std::vector<TWIST::Modulating::SubintervalCondenser> condensers(nt);
            std::vector<double> dtau(nt, 1.0 / (double)nt);

            for (size_t n = 0; n < nt; n++) {
                const size_t nn = 10 + (n % 2);
                std::vector<double> t_sp(nn);
                for (size_t i = 0; i < nn; i++) {
                    t_sp[i] = (double)i / (double)(nn - 1);
                }
                slices[n].init(nstages, node, nn, t_sp.data(), ks_func, ks_fjac, ks_pjac, diff, 2.0 * L0);
                slices[n].updateMassMatrices(p[0], p[3]);
            }
            for (size_t n = 0; n < nt; n++) {
                transfers[n].build(slices[(n + nt - 1) % nt], slices[n]);
            }

            std::vector<size_t> dims(nt);
            std::vector<std::vector<double>> weights_buf(nt);
            std::vector<double *> weights(nt);
            for (size_t n = 0; n < nt; n++) {
                const size_t src_idx = (n + nt - 1) % nt;
                dims[n] = slices[src_idx].n_space;
                weights_buf[n].resize(dims[n]);
                weights[n] = weights_buf[n].data();
                slices[src_idx].fillQuadratureWeights(weights[n], true);
                std::vector<double> y_zero(st * slices[n].n_space, 0.0);
                condensers[n].factor(&slices[n], st, y_zero.data(), p, dtau[n] * T_long, true);
            }

            // Verify infinite DAE mode deflation directly: B_M * v_alg = 0 => C_n * v_alg == 0
            {
                const size_t d0 = dims[0];
                std::vector<double> v_alg(d0, 0.0), v_out(slices[0].n_space, 1.0);
                for (size_t q = 0; q < d0 / node; q++) {
                    v_alg[q * node + 1] = std::cos(0.3 * (double)(q + 1));
                }
                condensers[0].applyCondensedC(v_alg.data(), transfers[0], v_out.data(), true);
                double max_alg_out = 0.0;
                for (double val : v_out) {
                    max_alg_out = std::max(max_alg_out, std::abs(val));
                }
                fmt::println("Pure algebraic mode ||C_0 v_alg||_inf = {:.3e}", max_alg_out);
                TWIST_TEST_CHECK(max_alg_out < 1e-14);
            }

            auto apply_op = [&](size_t n, const double *v_in, double *v_out) { condensers[n].applyCondensedC(v_in, transfers[n], v_out, true); };

            TWIST::Krylov::PeriodicKSResult res;
            TWIST::Krylov::periodic_krylov_schur(apply_op, nt, dims.data(), weights.data(), 6, 16, res, 1e-11, true, 7, 80);

            auto radau_R = [](std::complex<double> z) {
                const std::complex<double> num = 1.0 + 0.4 * z + 0.05 * z * z;
                const std::complex<double> den = 1.0 - 0.6 * z + 0.15 * z * z - (1.0 / 60.0) * z * z * z;
                return num / den;
            };

            const double dt = T_long / (double)nt;
            const std::complex<double> lam0(growth, 0.0);
            const std::complex<double> mu0_exact = std::pow(radau_R(dt * lam0), (int)nt);
            const std::complex<double> lam1(0.0, 2.0 * M_PI * c);
            const std::complex<double> mu1_exact = std::pow(radau_R(dt * lam1), (int)nt);

            std::vector<std::complex<double>> eigs;
            for (size_t i = 0; i < res.nconverged; i++) {
                eigs.emplace_back(res.wr[i], res.wi[i]);
            }
            auto closest_err = [&](std::complex<double> target) {
                double best = 1e30;
                for (const auto &e : eigs) {
                    best = std::min(best, std::abs(e - target));
                }
                return best;
            };

            const double rel_err0 = closest_err(mu0_exact) / std::abs(mu0_exact);
            const double err1 = closest_err(mu1_exact);
            fmt::println("DAE Periodic KS (|mu_0|={:.3e}): rel_err(mu_0)={:.3e}, err(mu_1)={:.3e}", std::abs(mu0_exact), rel_err0, err1);
            TWIST_TEST_CHECK(rel_err0 < 1e-11);
            TWIST_TEST_CHECK(err1 < 1e-11);
        }
    } // namespace

    TestSuite make_krylov_suite()
    {
        return TestSuite{
            "krylov",
            "Krylov linear and periodic eigenvalue solvers (GMRES, FGMRES/LGMRES/GCRO-DR, Periodic Krylov-Schur)",
            {
            { "gmres_cgs2_dgks", test_gmres_cgs2_dgks, false },
            { "fgmres_and_recycling", test_fgmres_and_recycling, false },
            { "periodic_ks_synthetic", test_periodic_ks_synthetic, false },
            { "periodic_ks_dae_floquet", test_periodic_ks_dae_floquet, false },
            },
        };
    }
} // namespace TWIST::Tests
