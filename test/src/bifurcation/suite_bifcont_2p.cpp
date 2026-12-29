#include "bif_points/bif_curve_solver.h"
#include "bif_points/ma_test_functions.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "continuation.h"
#include "h5_archive.h"
#include "suites.h"
#include "test_models.h"
#include "test_process.h"

#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        // =====================================================================
        // Analytical FHN traveling-wave system with exact symbolic 2nd derivs:
        //   y = [v, r, w],  p = [c, alpha, gamma, eps, sps]
        //   f_0 = sps * r
        //   f_1 = sps * (c * r - v * (v - alpha) * (1 - v) + w)
        //   f_2 = sps * (eps / c) * (v - gamma * w)
        // =====================================================================
        void fhn2p_func(const double *y, const double *p, double *out)
        {
            const double v = y[0], r = y[1], w = y[2];
            const double c = p[0], alpha = p[1], gamma = p[2], eps = p[3], sps = p[4];
            const double fv = v * (v - alpha) * (1.0 - v);
            out[0] = sps * r;
            out[1] = sps * (c * r - fv + w);
            out[2] = sps * (eps / c) * (v - gamma * w);
        }

        void fhn2p_fjac(const double *y, const double *p, double *out)
        {
            const double v = y[0];
            const double c = p[0], alpha = p[1], gamma = p[2], eps = p[3], sps = p[4];
            const double dfv = -3.0 * v * v + 2.0 * (1.0 + alpha) * v - alpha;
            memset(out, 0, 9 * sizeof(double));
            out[0 * 3 + 1] = sps;
            out[1 * 3 + 0] = -sps * dfv;
            out[1 * 3 + 1] = sps * c;
            out[1 * 3 + 2] = sps;
            out[2 * 3 + 0] = sps * eps / c;
            out[2 * 3 + 2] = -sps * eps * gamma / c;
        }

        void fhn2p_pjac(const double *y, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double v = y[0], r = y[1], w = y[2];
            const double c = p[0], alpha = p[1], gamma = p[2], eps = p[3], sps = p[4];
            const double fv = v * (v - alpha) * (1.0 - v);
            for (int i = 0; i < nparam; i++) {
                const int k = pmask[i];
                double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                switch (k) {
                case 0: // c
                    d1 = sps * r;
                    d2 = -sps * (eps / (c * c)) * (v - gamma * w);
                    break;
                case 1: // alpha
                    d1 = sps * v * (1.0 - v);
                    break;
                case 2: // gamma
                    d2 = -sps * (eps / c) * w;
                    break;
                case 3: // eps
                    d2 = sps * (1.0 / c) * (v - gamma * w);
                    break;
                case 4: // sps
                    d0 = r;
                    d1 = c * r - fv + w;
                    d2 = (eps / c) * (v - gamma * w);
                    break;
                default:
                    break;
                }
                out[0 * nparam + i] = d0;
                out[1 * nparam + i] = d1;
                out[2 * nparam + i] = d2;
            }
        }

        void fhn2p_fpjac(const double *y, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double v = y[0];
            const double c = p[0], alpha = p[1], gamma = p[2], eps = p[3], sps = p[4];
            const double dfv = -3.0 * v * v + 2.0 * (1.0 + alpha) * v - alpha;
            for (int i = 0; i < nparam; i++) {
                double *blk = &out[(size_t)i * 9];
                memset(blk, 0, 9 * sizeof(double));
                switch (pmask[i]) {
                case 0: // dJ/dc
                    blk[1 * 3 + 1] = sps;
                    blk[2 * 3 + 0] = -sps * eps / (c * c);
                    blk[2 * 3 + 2] = sps * eps * gamma / (c * c);
                    break;
                case 1: // dJ/dalpha
                    blk[1 * 3 + 0] = -sps * (2.0 * v - 1.0);
                    break;
                case 2: // dJ/dgamma
                    blk[2 * 3 + 2] = -sps * eps / c;
                    break;
                case 3: // dJ/deps
                    blk[2 * 3 + 0] = sps / c;
                    blk[2 * 3 + 2] = -sps * gamma / c;
                    break;
                case 4: // dJ/dsps
                    blk[0 * 3 + 1] = 1.0;
                    blk[1 * 3 + 0] = -dfv;
                    blk[1 * 3 + 1] = c;
                    blk[1 * 3 + 2] = 1.0;
                    blk[2 * 3 + 0] = eps / c;
                    blk[2 * 3 + 2] = -eps * gamma / c;
                    break;
                default:
                    break;
                }
            }
        }

        void fhn2p_fhess_vec(const double *y, const double *p, const double *vec, double *out)
        {
            const double v = y[0];
            const double alpha = p[1], sps = p[4];
            const double d2fv = -6.0 * v + 2.0 * (1.0 + alpha);
            memset(out, 0, 9 * sizeof(double));
            out[1 * 3 + 0] = -sps * d2fv * vec[0];
        }

        void fhn2p_fcpjac(const double *y, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double v = y[0], r = y[1], w = y[2];
            const double c = p[0], gamma = p[2], eps = p[3], sps = p[4];
            for (int i = 0; i < nparam; i++) {
                double *blk = &out[(size_t)i * 3];
                memset(blk, 0, 3 * sizeof(double));
                switch (pmask[i]) {
                case 0: // d(fc)/dc
                    blk[2] = 2.0 * sps * (eps / (c * c * c)) * (v - gamma * w);
                    break;
                case 2: // d(fc)/dgamma
                    blk[2] = sps * (eps / (c * c)) * w;
                    break;
                case 3: // d(fc)/deps
                    blk[2] = -sps * (1.0 / (c * c)) * (v - gamma * w);
                    break;
                case 4: // d(fc)/dsps
                    blk[1] = r;
                    blk[2] = -(eps / (c * c)) * (v - gamma * w);
                    break;
                default:
                    break;
                }
            }
        }

        TWIST::Collocator make_fhn_test_collocator(size_t nnodes, size_t ncol)
        {
            std::vector<double> t(nnodes);
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
            }
            std::vector<double> y0(nnodes * 3);
            for (size_t i = 0; i < nnodes; i++) {
                const double x = 2.0 * M_PI * t[i];
                y0[3 * i + 0] = 0.35 + 0.3 * std::sin(x) + 0.08 * std::cos(2.0 * x);
                y0[3 * i + 1] = 0.1 * std::cos(x) - 0.04 * std::sin(2.0 * x);
                y0[3 * i + 2] = 0.08 + 0.05 * std::sin(x - 0.5);
            }
            const double p[5] = { 0.45, 0.25, 5.0, 3e-3, 1.0 };
            diffusion_t diff = { { 0, 1.0 } };
            return TWIST::Collocator(ncol, fhn2p_func, fhn2p_fjac, fhn2p_pjac, 3, nnodes, t.data(), y0.data(), 5, p, diff, 100.0);
        }

        // =====================================================================
        // Test 1: ColMat solveTranspose (real) & solveConjTranspose (complex)
        //         with odd/even nblocks, nparam=0..4, setBorderColumn, antiPeriodic
        // =====================================================================
        void test_colmat_transpose_and_borders(TestContext &ctx)
        {
            std::mt19937 rng(12345);
            std::uniform_real_distribution<double> udist(-1.0, 1.0);

            for (size_t nnodes : { (size_t)8, (size_t)11 }) { // odd (7) and even (10) nblocks!
                TWIST::Collocator col = make_fhn_test_collocator(nnodes, 4);
                const ptrdiff_t node = (ptrdiff_t)col.getNode();
                const ptrdiff_t ncol = (ptrdiff_t)col.getNStages();
                const size_t N_sys = col.NUnknowns();

                for (ptrdiff_t nparam : { (ptrdiff_t)0, (ptrdiff_t)1, (ptrdiff_t)2, (ptrdiff_t)3, (ptrdiff_t)4 }) {
                    const size_t N = N_sys + (size_t)nparam;
                    std::vector<double> V(nparam > 0 ? (size_t)nparam * N : 1, 0.0);
                    for (size_t i = 0; i < (size_t)nparam * N; i++) {
                        V[i] = udist(rng);
                    }
                    int pmask[4] = { 0, 1, 4, -1 };

                    TWIST::ColMat::BoundaryConditions bc;
                    if (nparam == 1) {
                        bc.makeAntiPeriodic(node, nparam);
                    }
                    else {
                        bc.makePeriodic(node, nparam);
                    }

                    TWIST::ColMat::Matrix mat;
                    mat.update(fhn2p_fjac, fhn2p_pjac, (ptrdiff_t)nnodes, node, ncol, nparam, col.unscaledSpatialPeriod(), col.h(), col.y(), col.p(), pmask, (nparam > 0) ? V.data() : nullptr, &bc);

                    if (nparam >= 2) {
                        std::vector<double> custom_col(N_sys);
                        for (size_t i = 0; i < N_sys; i++) {
                            custom_col[i] = udist(rng);
                        }
                        mat.setBorderColumn(nparam - 1, custom_col.data());
                    }

                    std::vector<double> b(N), x(N), r(N);
                    for (size_t i = 0; i < N; i++) {
                        b[i] = udist(rng);
                    }

                    // Forward solve check
                    mat.solve(b.data(), x.data());
                    memcpy(r.data(), b.data(), N * sizeof(double));
                    mat.gemv(1.0, r.data(), -1.0, x.data());
                    const double rel_fwd = norm2(r.data(), N) / norm2(b.data(), N);
                    TWIST_TEST_EXPECT(ctx, rel_fwd < 1e-11, fmt::format("Real ColMat fwd nnodes={} nparam={}: rel={:.3e}", nnodes, nparam, rel_fwd));

                    // Transpose solve check
                    mat.solveTranspose(b.data(), x.data());
                    memcpy(r.data(), b.data(), N * sizeof(double));
                    mat.gemvTranspose(1.0, r.data(), -1.0, x.data());
                    const double rel_tr = norm2(r.data(), N) / norm2(b.data(), N);
                    TWIST_TEST_EXPECT(ctx, rel_tr < 1e-11, fmt::format("Real ColMat transpose nnodes={} nparam={}: rel={:.3e}", nnodes, nparam, rel_tr));
                }

                // Complex ColMat solve & solveConjTranspose with complex border column & phase shift
                {
                    const size_t N = N_sys + 1;
                    std::vector<std::complex<double>> Vc(N), pbc(N_sys), bc_rhs(N), xc(N), rc(N);
                    for (size_t i = 0; i < N_sys; i++) {
                        Vc[i] = std::complex<double>(udist(rng), udist(rng));
                        pbc[i] = std::complex<double>(udist(rng), udist(rng));
                    }
                    Vc[N_sys] = std::complex<double>(0.0, 0.0);
                    for (size_t i = 0; i < N; i++) {
                        bc_rhs[i] = std::complex<double>(udist(rng), udist(rng));
                    }

                    int pmask[1] = { -1 };
                    TWIST::ColMat::ComplexBoundaryConditions cbc;
                    cbc.makePhaseShift(0.37, node, 1, nullptr);

                    TWIST::ColMat::ComplexMatrix cmat;
                    cmat.update(fhn2p_fjac, fhn2p_pjac, (ptrdiff_t)nnodes, node, ncol, 1, col.unscaledSpatialPeriod(), col.h(), col.y(), col.p(), pmask, Vc.data(), &cbc);
                    cmat.setBorderColumn(0, pbc.data());

                    cmat.solve(bc_rhs.data(), xc.data());
                    memcpy(rc.data(), bc_rhs.data(), N * sizeof(std::complex<double>));
                    cmat.gemv(1.0, rc.data(), -1.0, xc.data());
                    const double rel_cfwd = norm2(rc.data(), N) / norm2(bc_rhs.data(), N);
                    TWIST_TEST_EXPECT(ctx, rel_cfwd < 1e-11, fmt::format("Complex ColMat fwd nnodes={}: rel={:.3e}", nnodes, rel_cfwd));

                    cmat.solveTranspose(bc_rhs.data(), xc.data());
                    memcpy(rc.data(), bc_rhs.data(), N * sizeof(std::complex<double>));
                    cmat.gemvTranspose(1.0, rc.data(), -1.0, xc.data());
                    const double rel_ctr = norm2(rc.data(), N) / norm2(bc_rhs.data(), N);
                    TWIST_TEST_EXPECT(ctx, rel_ctr < 1e-11, fmt::format("Complex ColMat conj-transpose nnodes={}: rel={:.3e}", nnodes, rel_ctr));
                }
            }
        }

        // =====================================================================
        // Test 2: Exact symbolic gradients of FoldMATest, PeriodDoublingMATest,
        //         and HopfMATest verified against independent central differences
        // =====================================================================
        void test_ma_exact_gradients(TestContext &ctx)
        {
            TWIST::Collocator col = make_fhn_test_collocator(7, 4);
            const size_t N_sys = col.NUnknowns();
            TWIST::Bifurcation::SymbolicSecondDerivs derivs{ fhn2p_fpjac, fhn2p_fhess_vec, fhn2p_fcpjac };

            std::vector<double> Y(col.y(), col.y() + N_sys);
            std::vector<double> p(col.p(), col.p() + col.getNP());
            std::vector<double> yp(N_sys), phase_row(N_sys);
            col.computeYpPublic(Y.data(), p.data(), yp.data());
            col.computePhaseRow(yp.data(), phase_row.data());

            std::mt19937 rng(777);
            std::normal_distribution<double> ndist(0.0, 1.0);
            const double eps = 1e-6;
            const int p1_idx = 4; // sps
            const int p2_idx = 1; // alpha

            // --- A. FoldMATest ---
            {
                std::vector<double> pb(N_sys + 1), qb(N_sys + 1), v(N_sys + 1), w(N_sys + 1), gY(N_sys);
                for (size_t i = 0; i <= N_sys; i++) {
                    pb[i] = ndist(rng);
                    qb[i] = ndist(rng);
                }
                const double npb = norm2(pb.data(), N_sys + 1);
                const double nqb = norm2(qb.data(), N_sys + 1);
                for (size_t i = 0; i <= N_sys; i++) {
                    pb[i] /= npb;
                    qb[i] /= nqb;
                }

                TWIST::Bifurcation::FoldMATest fold_test;
                double g0 = 0.0, gc = 0.0, gp1 = 0.0, gp2 = 0.0;
                fold_test.evaluate(col, Y.data(), p.data(), phase_row.data(), pb.data(), qb.data(), v.data(), w.data(), g0);
                fold_test.evaluateGradient(col, derivs, Y.data(), p.data(), v.data(), w.data(), p1_idx, p2_idx, gY.data(), gc, gp1, gp2);

                // Check d g / d p_q for c, sps, alpha
                auto check_param = [&](int pidx, double g_ana, const char *name) {
                    std::vector<double> pp = p, pm = p;
                    pp[(size_t)pidx] += eps;
                    pm[(size_t)pidx] -= eps;
                    double gp_v = 0.0, gm_v = 0.0;
                    std::vector<double> vt(N_sys + 1), wt(N_sys + 1);
                    fold_test.evaluate(col, Y.data(), pp.data(), phase_row.data(), pb.data(), qb.data(), vt.data(), wt.data(), gp_v);
                    fold_test.evaluate(col, Y.data(), pm.data(), phase_row.data(), pb.data(), qb.data(), vt.data(), wt.data(), gm_v);
                    const double g_fd = (gp_v - gm_v) / (2.0 * eps);
                    const double err = std::abs(g_ana - g_fd) / std::max(1.0, std::abs(g_fd));
                    TWIST_TEST_EXPECT(ctx, err < 1e-6, fmt::format("Fold d(g)/d({}): ana={:.8e} fd={:.8e} rel={:.3e}", name, g_ana, g_fd, err));
                };
                check_param(0, gc, "c");
                check_param(p1_idx, gp1, "sps");
                check_param(p2_idx, gp2, "alpha");

                // Check directional state derivative d(g)/dY . dY
                std::vector<double> dY(N_sys), Yp(N_sys), Ym(N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    dY[i] = ndist(rng);
                    Yp[i] = Y[i] + eps * dY[i];
                    Ym[i] = Y[i] - eps * dY[i];
                }
                double gp_v = 0.0, gm_v = 0.0;
                std::vector<double> vt(N_sys + 1), wt(N_sys + 1);
                fold_test.evaluate(col, Yp.data(), p.data(), phase_row.data(), pb.data(), qb.data(), vt.data(), wt.data(), gp_v);
                fold_test.evaluate(col, Ym.data(), p.data(), phase_row.data(), pb.data(), qb.data(), vt.data(), wt.data(), gm_v);
                const double dir_fd = (gp_v - gm_v) / (2.0 * eps);
                const double dir_ana = inner(gY.data(), dY.data(), N_sys);
                const double err_y = std::abs(dir_ana - dir_fd) / std::max(1.0, std::abs(dir_fd));
                TWIST_TEST_EXPECT(ctx, err_y < 1e-6, fmt::format("Fold d(g)/dY.dY: ana={:.8e} fd={:.8e} rel={:.3e}", dir_ana, dir_fd, err_y));
            }

            // --- B. PeriodDoublingMATest ---
            {
                std::vector<double> pb(N_sys), qb(N_sys), v(N_sys), w(N_sys), gY(N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    pb[i] = ndist(rng);
                    qb[i] = ndist(rng);
                }
                const double npb = norm2(pb.data(), N_sys);
                const double nqb = norm2(qb.data(), N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    pb[i] /= npb;
                    qb[i] /= nqb;
                }

                TWIST::Bifurcation::PeriodDoublingMATest pd_test;
                double g0 = 0.0, gc = 0.0, gp1 = 0.0, gp2 = 0.0;
                pd_test.evaluate(col, Y.data(), p.data(), pb.data(), qb.data(), v.data(), w.data(), g0);
                pd_test.evaluateGradient(col, derivs, Y.data(), p.data(), v.data(), w.data(), p1_idx, p2_idx, gY.data(), gc, gp1, gp2);

                std::vector<double> dY(N_sys), Yp(N_sys), Ym(N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    dY[i] = ndist(rng);
                    Yp[i] = Y[i] + eps * dY[i];
                    Ym[i] = Y[i] - eps * dY[i];
                }
                double gp_v = 0.0, gm_v = 0.0;
                std::vector<double> vt(N_sys), wt(N_sys);
                pd_test.evaluate(col, Yp.data(), p.data(), pb.data(), qb.data(), vt.data(), wt.data(), gp_v);
                pd_test.evaluate(col, Ym.data(), p.data(), pb.data(), qb.data(), vt.data(), wt.data(), gm_v);
                const double dir_fd = (gp_v - gm_v) / (2.0 * eps);
                const double dir_ana = inner(gY.data(), dY.data(), N_sys);
                const double err_y = std::abs(dir_ana - dir_fd) / std::max(1.0, std::abs(dir_fd));
                TWIST_TEST_EXPECT(ctx, err_y < 1e-6, fmt::format("PD d(g)/dY.dY: ana={:.8e} fd={:.8e} rel={:.3e}", dir_ana, dir_fd, err_y));
            }

            // --- C. HopfMATest (including non-zero Bloch gamma = 0.25) ---
            {
                std::vector<std::complex<double>> pb(N_sys), qb(N_sys), psi(N_sys), phi(N_sys);
                std::vector<double> gYr(N_sys), gYi(N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    pb[i] = std::complex<double>(ndist(rng), ndist(rng));
                    qb[i] = std::complex<double>(ndist(rng), ndist(rng));
                }
                const double npb = norm2(pb.data(), N_sys);
                const double nqb = norm2(qb.data(), N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    pb[i] /= npb;
                    qb[i] /= nqb;
                }

                const double omega0 = 0.075;
                const double gamma0 = 0.25;
                TWIST::Bifurcation::HopfMATest hopf_test;
                std::complex<double> g0, gc, gw, gp1, gp2;
                hopf_test.evaluate(col, Y.data(), p.data(), omega0, gamma0, pb.data(), qb.data(), psi.data(), phi.data(), g0);
                hopf_test.evaluateGradient(col, derivs, Y.data(), p.data(), omega0, psi.data(), phi.data(), p1_idx, p2_idx, gYr.data(), gYi.data(), gc, gw, gp1, gp2);

                // Check d(g)/d(omega) (use 1e-7 step since ||M|| ~ L/c ~ 444)
                const double eps_w = 1e-7;
                std::complex<double> gp_w, gm_w;
                std::vector<std::complex<double>> psit(N_sys), phit(N_sys);
                hopf_test.evaluate(col, Y.data(), p.data(), omega0 + eps_w, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gp_w);
                hopf_test.evaluate(col, Y.data(), p.data(), omega0 - eps_w, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gm_w);
                const std::complex<double> gw_fd = (gp_w - gm_w) / (2.0 * eps_w);
                const double err_w = std::abs(gw - gw_fd) / std::max(1.0, std::abs(gw_fd));
                TWIST_TEST_EXPECT(ctx, err_w < 1e-6, fmt::format("Hopf d(g)/d(omega): rel={:.3e}", err_w));

                // Check d(g)/d(c), d(g)/d(sps), d(g)/d(alpha)
                auto check_hopf_param = [&](int pidx, std::complex<double> g_ana, const char *name) {
                    std::vector<double> pp = p, pm = p;
                    pp[(size_t)pidx] += eps;
                    pm[(size_t)pidx] -= eps;
                    // Update col.p() so spatialPeriod() reflects perturbed sps
                    double *cp = col.p();
                    const double saved = cp[pidx];
                    std::complex<double> gp_v, gm_v;
                    cp[pidx] = pp[(size_t)pidx];
                    hopf_test.evaluate(col, Y.data(), pp.data(), omega0, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gp_v);
                    cp[pidx] = pm[(size_t)pidx];
                    hopf_test.evaluate(col, Y.data(), pm.data(), omega0, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gm_v);
                    cp[pidx] = saved;
                    const std::complex<double> g_fd = (gp_v - gm_v) / (2.0 * eps);
                    const double err = std::abs(g_ana - g_fd) / std::max(1.0, std::abs(g_fd));
                    TWIST_TEST_EXPECT(ctx, err < 1e-6, fmt::format("Hopf d(g)/d({}): rel={:.3e}", name, err));
                };
                check_hopf_param(0, gc, "c");
                check_hopf_param(p1_idx, gp1, "sps");
                check_hopf_param(p2_idx, gp2, "alpha");

                // Check d(g)/dY . dY
                std::vector<double> dY(N_sys), Yp(N_sys), Ym(N_sys);
                for (size_t i = 0; i < N_sys; i++) {
                    dY[i] = ndist(rng);
                    Yp[i] = Y[i] + eps * dY[i];
                    Ym[i] = Y[i] - eps * dY[i];
                }
                std::complex<double> gp_v, gm_v;
                hopf_test.evaluate(col, Yp.data(), p.data(), omega0, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gp_v);
                hopf_test.evaluate(col, Ym.data(), p.data(), omega0, gamma0, pb.data(), qb.data(), psit.data(), phit.data(), gm_v);
                const std::complex<double> dir_fd = (gp_v - gm_v) / (2.0 * eps);
                const std::complex<double> dir_ana(inner(gYr.data(), dY.data(), N_sys), inner(gYi.data(), dY.data(), N_sys));
                const double err_y = std::abs(dir_ana - dir_fd) / std::max(1.0, std::abs(dir_fd));
                TWIST_TEST_EXPECT(ctx, err_y < 1e-6, fmt::format("Hopf d(g)/dY.dY: rel={:.3e}", err_y));
            }
        }

        struct ProcResult
        {
            int exit_code = -1;
            std::string output;
        };

        ProcResult run_twist_cmd(const std::string &twist, const std::vector<std::string> &args)
        {
            std::string cmd = fmt::format("\"{}\"", twist);
            for (const auto &a : args) {
                cmd += fmt::format(" \"{}\"", a);
            }
            cmd += " 2>&1";
            ProcResult res;
            res.exit_code = run_command_capture(cmd, res.output);
            return res;
        }

        // =====================================================================
        // Test 3: End-to-end CLI two-param fold continuation + resume on FHN
        // =====================================================================
        void test_cli_fhn_two_param_fold_and_resume(TestContext &ctx)
        {
            const std::filesystem::path tmp = ctx.makeTempSubdir("bifcont_2p_cli");
            const std::filesystem::path spec_path = tmp / "fhn_2p_test.json";
            {
                std::ofstream out(spec_path);
                out << Models::FHN_CLI_JSON;
            }
            const std::string twist = ctx.twistBin();
            const std::string tag = "test2p";

            // 1. Build model (emits exact fpjac, fhess_vec, fcpjac)
            {
                // Remove any stale cached test model so twist build does not prompt
                std::error_code ec;
                std::filesystem::remove(".cache/models/lib/__twist_test_model_fhn.dylib", ec);
                std::filesystem::remove(".cache/models/lib/__twist_test_model_fhn.so", ec);
                std::filesystem::remove(".cache/models/lib/__twist_test_model_fhn.dll", ec);
                const auto r = run_twist_cmd(twist, { "build", spec_path.string() });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist build failed:\n{}", r.output));
            }

            // 2. Initialize wave
            {
                const auto r = run_twist_cmd(twist, { "initialize", spec_path.string(), "-m", "RADAU_DG2", "--time-ode", "300", "--stim-time", "20", "--stim-dur", "2", "--stim-amp", "1.0", "-q" });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist initialize failed:\n{}", r.output));
            }

            // 3. 1-parameter continuation in sps backward past the saddle-node fold
            const std::string cont_prefix = (tmp / "cont").string();
            {
                const auto r = run_twist_cmd(twist, { "continuation", spec_path.string(), "-b", "-p", "sps", "--ds", "0.05", "--dsmin", "1e-5", "--dsmax", "0.1", "--parmin", "0.15", "--parmax", "1.1", "--ncol", "8", "-t", tag, "--prefix", cont_prefix, "-q" });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist continuation failed:\n{}", r.output));
            }
            const std::string cont_h5 = fmt::format("{}/__twist_test_model_fhn-default-sps-{}.h5", cont_prefix, tag);
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(cont_h5), "1-parameter continuation HDF5 file missing");

            // 4. Locate saddle-node fold
            {
                const auto r = run_twist_cmd(twist, { "postprocess", cont_h5, "-b", "-w", "saddle" });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist postprocess -b -w saddle failed:\n{}", r.output));
            }

            // 5. Two-parameter fold continuation in (sps, alpha)
            const std::string bif_prefix = (tmp / "bif").string();
            {
                const auto r = run_twist_cmd(twist, { "two-param", spec_path.string(), "--from-data", cont_h5, "--param2", "alpha", "--p1min", "0.1", "--p1max", "2.0", "--p2min", "0.10", "--p2max", "0.35", "--ds", "1e-2", "--dsmax", "3e-2", "--max-steps", "8", "-t", tag, "--prefix", bif_prefix, "-v" });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist two-param failed:\n{}", r.output));
            }

            const std::string bif_h5 = fmt::format("{}/__twist_test_model_fhn-default-fold-sps-alpha-{}.h5", bif_prefix, tag);
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(bif_h5), "2-parameter continuation HDF5 file missing");

            size_t nsol_before = 0;
            {
                H5::H5File f(bif_h5, H5F_ACC_RDONLY);
                const auto branches = TWIST::list_branches(f);
                TWIST_TEST_CHECK_MSG(branches.size() == 1, fmt::format("Expected 1 branch, got {}", branches.size()));
                TWIST_TEST_EXPECT(ctx, branches[0].type == TWIST::BranchType::bifurcation_2p, "BranchType must be bifurcation_2p");
                TWIST_TEST_EXPECT(ctx, branches[0].bifurcation_type == "fold", "bifurcation_type must be fold");
                TWIST_TEST_EXPECT(ctx, branches[0].parameter1_name == "sps", "parameter1_name must be sps");
                TWIST_TEST_EXPECT(ctx, branches[0].parameter2_name == "alpha", "parameter2_name must be alpha");
                nsol_before = branches[0].nsolutions;
                TWIST_TEST_CHECK_MSG(nsol_before >= 5, fmt::format("Expected >= 5 accepted 2P steps, got {}", nsol_before));
            }

            // 6. Verify twist info works cleanly on 2-parameter archive
            {
                const auto r = run_twist_cmd(twist, { "info", bif_h5 });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist info failed:\n{}", r.output));
                TWIST_TEST_EXPECT(ctx, r.output.find("bifurcation_2p") != std::string::npos, "twist info should display bifurcation_2p");
            }

            // 7. Verify --resume appends smoothly in the same direction
            {
                const auto r = run_twist_cmd(twist, { "two-param", spec_path.string(), "--resume", bif_h5, "--p1min", "0.1", "--p1max", "2.0", "--p2min", "0.10", "--p2max", "0.35", "--ds", "1e-2", "--dsmax", "3e-2", "--max-steps", "4" });
                TWIST_TEST_CHECK_MSG(r.exit_code == 0, fmt::format("twist two-param --resume failed:\n{}", r.output));
            }
            {
                H5::H5File f(bif_h5, H5F_ACC_RDONLY);
                const auto branches = TWIST::list_branches(f);
                TWIST_TEST_CHECK_MSG(branches[0].nsolutions > nsol_before, fmt::format("Resume should append points ({} -> {})", nsol_before, branches[0].nsolutions));
            }
        }
    } // namespace

    TestSuite make_bifcont_2p_suite()
    {
        TestSuite suite;
        suite.name = "bifcont_2p";
        suite.description = "Two-parameter codimension-1 bifurcation continuation (ColMat transpose/borders, exact MA gradients, and end-to-end FHN fold continuation)";
        suite.cases = {
            { "colmat_transpose_and_borders", test_colmat_transpose_and_borders, false },
            { "ma_exact_gradients", test_ma_exact_gradients, false },
            { "cli_fhn_two_param_fold_and_resume", test_cli_fhn_two_param_fold_and_resume, true },
        };
        return suite;
    }
} // namespace TWIST::Tests
