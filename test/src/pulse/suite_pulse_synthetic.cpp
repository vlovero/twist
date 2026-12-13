#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "H5Cpp.h"
#include "h5_archive.h"
#include "pulse_test_helpers.h"
#include "serialize.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Tests::PulseTests
{
    namespace
    {
        // Model 3: Exact sech^2 homoclinic pulse with speed c_* = 0.7
        void m3_func(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            out[0] = sps * z[1];
            out[1] = sps * (z[0] - 1.5 * z[0] * z[0] + (c - 0.7) * z[1]);
        }

        void m3_fjac(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            out[0] = 0.0;
            out[1] = sps * 1.0;
            out[2] = sps * (1.0 - 3.0 * z[0]);
            out[3] = sps * (c - 0.7);
        }

        void m3_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            for (int q = 0; q < nparam; q++) {
                if (pmask[q] == 0) {
                    out[0 * nparam + q] = 0.0;
                    out[1 * nparam + q] = sps * z[1];
                }
                else if (pmask[q] == 1) {
                    out[0 * nparam + q] = z[1];
                    out[1 * nparam + q] = z[0] - 1.5 * z[0] * z[0] + (c - 0.7) * z[1];
                }
                else {
                    out[0 * nparam + q] = 0.0;
                    out[1 * nparam + q] = 0.0;
                }
            }
        }

        void m3_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            memset(out, 0, (size_t)nparam * 4 * sizeof(double));
            for (int q = 0; q < nparam; q++) {
                double *blk = &out[(size_t)q * 4];
                if (pmask[q] == 0) {
                    blk[3] = sps * 1.0;
                }
                else if (pmask[q] == 1) {
                    blk[1] = 1.0;
                    blk[2] = 1.0 - 3.0 * z[0];
                    blk[3] = c - 0.7;
                }
            }
        }

        void m3_fhess_vec(const double *, const double *p, const double *vec, double *out)
        {
            const double sps = p[1];
            out[0] = 0.0;
            out[1] = 0.0;
            out[2] = sps * (-3.0 * vec[0]);
            out[3] = 0.0;
        }

        // Model 5: 3D moving-equilibrium homoclinic branch
        inline double m5_r(const double mu)
        {
            return mu + 0.2 * mu * mu;
        }
        inline double m5_rp(const double mu)
        {
            return 1.0 + 0.4 * mu;
        }

        void m5_func(const double *z, const double *p, double *out)
        {
            const double c = p[0], mu = p[1], sps = p[2];
            const double u = z[0] - m5_r(mu);
            const double w = z[1];
            const double v = z[2] + mu;
            out[0] = sps * w;
            out[1] = sps * (u - 1.5 * u * u + (c - (0.7 + 0.15 * mu)) * w + 0.1 * u * v);
            out[2] = sps * (-2.0 * v + 0.2 * v * v);
        }

        void m5_fjac(const double *z, const double *p, double *out)
        {
            const double c = p[0], mu = p[1], sps = p[2];
            const double u = z[0] - m5_r(mu);
            const double v = z[2] + mu;
            out[0] = 0.0;
            out[1] = sps * 1.0;
            out[2] = 0.0;
            out[3] = sps * (1.0 - 3.0 * u + 0.1 * v);
            out[4] = sps * (c - (0.7 + 0.15 * mu));
            out[5] = sps * (0.1 * u);
            out[6] = 0.0;
            out[7] = 0.0;
            out[8] = sps * (-2.0 + 0.4 * v);
        }

        void m5_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], mu = p[1], sps = p[2];
            const double u = z[0] - m5_r(mu);
            const double w = z[1];
            const double v = z[2] + mu;
            const double rp = m5_rp(mu);
            for (int q = 0; q < nparam; q++) {
                const int pid = pmask[q];
                double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                if (pid == 0) {
                    d1 = sps * w;
                }
                else if (pid == 1) {
                    d1 = sps * ((1.0 - 3.0 * u + 0.1 * v) * (-rp) - 0.15 * w + 0.1 * u);
                    d2 = sps * (-2.0 + 0.4 * v);
                }
                else if (pid == 2) {
                    d0 = w;
                    d1 = u - 1.5 * u * u + (c - (0.7 + 0.15 * mu)) * w + 0.1 * u * v;
                    d2 = -2.0 * v + 0.2 * v * v;
                }
                out[0 * nparam + q] = d0;
                out[1 * nparam + q] = d1;
                out[2 * nparam + q] = d2;
            }
        }

        void m5_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], mu = p[1], sps = p[2];
            const double u = z[0] - m5_r(mu);
            const double v = z[2] + mu;
            const double rp = m5_rp(mu);
            memset(out, 0, (size_t)nparam * 9 * sizeof(double));
            for (int q = 0; q < nparam; q++) {
                double *blk = &out[(size_t)q * 9];
                const int pid = pmask[q];
                if (pid == 0) {
                    blk[4] = sps * 1.0;
                }
                else if (pid == 1) {
                    blk[3] = sps * (3.0 * rp + 0.1);
                    blk[4] = sps * (-0.15);
                    blk[5] = sps * (-0.1 * rp);
                    blk[8] = sps * 0.4;
                }
                else if (pid == 2) {
                    blk[1] = 1.0;
                    blk[3] = 1.0 - 3.0 * u + 0.1 * v;
                    blk[4] = c - (0.7 + 0.15 * mu);
                    blk[5] = 0.1 * u;
                    blk[8] = -2.0 + 0.4 * v;
                }
            }
        }

        void m5_fhess_vec(const double *, const double *p, const double *vec, double *out)
        {
            const double sps = p[2];
            out[0] = 0.0;
            out[1] = 0.0;
            out[2] = 0.0;
            out[3] = sps * (-3.0 * vec[0] + 0.1 * vec[2]);
            out[4] = 0.0;
            out[5] = sps * (0.1 * vec[0]);
            out[6] = 0.0;
            out[7] = 0.0;
            out[8] = sps * (0.4 * vec[2]);
        }

        // Model 6: Stiff 50x asymmetric tail traveling pulse
        void m6_func(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], w = z[1], v = z[2];
            out[0] = sps * w;
            out[1] = sps * (16.0 * u - 24.0 * u * u + (c - 0.7) * w);
            out[2] = sps * (-0.08 * v + 0.5 * u - 0.5 * v * v);
        }

        void m6_fjac(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], v = z[2];
            out[0] = 0.0;
            out[1] = sps * 1.0;
            out[2] = 0.0;
            out[3] = sps * (16.0 - 48.0 * u);
            out[4] = sps * (c - 0.7);
            out[5] = 0.0;
            out[6] = sps * 0.5;
            out[7] = 0.0;
            out[8] = sps * (-0.08 - v);
        }

        void m6_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], w = z[1], v = z[2];
            for (int q = 0; q < nparam; q++) {
                double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                if (pmask[q] == 0) {
                    d1 = sps * w;
                }
                else if (pmask[q] == 1) {
                    d0 = w;
                    d1 = 16.0 * u - 24.0 * u * u + (c - 0.7) * w;
                    d2 = -0.08 * v + 0.5 * u - 0.5 * v * v;
                }
                out[0 * nparam + q] = d0;
                out[1 * nparam + q] = d1;
                out[2 * nparam + q] = d2;
            }
        }

        void m6_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], v = z[2];
            memset(out, 0, (size_t)nparam * 9 * sizeof(double));
            for (int q = 0; q < nparam; q++) {
                double *blk = &out[(size_t)q * 9];
                if (pmask[q] == 0) {
                    blk[4] = sps * 1.0;
                }
                else if (pmask[q] == 1) {
                    blk[1] = 1.0;
                    blk[3] = 16.0 - 48.0 * u;
                    blk[4] = c - 0.7;
                    blk[6] = 0.5;
                    blk[8] = -0.08 - v;
                }
            }
        }

        void m6_fhess_vec(const double *, const double *p, const double *vec, double *out)
        {
            const double sps = p[1];
            memset(out, 0, 9 * sizeof(double));
            out[3] = sps * (-48.0 * vec[0]);
            out[8] = sps * (-vec[2]);
        }

        // Model 7: Saddle-focus with complex-conjugate oscillating right tail
        void m7_func(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], w = z[1], v1 = z[2], v2 = z[3];
            out[0] = sps * w;
            out[1] = sps * (u - 1.5 * u * u + (c - 0.7) * w);
            out[2] = sps * (-0.25 * v1 - 6.0 * v2 + 0.6 * u - 0.1 * v1 * v1);
            out[3] = sps * (0.375 * v1 - 0.25 * v2);
        }

        void m7_fjac(const double *z, const double *p, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], v1 = z[2];
            memset(out, 0, 16 * sizeof(double));
            out[0 * 4 + 1] = sps * 1.0;
            out[1 * 4 + 0] = sps * (1.0 - 3.0 * u);
            out[1 * 4 + 1] = sps * (c - 0.7);
            out[2 * 4 + 0] = sps * 0.6;
            out[2 * 4 + 2] = sps * (-0.25 - 0.2 * v1);
            out[2 * 4 + 3] = sps * (-6.0);
            out[3 * 4 + 2] = sps * 0.375;
            out[3 * 4 + 3] = sps * (-0.25);
        }

        void m7_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], w = z[1], v1 = z[2], v2 = z[3];
            for (int q = 0; q < nparam; q++) {
                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                if (pmask[q] == 0) {
                    d1 = sps * w;
                }
                else if (pmask[q] == 1) {
                    d0 = w;
                    d1 = u - 1.5 * u * u + (c - 0.7) * w;
                    d2 = -0.25 * v1 - 6.0 * v2 + 0.6 * u - 0.1 * v1 * v1;
                    d3 = 0.375 * v1 - 0.25 * v2;
                }
                out[0 * nparam + q] = d0;
                out[1 * nparam + q] = d1;
                out[2 * nparam + q] = d2;
                out[3 * nparam + q] = d3;
            }
        }

        void m7_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double c = p[0], sps = p[1];
            const double u = z[0], v1 = z[2];
            memset(out, 0, (size_t)nparam * 16 * sizeof(double));
            for (int q = 0; q < nparam; q++) {
                double *blk = &out[(size_t)q * 16];
                if (pmask[q] == 0) {
                    blk[1 * 4 + 1] = sps * 1.0;
                }
                else if (pmask[q] == 1) {
                    blk[0 * 4 + 1] = 1.0;
                    blk[1 * 4 + 0] = 1.0 - 3.0 * u;
                    blk[1 * 4 + 1] = c - 0.7;
                    blk[2 * 4 + 0] = 0.6;
                    blk[2 * 4 + 2] = -0.25 - 0.2 * v1;
                    blk[2 * 4 + 3] = -6.0;
                    blk[3 * 4 + 2] = 0.375;
                    blk[3 * 4 + 3] = -0.25;
                }
            }
        }

        void m7_fhess_vec(const double *, const double *p, const double *vec, double *out)
        {
            const double sps = p[1];
            memset(out, 0, 16 * sizeof(double));
            out[1 * 4 + 0] = sps * (-3.0 * vec[0]);
            out[2 * 4 + 2] = sps * (-0.2 * vec[2]);
        }
    } // namespace

    void test_exact_sech2_pulse(TestContext &)
    {
        constexpr size_t node = 2;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 41;
        const double L0 = 18.0;
        const double c_exact = 0.7;

        auto exact_sech2 = [](double xi, double *dst) {
            const double ch = std::cosh(0.5 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(0.5 * xi);
            dst[0] = s2;
            dst[1] = -th * s2;
        };

        const double yhat_init[node] = { 0.0, 0.0 };
        double p_fixed[np] = { 0.62, 1.0 };

        TWIST::Pulse::PulseCollocator col = build_pulse_collocator(ncol, m3_func, m3_fjac, m3_pjac, m3_fpjac, m3_fhess_vec, node, nnodes, np, p_fixed, L0, yhat_init, false, 0.0, 0.0, [&](double xi, double *dst) {
            exact_sech2(xi, dst);
            dst[0] *= 0.90;
            dst[1] *= 0.90;
        });

        TWIST_TEST_CHECK_MSG(!col.solveWithAdaptation(2, 1e-12, 20, 150, 1e-13, std::pow(0.5, 15), 50, false), "Fixed-L sech^2 solve failed");

        std::vector<double> res(col.NUnknowns() + 1, 0.0), yp_tmp(col.NUnknowns() + 1, 0.0);
        col.evaluatePulseResidual(res.data(), yp_tmp.data());
        const double rnorm = norm2(res.data(), col.NUnknowns() + 1);
        const double c_err = std::abs(col.waveSpeed() - c_exact);

        double tau_lo = 0.45, tau_hi = 0.55;
        for (int it = 0; it < 50; it++) {
            const double mid = 0.5 * (tau_lo + tau_hi);
            double val[2];
            col.denseOutput(&mid, 1, val);
            if (val[1] > 0.0) {
                tau_lo = mid;
            }
            else {
                tau_hi = mid;
            }
        }
        const double xi_shift = (0.5 * (tau_lo + tau_hi) - 0.5) * (2.0 * L0);

        const size_t ncheck = 200;
        std::vector<double> tout(ncheck), yout(ncheck * node);
        for (size_t i = 0; i < ncheck; i++) {
            tout[i] = (double)i / (double)(ncheck - 1);
        }
        col.denseOutput(tout.data(), ncheck, yout.data());
        double max_prof_err = 0.0;
        for (size_t i = 0; i < ncheck; i++) {
            const double xi = (tout[i] - 0.5) * (2.0 * L0) - xi_shift;
            double ex[2];
            exact_sech2(xi, ex);
            max_prof_err = std::max(max_prof_err, std::abs(yout[i * 2 + 0] - ex[0]));
        }

        TWIST_TEST_CHECK_MSG(rnorm < 1e-12, fmt::format("sech^2 residual too large: {:.3e}", rnorm));
        TWIST_TEST_CHECK_MSG(c_err < 1e-11, fmt::format("sech^2 wave speed error too large: {:.3e}", c_err));
        TWIST_TEST_CHECK_MSG(max_prof_err < 1e-11, fmt::format("sech^2 profile error too large: {:.3e}", max_prof_err));

        // Free-L solve check
        double ex0[2], ex1[2];
        exact_sech2(-L0, ex0);
        exact_sech2(+L0, ex1);
        const double eps0_ex = std::hypot(ex0[0], ex0[1]);
        const double eps1_ex = std::hypot(ex1[0], ex1[1]);
        double p_fl[np] = { 0.65, 1.03 };
        TWIST::Pulse::PulseCollocator col_fl = build_pulse_collocator(ncol, m3_func, m3_fjac, m3_pjac, m3_fpjac, m3_fhess_vec, node, nnodes, np, p_fl, L0, yhat_init, true, eps0_ex, eps1_ex, exact_sech2);
        TWIST_TEST_CHECK_MSG(!col_fl.solveWithAdaptation(1, 1e-12, 20, 150, 1e-13, std::pow(0.5, 15), 50, false), "Free-L sech^2 solve failed");
        TWIST_TEST_CHECK_MSG(std::abs(col_fl.waveSpeed() - c_exact) < 1e-11, "Free-L sech^2 speed error");
        TWIST_TEST_CHECK_MSG(std::abs(col_fl.p()[1] - 1.0) < 1e-7, "Free-L sech^2 sps recovery error");

        // Unbordered spectrum pencil check on Free-L sech^2 pulse
        const size_t N = col_fl.NUnknowns();
        double *A = nullptr, *B = nullptr;
        const int N_pencil = col_fl.setupABPencilForSpectrum(&A, &B, false);
        TWIST_TEST_CHECK_MSG((size_t)N_pencil == N, "sech^2 spectrum pencil size mismatch");

        const double fd_h = 1e-6;
        const size_t res_len = N + 2;
        TWIST::Pulse::PulseCollocator cp(col_fl), cm(col_fl);
        std::vector<double> rp(res_len, 0.0), rm(res_len, 0.0), yp_fd(res_len, 0.0);
        double max_A_err = 0.0;
        for (size_t c = 0; c < N; c++) {
            const double y0c = col_fl.y()[c];
            cp.y()[c] = y0c + fd_h;
            cm.y()[c] = y0c - fd_h;
            cp.evaluatePulseResidual(rp.data(), yp_fd.data());
            cm.evaluatePulseResidual(rm.data(), yp_fd.data());
            cp.y()[c] = y0c;
            cm.y()[c] = y0c;
            for (size_t r = 0; r < N; r++) {
                const double fd = (rp[r] - rm[r]) / (2.0 * fd_h);
                max_A_err = std::max(max_A_err, std::abs(A[r * N + c] - fd));
            }
        }
        double max_B_bc = 0.0;
        for (size_t r = N - node; r < N; r++) {
            for (size_t c = 0; c < N; c++) {
                max_B_bc = std::max(max_B_bc, std::abs(B[r * N + c]));
            }
        }
        free(A);
        free(B);
        TWIST_TEST_CHECK_MSG(max_A_err < 1e-10, fmt::format("sech^2 spectrum pencil A vs FD mismatch: {:.3e}", max_A_err));
        TWIST_TEST_CHECK_MSG(max_B_bc == 0.0, fmt::format("sech^2 spectrum pencil B boundary rows non-zero: {:.3e}", max_B_bc));
    }

    void test_moving_equilibrium_continuation(TestContext &ctx)
    {
        constexpr size_t node = 3;
        constexpr size_t np = 3;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 35;
        const double L0 = 15.0;
        const double mu0 = 0.0;

        auto eval_m5 = [&](double xi, double *dst) {
            const double ch = std::cosh(0.5 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(0.5 * xi);
            dst[0] = m5_r(mu0) + s2;
            dst[1] = -th * s2;
            dst[2] = -mu0;
        };

        double yhat_init[node] = { 0.0, 0.0, 0.0 };
        double p[np] = { 0.7, mu0, 1.0 };

        TWIST::Pulse::PulseCollocator col = build_pulse_collocator(ncol, m5_func, m5_fjac, m5_pjac, m5_fpjac, m5_fhess_vec, node, nnodes, np, p, L0, yhat_init, true, 1e-4, 1e-4, eval_m5);
        TWIST_TEST_CHECK_MSG(!col.solveWithAdaptation(1, 1e-11, 20, 150, 1e-12, std::pow(0.5, 15), 50, false), "Moving-equilibrium init solve failed");

        TWIST::ContinuationBounds b{ 0.1, 1e-6, 0.25, -0.05, 0.65, 1e-11, 20, 150, 1, true };
        const std::string out_dir = ctx.makeTempSubdir("pulse_m5").string();
        TWIST::Pulse::pulse_continuation_work_loop(col, 1, b, 20, "m5", "default", "mu", "test", out_dir, true, false);

        const std::string out_h5 = out_dir + "/m5-default-mu-test.h5";
        TWIST_TEST_CHECK_MSG(std::filesystem::exists(out_h5), "Moving-equilibrium output HDF5 missing");
        H5::H5File h5(out_h5, H5F_ACC_RDONLY);
        const int nsol = get_number_of_solutions(h5);
        TWIST_TEST_CHECK_MSG(nsol >= 5, "Moving-equilibrium continuation took too few steps");

        double max_yhat_err = 0.0;
        double max_c_err = 0.0;
        double max_res = 0.0;
        H5::Group sols = TWIST::open_solutions_group(h5, TWIST::resolve_branch(h5, std::nullopt));
        for (int i = 0; i < nsol; i++) {
            H5::Group sg = sols.openGroup(fmt::format("{}", i));
            size_t nnodes_i = 0, pdim = 0, sdim = 0, ydim = 0, tdim = 0;
            double *pv = nullptr, *sv = nullptr, *yv = nullptr, *tv = nullptr;
            double dom_len = 0.0;
            if (sg.attrExists("nnodes")) {
                read_attr<size_t>(sg, "nnodes", nnodes_i);
            }
            else {
                deserialize(sg, "nnodes", nnodes_i);
            }
            deserialize(sg, "p", pv, pdim);
            if (sg.nameExists("u")) {
                deserialize(sg, "u", sv, sdim);
            }
            else {
                deserialize(sg, "state_curr", sv, sdim);
            }
            deserialize(sg, "yhat", yv, ydim);
            if (sg.nameExists("solver")) {
                H5::Group solver_g = sg.openGroup("solver");
                deserialize(solver_g, "t", tv, tdim);
            }
            else {
                deserialize(sg, "t", tv, tdim);
            }
            if (sg.attrExists("domain_length")) {
                read_attr<double>(sg, "domain_length", dom_len);
            }
            else {
                deserialize(sg, "domain_length", dom_len);
            }

            const double mu = pv[1];
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[0] - m5_r(mu)));
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[1]));
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[2] + mu));
            max_c_err = std::max(max_c_err, std::abs(pv[0] - (0.7 + 0.15 * mu)));

            const size_t N_y_i = (nnodes_i - 1) * (ncol + 1) * node + node;
            std::vector<double> y_nodal(nnodes_i * node, 0.0);
            for (size_t k = 0; k < nnodes_i; k++) {
                memcpy(&y_nodal[k * node], &sv[k * (ncol + 1) * node], node * sizeof(double));
            }
            TWIST::Pulse::PulseCollocator eval_col(ncol, m5_func, m5_fjac, m5_pjac, m5_fpjac, m5_fhess_vec, node, nnodes_i, tv, y_nodal.data(), np, pv, {}, dom_len / (2.0 * pv[2]), yv, true, 1e-4, 1e-4);
            memcpy(eval_col.y(), sv, N_y_i * sizeof(double));
            memcpy(eval_col.yprev(), sv, N_y_i * sizeof(double));
            std::vector<double> r(eval_col.NUnknowns() + 2, 0.0), ypt(eval_col.NUnknowns() + 2, 0.0);
            eval_col.evaluatePulseResidual(r.data(), ypt.data());
            max_res = std::max(max_res, norm2(r.data(), eval_col.NUnknowns() + 2));

            free(pv);
            free(sv);
            free(yv);
            free(tv);
        }
        TWIST_TEST_CHECK_MSG(max_yhat_err < 1e-12, "Equilibrium tracking failed");
        TWIST_TEST_CHECK_MSG(max_c_err < 1e-9, "Moving-equilibrium wave speed error");
        TWIST_TEST_CHECK_MSG(max_res < 1e-11, "Residual error after HDF5 reload");
    }

    void test_stiff_asymmetric_auto_init(TestContext &)
    {
        constexpr size_t node = 3;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 41;
        const double L0 = 10.0;
        const double yhat_init[node] = { 0.0, 0.0, 0.0 };
        double p_init[np] = { 0.65, 1.0 };

        TWIST::Pulse::PulseCollocator col = build_pulse_collocator(ncol, m6_func, m6_fjac, m6_pjac, m6_fpjac, m6_fhess_vec, node, nnodes, np, p_init, L0, yhat_init, true, 0.0, 0.0, [](double xi, double *dst) {
            const double ch = std::cosh(2.0 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(2.0 * xi);
            dst[0] = s2;
            dst[1] = -4.0 * th * s2;
            dst[2] = 0.4 * std::exp(-0.08 * std::max(xi, 0.0)) * 0.5 * (1.0 + th);
        });

        TWIST::Pulse::PulseAutoInitConfig cfg;
        cfg.solve_tol = 1e-13;
        cfg.solve_geps = 1e-12;
        cfg.solve_min_nodes = 15;
        cfg.solve_max_nodes = 200;
        TWIST_TEST_CHECK_MSG(col.autoInitializePulse(cfg, true, -1), "autoInitializePulse failed on Model 6");

        std::vector<double> r(col.NUnknowns() + 2, 0.0), yp(col.NUnknowns() + 2, 0.0);
        col.evaluatePulseResidual(r.data(), yp.data());
        const double rnorm = norm2(r.data(), col.NUnknowns() + 2);
        const TWIST::Pulse::PulseTailMetrics tm = col.computeTailMetrics();

        TWIST_TEST_CHECK_MSG(std::abs(col.slowestUnstableRate() - 4.0) < 1e-10, "Model 6 mu_u mismatch");
        TWIST_TEST_CHECK_MSG(std::abs(col.slowestStableRate() - 0.08) < 1e-10, "Model 6 mu_s mismatch");
        TWIST_TEST_CHECK_MSG(!col.leftTailOscillatory() && !col.rightTailOscillatory(), "Model 6 oscillatory flags should be false");
        TWIST_TEST_CHECK_MSG(rnorm < 1e-12, fmt::format("Model 6 residual too large: {:.3e}", rnorm));
        TWIST_TEST_CHECK_MSG(std::abs(col.waveSpeed() - 0.7) < 1e-9, "Model 6 wave speed mismatch");
        TWIST_TEST_CHECK_MSG(col.spatialPeriod() > 2.0 * L0, "Model 6 domain should have grown");
        TWIST_TEST_CHECK_MSG(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-3, "Model 6 linearity defect too large");
        TWIST_TEST_CHECK_MSG(tm.transversality0 > 0.2 && tm.transversality1 > 0.2, "Model 6 transversality too small");
        TWIST_TEST_CHECK_MSG(tm.d0 > 1e-6 * tm.amplitude && tm.d1 > 1e-6 * tm.amplitude, "Model 6 fast tail trimmed above noise floor");
    }

    void test_saddle_focus_auto_init(TestContext &)
    {
        constexpr size_t node = 4;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 51;
        const double L0 = 12.0;
        const double yhat_init[node] = { 0.0, 0.0, 0.0, 0.0 };
        double p_init[np] = { 0.65, 1.0 };

        TWIST::Pulse::PulseCollocator col = build_pulse_collocator(ncol, m7_func, m7_fjac, m7_pjac, m7_fpjac, m7_fhess_vec, node, nnodes, np, p_init, L0, yhat_init, true, 0.0, 0.0, [](double xi, double *dst) {
            const double ch = std::cosh(0.5 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(0.5 * xi);
            dst[0] = s2;
            dst[1] = -th * s2;
            dst[2] = 0.0;
            dst[3] = 0.0;
        });

        TWIST::Pulse::PulseAutoInitConfig cfg;
        cfg.solve_tol = 1e-13;
        cfg.solve_geps = 1e-12;
        cfg.solve_min_nodes = 20;
        cfg.solve_max_nodes = 250;
        TWIST_TEST_CHECK_MSG(col.autoInitializePulse(cfg, true, -1), "autoInitializePulse failed on Model 7");

        std::vector<double> r(col.NUnknowns() + 2, 0.0), yp(col.NUnknowns() + 2, 0.0);
        col.evaluatePulseResidual(r.data(), yp.data());
        const double rnorm = norm2(r.data(), col.NUnknowns() + 2);
        const TWIST::Pulse::PulseTailMetrics tm = col.computeTailMetrics();

        TWIST_TEST_CHECK_MSG(std::abs(col.slowestUnstableRate() - 1.0) < 1e-10, "Model 7 mu_u mismatch");
        TWIST_TEST_CHECK_MSG(std::abs(col.slowestStableRate() - 0.25) < 1e-10, "Model 7 mu_s mismatch");
        TWIST_TEST_CHECK_MSG(!col.leftTailOscillatory() && col.rightTailOscillatory(), "Model 7 oscillatory flags mismatch");
        TWIST_TEST_CHECK_MSG(rnorm < 1e-12, fmt::format("Model 7 residual too large: {:.3e}", rnorm));
        TWIST_TEST_CHECK_MSG(std::abs(col.waveSpeed() - 0.7) < 1e-9, "Model 7 wave speed mismatch");
        TWIST_TEST_CHECK_MSG(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-3, "Model 7 linearity defect too large");
        TWIST_TEST_CHECK_MSG(tm.transversality0 > 0.2 && tm.transversality1 > 0.2, "Model 7 transversality too small");
    }
} // namespace TWIST::Tests::PulseTests

#endif // TWIST_INCLUDE_TRAVELING_PULSE
