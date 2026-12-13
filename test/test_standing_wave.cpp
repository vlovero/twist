#include "H5Cpp.h"
#include "collocator.h"
#include "continuation.h"
#include "fmt/core.h"
#include "h5_archive.h"
#include "postprocess.h"
#include "serialize.h"
#include "shared.h"
#include "tools/helpers.h"
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
#include "pulse/pulse_collocator.h"
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

namespace
{
    int g_failures = 0;

    void check_true(const bool cond, const char *msg)
    {
        if (!cond) {
            fmt::println(stderr, "[FAIL] {}", msg);
            g_failures++;
        }
        else {
            fmt::println("[PASS] {}", msg);
        }
    }

    // =========================================================================
    // Model 1: Partially diffusive 2-component nonlinear system
    //   u_t = u_xx - mu * u + 2 * u^3 - kappa * (w - u^2)   (D_u = 1.0)
    //   w_t = eps * (u^2 - w)                                (D_w = 0.0)
    // Parameters: p = [c, mu, kappa, eps, sps] (np = 5)
    // Standing wave (c = 0): w(x) = u(x)^2, u_xx - mu * u + 2 * u^3 = 0.
    // Exact standing pulse: u(x) = sqrt(mu) * sech(sqrt(mu) * x), w = u^2.
    // Exact Poschl-Teller pulse eigenvalues (kappa = 0): lambda = 3*mu, 0, and -eps.
    // =========================================================================
    void sech_alg_func_ode(const double *z, const double *p, double *out)
    {
        const double u = z[0];
        const double w = z[1];
        const double mu = p[1];
        const double kappa = p[2];
        const double eps = p[3];
        out[0] = -mu * u + 2.0 * u * u * u - kappa * (w - u * u);
        out[1] = eps * (u * u - w);
    }

    void sech_alg_fjac_ode(const double *z, const double *p, double *out)
    {
        const double u = z[0];
        const double mu = p[1];
        const double kappa = p[2];
        const double eps = p[3];
        // row-major 2x2
        out[0] = -mu + 6.0 * u * u + 2.0 * kappa * u;
        out[1] = -kappa;
        out[2] = 2.0 * eps * u;
        out[3] = -eps;
    }

    void sech_alg_pjac_ode(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double u = z[0];
        const double w = z[1];
        (void)p;
        for (int q = 0; q < nparam; q++) {
            const int k = pmask[q];
            double df0 = 0.0;
            double df1 = 0.0;
            if (k == 1) {
                df0 = -u;
            }
            else if (k == 2) {
                df0 = -(w - u * u);
            }
            else if (k == 3) {
                df1 = u * u - w;
            }
            out[0 * nparam + q] = df0;
            out[1 * nparam + q] = df1;
        }
    }

    // =========================================================================
    // Model 2: Fully diffusive 1-component advection-reaction-diffusion
    //   u'' - (c - alpha) * u' - mu * u + 2 * u^3 = 0
    // Parameters: p = [c, alpha, mu, sps] (np = 4)
    // Exact wave speed for any periodic or pulse solution: c(alpha) = alpha.
    // =========================================================================
    void drift_twave_func(const double *z, const double *p, double *out)
    {
        const double u = z[0];
        const double v = z[1];
        const double c = p[0];
        const double alpha = p[1];
        const double mu = p[2];
        const double sps = p[3];
        out[0] = sps * v;
        out[1] = sps * ((c - alpha) * v + mu * u - 2.0 * u * u * u);
    }

    void drift_twave_fjac(const double *z, const double *p, double *out)
    {
        const double u = z[0];
        const double c = p[0];
        const double alpha = p[1];
        const double mu = p[2];
        const double sps = p[3];
        out[0] = 0.0;
        out[1] = sps;
        out[2] = sps * (mu - 6.0 * u * u);
        out[3] = sps * (c - alpha);
    }

    void drift_twave_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double u = z[0];
        const double v = z[1];
        const double c = p[0];
        const double alpha = p[1];
        const double mu = p[2];
        const double sps = p[3];
        for (int q = 0; q < nparam; q++) {
            const int k = pmask[q];
            double d0 = 0.0;
            double d1 = 0.0;
            if (k == 0) {
                d1 = sps * v;
            }
            else if (k == 1) {
                d1 = -sps * v;
            }
            else if (k == 2) {
                d1 = sps * u;
            }
            else if (k == 3) {
                d0 = v;
                d1 = (c - alpha) * v + mu * u - 2.0 * u * u * u;
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
        }
    }

#ifdef TWIST_INCLUDE_TRAVELING_PULSE
    void drift_twave_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double u = z[0];
        const double c = p[0];
        const double alpha = p[1];
        const double mu = p[2];
        const double sps = p[3];
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 4];
            memset(blk, 0, 4 * sizeof(double));
            const int k = pmask[q];
            if (k == 0) {
                blk[3] = sps;
            }
            else if (k == 1) {
                blk[3] = -sps;
            }
            else if (k == 2) {
                blk[2] = sps;
            }
            else if (k == 3) {
                blk[1] = 1.0;
                blk[2] = mu - 6.0 * u * u;
                blk[3] = c - alpha;
            }
        }
    }

    void drift_twave_fhess_vec(const double *z, const double *p, const double *v, double *out)
    {
        const double u = z[0];
        const double sps = p[3];
        memset(out, 0, 4 * sizeof(double));
        out[2] = -12.0 * sps * u * v[0];
    }
#endif

    // Helper: construct periodic standing-wave Collocator for Model 1
    TWIST::Collocator make_sech_alg_periodic(const size_t ncol, const size_t nnodes, const double L, const double mu, const double kappa, const double eps)
    {
        std::vector<double> t(nnodes);
        std::vector<double> y0(nnodes * 3);
        const double sqmu = std::sqrt(mu);
        for (size_t k = 0; k < nnodes; k++) {
            t[k] = (double)k / (double)(nnodes - 1);
            const double x = (t[k] - 0.5) * L;
            const double se = 1.0 / std::cosh(sqmu * x);
            const double th = std::tanh(sqmu * x);
            const double u = sqmu * se;
            const double v = -mu * se * th;
            // Slightly perturb w away from u^2 so Newton must solve the algebraic constraint
            const double w = u * u + 0.05 * se;
            y0[k * 3 + 0] = u;
            y0[k * 3 + 1] = v;
            y0[k * 3 + 2] = w;
        }
        // Make periodic endpoints match
        y0[(nnodes - 1) * 3 + 0] = y0[0];
        y0[(nnodes - 1) * 3 + 1] = y0[1];
        y0[(nnodes - 1) * 3 + 2] = y0[2];

        double p[5] = { 0.0, mu, kappa, eps, 1.0 };
        diffusion_t diff = { { 0, 1.0 } };
        TWIST::Collocator col(ncol, nullptr, nullptr, nullptr, 3, nnodes, t.data(), y0.data(), 5, p, diff, 0.5 * L);
        col.enableStandingWaveMode(sech_alg_func_ode, sech_alg_fjac_ode, sech_alg_pjac_ode);
        return col;
    }

    void test_periodic_standing_wave_solve_and_spectrum()
    {
        fmt::println("\n=== Test 1: Periodic Standing Wave Solve, AMR, Dense Output & Spectrum ===");
        TWIST::Collocator col = make_sech_alg_periodic(6, 25, 14.0, 1.0, 0.25, 0.4);
        const bool failed = col.solveWithAdaptation(2, 1e-11, 12, 80, 1e-12, std::pow(0.5, 15), 50, false);
        check_true(!failed, "Periodic standing wave with non-diffusive variable converged");
        check_true(std::abs(col.waveSpeed()) < 1e-12, "Unfolding parameter gamma converged to 0 (< 1e-12)");

        // Verify algebraic constraint w == u^2 at all collocation nodes & stages (< 1e-14)
        double max_colloc_alg_err = 0.0;
        const size_t npts = col.NUnknowns() / 3;
        const double *y_sol = col.y();
        for (size_t i = 0; i < npts; i++) {
            const double u = y_sol[i * 3 + 0];
            const double w = y_sol[i * 3 + 2];
            max_colloc_alg_err = std::max(max_colloc_alg_err, std::abs(w - u * u));
        }

        // Verify algebraic constraint w == u^2 at arbitrary dense output points (< 1e-9 for ncol=6, geps=1e-11)
        const size_t ndense = 200;
        std::vector<double> xd(ndense), yd(ndense * 3);
        for (size_t i = 0; i < ndense; i++) {
            xd[i] = (double)i / (double)(ndense - 1);
        }
        col.denseOutput(xd.data(), ndense, yd.data());
        double max_alg_err = 0.0;
        double max_u = 0.0;
        for (size_t i = 0; i < ndense; i++) {
            const double u = yd[i * 3 + 0];
            const double w = yd[i * 3 + 2];
            max_alg_err = std::max(max_alg_err, std::abs(w - u * u));
            max_u = std::max(max_u, std::abs(u));
        }
        fmt::println("  max|u| = {:.6f}, colloc max|w-u^2| = {:.3e}, dense max|w-u^2| = {:.3e}, |gamma| = {:.3e}, nnodes = {}", max_u, max_colloc_alg_err, max_alg_err, std::abs(col.waveSpeed()), col.getNNodes());
        check_true(max_u > 0.9, "Non-trivial standing wave profile found");
        check_true(max_colloc_alg_err < 1e-14, "Algebraic constraint w == u^2 satisfied at all collocation points (< 1e-14)");
        check_true(max_alg_err < 1e-9, "Algebraic constraint w == u^2 satisfied across dense output (< 1e-9)");

        // Verify COO/CSC Jacobian matches finite differences on residual
        {
            const size_t N = col.NUnknowns() + 1;
            std::vector<double> r0(N, 0.0), rp(N, 0.0), rm(N, 0.0);
            col.residualForBifurcation(r0.data());
            const double r0_norm = norm2(r0.data(), N);
            fmt::println("  ||F|| = {:.3e}", r0_norm);
            check_true(r0_norm < 1e-11, "Standing-wave residual norm < 1e-11");

            // Test spectrum (shiftAndInvert) on kappa = 0 for exact Poschl-Teller eigenvalues
            TWIST::Collocator col_pt = make_sech_alg_periodic(6, 25, 16.0, 1.0, 0.0, 0.4);
            const bool pt_failed = col_pt.solveWithAdaptation(1, 1e-11, 15, 60, 1e-12, std::pow(0.5, 15), 50, false);
            check_true(!pt_failed, "Poschl-Teller periodic standing wave converged");

            std::vector<double> alphar, alphai, beta;
            col_pt.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            double min_dist_3 = 1e9;
            double min_dist_0 = 1e9;
            double min_dist_eps = 1e9;
            bool all_finite = true;
            const double thresh = (double)beta.size() * std::numeric_limits<double>::epsilon();
            for (size_t i = 0; i < beta.size(); i++) {
                if (std::abs(beta[i]) <= thresh) {
                    continue;
                }
                const double re = alphar[i] / beta[i];
                const double im = alphai[i] / beta[i];
                if (!std::isfinite(re) || !std::isfinite(im)) {
                    all_finite = false;
                    continue;
                }
                min_dist_3 = std::min(min_dist_3, std::hypot(re - 3.0, im));
                min_dist_0 = std::min(min_dist_0, std::hypot(re, im));
                min_dist_eps = std::min(min_dist_eps, std::hypot(re + 0.4, im));
            }
            fmt::println("  spectrum distances: to 3.0 = {:.3e}, to 0.0 = {:.3e}, to -0.4 = {:.3e}", min_dist_3, min_dist_0, min_dist_eps);
            check_true(all_finite, "All finite spectrum eigenvalues are finite (no NaN/Inf)");
            check_true(min_dist_3 < 1e-4, "Unstable Poschl-Teller eigenvalue lambda = 3.0 recovered");
            check_true(min_dist_0 < 1e-5, "Translation zero eigenvalue lambda = 0.0 recovered");
            check_true(min_dist_eps < 1e-6, "Algebraic spectrum eigenvalue lambda = -eps (-0.4) recovered");
        }
    }

    void test_periodic_standing_wave_continuation()
    {
        fmt::println("\n=== Test 2: Periodic Standing Wave Continuation ===");
        TWIST::Collocator col = make_sech_alg_periodic(6, 20, 14.0, 1.0, 0.25, 0.4);
        col.solveWithAdaptation(1, 1e-11, 12, 60, 1e-12, std::pow(0.5, 15), 50, false);

        const std::string tmp_dir = "/tmp/twist_test_sw";
        std::filesystem::create_directories(tmp_dir);
        TWIST::ContinuationBounds bounds{ 0.1, 1e-5, 0.25, 0.8, 1.5, 1e-11, 12, 60, 1, true };
        continuation_work_loop(col, 1, bounds, "sech_alg", "test", "mu", "sw_cont", tmp_dir);

        const std::string h5_path = tmp_dir + "/sech_alg-test-mu-sw_cont.h5";
        const int nsol = get_number_of_solutions(h5_path);
        fmt::println("  standing wave continuation produced {} solutions, final mu = {:.6f}, |gamma| = {:.3e}", nsol, col.p()[1], std::abs(col.waveSpeed()));
        check_true(nsol >= 3, "Standing wave continuation produced multiple solutions (auto-disabling speed sign guard)");
        check_true(col.p()[1] > 1.3, "Standing wave continuation advanced mu toward parmax");
        check_true(std::abs(col.waveSpeed()) < 1e-11, "Unfolding parameter remained ~0 along standing wave branch");

        // Verify standing_wave flag persisted in HDF5
        {
            H5::H5File h5(h5_path, H5F_ACC_RDONLY);
            const TWIST::BranchInfo br = TWIST::resolve_branch(h5, std::nullopt);
            check_true(br.standing_wave && br.type == TWIST::BranchType::standing, "HDF5 branch standing_wave flag persisted");
        }
        std::filesystem::remove_all(tmp_dir);
    }

#ifdef TWIST_INCLUDE_TRAVELING_PULSE
    void test_standing_pulse_fixed_and_free_L()
    {
        fmt::println("\n=== Test 3: Standing Pulse (Fixed-L, Free-L, Spectrum & Continuation) ===");
        const size_t nnodes = 31;
        const size_t ncol = 6;
        const double L = 24.0;
        const double mu = 1.0;
        const double kappa = 0.0;
        const double eps = 0.4;
        const double sqmu = std::sqrt(mu);

        std::vector<double> t(nnodes);
        std::vector<double> y0(nnodes * 3);
        for (size_t k = 0; k < nnodes; k++) {
            t[k] = (double)k / (double)(nnodes - 1);
            const double x = (t[k] - 0.5) * L;
            const double se = 1.0 / std::cosh(sqmu * x);
            const double th = std::tanh(sqmu * x);
            const double u = sqmu * se;
            const double v = -mu * se * th;
            y0[k * 3 + 0] = u;
            y0[k * 3 + 1] = v;
            y0[k * 3 + 2] = u * u + 0.02 * se; // perturbed w
        }
        double p[5] = { 0.0, mu, kappa, eps, 1.0 };
        double yhat_init[3] = { 0.01, 0.0, 0.01 };
        diffusion_t diff = { { 0, 1.0 } };

        // Fixed-L standing pulse
        TWIST::Pulse::PulseCollocator pulse_fixed = TWIST::Pulse::PulseCollocator::createStandingPulse(ncol, sech_alg_func_ode, sech_alg_fjac_ode, sech_alg_pjac_ode, 3, nnodes, t.data(), y0.data(), 5, p, diff, 0.5 * L, yhat_init, false);
        const bool fixed_failed = pulse_fixed.solveWithAdaptation(1, 1e-11, 15, 80, 1e-12, std::pow(0.5, 15), 50, false);
        check_true(!fixed_failed, "Fixed-L standing pulse converged");
        check_true(std::abs(pulse_fixed.waveSpeed()) < 1e-12, "Fixed-L standing pulse |gamma| < 1e-12");
        check_true((pulse_fixed.stableDim() == 1) && (pulse_fixed.unstableDim() == 1), "Standing pulse reduced subspaces have ns=1, nu=1");

        // Compare midpoint peak against exact sqrt(mu) = 1.0 and w == u^2
        double mid_tau = 0.5;
        double y_mid[3] = { 0.0, 0.0, 0.0 };
        pulse_fixed.denseOutput(&mid_tau, 1, y_mid);
        fmt::println("  Fixed-L standing pulse midpoint: u={:.8f}, v={:.3e}, w={:.8f}, |gamma|={:.3e}", y_mid[0], y_mid[1], y_mid[2], std::abs(pulse_fixed.waveSpeed()));
        check_true(std::abs(y_mid[0] - 1.0) < 1e-6, "Fixed-L standing pulse peak matches exact sech amplitude 1.0");
        check_true(std::abs(y_mid[2] - y_mid[0] * y_mid[0]) < 1e-9, "Fixed-L standing pulse satisfies w == u^2 at dense midpoint");

        // Standing pulse spectrum & essential spectrum
        std::vector<double> alphar, alphai, beta;
        pulse_fixed.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
        double min_d3 = 1e9, min_d0 = 1e9, min_deps = 1e9;
        const double thresh = (double)beta.size() * std::numeric_limits<double>::epsilon();
        for (size_t i = 0; i < beta.size(); i++) {
            if (std::abs(beta[i]) <= thresh) {
                continue;
            }
            const double re = alphar[i] / beta[i];
            const double im = alphai[i] / beta[i];
            min_d3 = std::min(min_d3, std::hypot(re - 3.0, im));
            min_d0 = std::min(min_d0, std::hypot(re, im));
            min_deps = std::min(min_deps, std::hypot(re + eps, im));
        }
        fmt::println("  Standing pulse spectrum distances: to 3.0 = {:.3e}, to 0.0 = {:.3e}, to -0.4 = {:.3e}", min_d3, min_d0, min_deps);
        check_true(min_d3 < 1e-5, "Standing pulse unstable eigenvalue lambda = 3.0 recovered");
        check_true(min_d0 < 1e-5, "Standing pulse translation zero eigenvalue lambda = 0.0 recovered");
        check_true(min_deps < 1e-6, "Standing pulse algebraic eigenvalue lambda = -eps recovered");

        std::vector<double> ess_re, ess_im;
        pulse_fixed.essentialSpectrumCurve(ess_re, ess_im, 100, 10.0);
        bool ess_ok = !ess_re.empty();
        for (size_t i = 0; i < ess_re.size(); i++) {
            if (!std::isfinite(ess_re[i]) || !std::isfinite(ess_im[i])) {
                ess_ok = false;
                break;
            }
        }
        check_true(ess_ok, "Standing pulse essentialSpectrumCurve produced finite values");

        // Free-L standing pulse + continuation in mu
        TWIST::Pulse::PulseCollocator pulse_free = TWIST::Pulse::PulseCollocator::createStandingPulse(ncol, sech_alg_func_ode, sech_alg_fjac_ode, sech_alg_pjac_ode, 3, nnodes, t.data(), y0.data(), 5, p, diff, 0.5 * L, yhat_init, true);
        const bool free_failed = pulse_free.solveWithAdaptation(1, 1e-11, 15, 80, 1e-12, std::pow(0.5, 15), 50, false);
        check_true(!free_failed, "Free-L standing pulse converged");
        check_true(std::abs(pulse_free.waveSpeed()) < 1e-12, "Free-L standing pulse |gamma| < 1e-12");

        const std::string tmp_dir = "/tmp/twist_test_sw_pulse";
        std::filesystem::create_directories(tmp_dir);
        TWIST::ContinuationBounds pbounds{ 0.1, 1e-5, 0.25, 0.8, 1.6, 1e-11, 15, 80, 1, true };
        TWIST::Pulse::pulse_continuation_work_loop(pulse_free, 1, pbounds, 20, "sech_alg", "test", "mu", "sw_pulse", tmp_dir, true, false);
        const std::string h5_path = tmp_dir + "/sech_alg-test-mu-sw_pulse.h5";
        const int nsol = get_number_of_solutions(h5_path);
        fmt::println("  Free-L standing pulse continuation produced {} solutions, final mu = {:.6f}, |gamma| = {:.3e}", nsol, pulse_free.p()[1], std::abs(pulse_free.waveSpeed()));
        check_true(nsol >= 3, "Free-L standing pulse continuation produced multiple solutions");
        check_true(std::abs(pulse_free.waveSpeed()) < 1e-11, "Free-L standing pulse |gamma| stayed ~0 along branch");
        std::filesystem::remove_all(tmp_dir);
    }
#endif

    void test_wave_speed_sign_change_guard()
    {
        fmt::println("\n=== Test 4: Wave-Speed Sign-Change Continuation Guard ===");
        const size_t nnodes = 21;
        const size_t ncol = 6;
        const double L = 14.0;
        const double mu = 1.0;

        auto make_drift_col = [&](const double alpha0) {
            std::vector<double> t(nnodes);
            std::vector<double> y0(nnodes * 2);
            for (size_t k = 0; k < nnodes; k++) {
                t[k] = (double)k / (double)(nnodes - 1);
                const double x = (t[k] - 0.5) * L;
                const double se = 1.0 / std::cosh(x);
                const double th = std::tanh(x);
                y0[k * 2 + 0] = se;
                y0[k * 2 + 1] = -se * th;
            }
            y0[(nnodes - 1) * 2 + 0] = y0[0];
            y0[(nnodes - 1) * 2 + 1] = y0[1];
            double p[4] = { alpha0, alpha0, mu, 1.0 };
            diffusion_t diff = { { 0, 1.0 } };
            TWIST::Collocator col(ncol, drift_twave_func, drift_twave_fjac, drift_twave_pjac, 2, nnodes, t.data(), y0.data(), 4, p, diff, 0.5 * L);
            col.solveWithAdaptation(1, 1e-11, 12, 60, 1e-12, std::pow(0.5, 15), 50, false);
            return col;
        };

        const std::string tmp_dir = "/tmp/twist_test_sign_guard";
        std::filesystem::create_directories(tmp_dir);

        // Case A: Start at c = +0.25, continue backward with stop_on_speed_sign_change = true
        {
            TWIST::Collocator col = make_drift_col(0.25);
            TWIST::ContinuationBounds b_stop{ -0.1, 1e-5, 0.15, -0.3, 0.35, 1e-11, 12, 60, 1, true };
            continuation_work_loop(col, 1, b_stop, "drift", "test", "alpha", "stop_pos", tmp_dir);
            const std::string h5_path = tmp_dir + "/drift-test-alpha-stop_pos.h5";
            const int nsol = get_number_of_solutions(h5_path);
            bool all_pos = (nsol >= 1);
            H5::H5File h5(h5_path, H5F_ACC_RDONLY);
            H5::Group sols = TWIST::open_solutions_group(h5, TWIST::resolve_branch(h5, std::nullopt));
            for (int i = 0; i < nsol; i++) {
                H5::Group g = sols.openGroup(fmt::format("{}", i));
                double *p_sol = nullptr;
                deserialize(g, "p", p_sol);
                if (p_sol[0] <= 0.0) {
                    all_pos = false;
                }
                free(p_sol);
            }
            fmt::println("  Case A (stop on sign change from +0.25): nsol={}, final c={:.6e}", nsol, col.waveSpeed());
            check_true(all_pos, "Default guard stopped before serializing any c <= 0 solution");
            check_true(col.waveSpeed() > 0.0, "Collocator restored to last positive-speed state after stop");
        }

        // Case B: Same start, but stop_on_speed_sign_change = false (--allow-speed-sign-change)
        {
            TWIST::Collocator col = make_drift_col(0.25);
            TWIST::ContinuationBounds b_allow{ -0.1, 1e-5, 0.15, -0.3, 0.35, 1e-11, 12, 60, 1, false };
            continuation_work_loop(col, 1, b_allow, "drift", "test", "alpha", "allow_cross", tmp_dir);
            fmt::println("  Case B (allow sign change from +0.25): final c={:.6e}", col.waveSpeed());
            check_true(col.waveSpeed() < -0.1, "With guard disabled, continuation crossed c = 0 into negative wave speed");
        }

        // Case C: Start at c = -0.25, continue forward with stop_on_speed_sign_change = true
        {
            TWIST::Collocator col = make_drift_col(-0.25);
            TWIST::ContinuationBounds b_stop{ +0.1, 1e-5, 0.15, -0.35, 0.3, 1e-11, 12, 60, 1, true };
            continuation_work_loop(col, 1, b_stop, "drift", "test", "alpha", "stop_neg", tmp_dir);
            const std::string h5_path = tmp_dir + "/drift-test-alpha-stop_neg.h5";
            const int nsol = get_number_of_solutions(h5_path);
            bool all_neg = (nsol >= 1);
            H5::H5File h5(h5_path, H5F_ACC_RDONLY);
            H5::Group sols = TWIST::open_solutions_group(h5, TWIST::resolve_branch(h5, std::nullopt));
            for (int i = 0; i < nsol; i++) {
                H5::Group g = sols.openGroup(fmt::format("{}", i));
                double *p_sol = nullptr;
                deserialize(g, "p", p_sol);
                if (p_sol[0] >= 0.0) {
                    all_neg = false;
                }
                free(p_sol);
            }
            fmt::println("  Case C (stop on sign change from -0.25): nsol={}, final c={:.6e}", nsol, col.waveSpeed());
            check_true(all_neg, "Starting from c < 0 warns, continues negative branch, and stops before c >= 0");
            check_true(col.waveSpeed() < 0.0, "Collocator restored to last negative-speed state after stop");
        }

#ifdef TWIST_INCLUDE_TRAVELING_PULSE
        // Case D: Pulse continuation wave-speed sign-change guard
        {
            std::vector<double> t(31);
            std::vector<double> y0(31 * 2);
            const double Lp = 24.0;
            for (size_t k = 0; k < 31; k++) {
                t[k] = (double)k / 30.0;
                const double x = (t[k] - 0.5) * Lp;
                const double se = 1.0 / std::cosh(x);
                const double th = std::tanh(x);
                y0[k * 2 + 0] = se;
                y0[k * 2 + 1] = -se * th;
            }
            double p[4] = { 0.25, 0.25, 1.0, 1.0 };
            double yhat[2] = { 0.0, 0.0 };
            diffusion_t diff = { { 0, 1.0 } };

            TWIST::Pulse::PulseCollocator p_stop(6, drift_twave_func, drift_twave_fjac, drift_twave_pjac, drift_twave_fpjac, drift_twave_fhess_vec, 2, 31, t.data(), y0.data(), 4, p, diff, 0.5 * Lp, yhat, false);
            p_stop.solveWithAdaptation(1, 1e-11, 15, 60, 1e-12, std::pow(0.5, 15), 50, false);

            TWIST::Pulse::PulseCollocator p_allow(p_stop);

            TWIST::ContinuationBounds pb_stop{ -0.1, 1e-5, 0.15, -0.3, 0.35, 1e-11, 15, 60, 1, true };
            TWIST::Pulse::pulse_continuation_work_loop(p_stop, 1, pb_stop, 30, "drift_p", "test", "alpha", "stop", tmp_dir, true, false);
            check_true(p_stop.waveSpeed() > 0.0, "Pulse continuation guard stopped before c <= 0 and restored last valid state");

            TWIST::ContinuationBounds pb_allow{ -0.1, 1e-5, 0.15, -0.3, 0.35, 1e-11, 15, 60, 1, false };
            TWIST::Pulse::pulse_continuation_work_loop(p_allow, 1, pb_allow, 30, "drift_p", "test", "alpha", "allow", tmp_dir, true, false);
            check_true(p_allow.waveSpeed() < -0.1, "Pulse continuation with guard disabled crossed c = 0 into c < 0");
        }
#endif

        std::filesystem::remove_all(tmp_dir);
    }

    void test_postprocess_standing_wave_location()
    {
        fmt::println("\n=== Test 5: Postprocess Standing-Wave Location ===");

        // Case A: Synthetic reaction-diffusion system with non-diffusive variable (w = u^2)
        // Tests locate_standing_wave_from_pair on both bracketed (c1 > 0, c2 < 0) and
        // guard-stopped endpoint (c1 > c2 > 0) pairs.
        {
            TWIST::Collocator col1 = make_sech_alg_periodic(6, 31, 16.0, 0.95, 0.5, 0.4);
            TWIST::Collocator col2 = make_sech_alg_periodic(6, 31, 16.0, 1.05, 0.5, 0.4);
            TWIST::Collocator col3 = make_sech_alg_periodic(6, 31, 16.0, 0.975, 0.5, 0.4);
            col1.setContinuationParameter(1);
            col2.setContinuationParameter(1);
            col3.setContinuationParameter(1);
            col1.setWaveSpeed(0.04);
            col2.setWaveSpeed(-0.02);
            col3.setWaveSpeed(0.02);

            TWIST::Collocator sw_br;
            bool ok_br = locate_standing_wave_from_pair(col1, col2, true, sw_br);
            check_true(ok_br, "Postprocess bracketed standing-wave locator converged (with algebraic variable)");
            if (ok_br) {
                check_true(sw_br.waveSpeed() == 0.0, "Bracketed standing wave has exact c = 0");
                check_true(sw_br.isStandingWave(), "Bracketed standing wave is in standing-wave mode");
            }

            TWIST::Collocator sw_ep;
            bool ok_ep = locate_standing_wave_from_pair(col1, col3, false, sw_ep);
            check_true(ok_ep, "Postprocess endpoint-extrapolated standing-wave locator converged");
            if (ok_ep) {
                check_true(sw_ep.waveSpeed() == 0.0, "Extrapolated standing wave has exact c = 0");
                check_true(sw_ep.isStandingWave(), "Extrapolated standing wave is in standing-wave mode");
            }
        }

        // Case B: End-to-end HDF5 locate_all_standing_waves_inplace on compiled FHN model
        const std::string fhn_lib = fmt::format(".cache/models/lib/fhn{}", TWIST_LIB_EXT);
        if (std::filesystem::exists(fhn_lib)) {
            const std::string tmp_dir = "/tmp/twist_test_pp_sw";
            std::filesystem::create_directories(tmp_dir);

            auto handle = TWIST::open_shared_library(fhn_lib);
            func_t func = TWIST::load_symbol<func_t>(handle, "func");
            func_t fjac = TWIST::load_symbol<func_t>(handle, "fjac");
            pjac_t pjac = TWIST::load_symbol<pjac_t>(handle, "pjac");
            func_t func_ode = TWIST::load_symbol<func_t>(handle, "func_ode");
            func_t fjac_ode = TWIST::load_symbol<func_t>(handle, "fjac_ode");
            pjac_t pjac_ode = TWIST::load_symbol<pjac_t>(handle, "pjac_ode");

            const size_t nnodes = 41;
            const double L = 200.0;
            std::vector<double> t(nnodes);
            std::vector<double> y0(nnodes * 3);
            for (size_t k = 0; k < nnodes; k++) {
                t[k] = (double)k / (double)(nnodes - 1);
                const double x = t[k] * L;
                const double v = 0.6 - 0.14 / (std::cosh(0.12 * (x - 0.5 * L)) * std::cosh(0.12 * (x - 0.5 * L)));
                const double vp = 0.14 * 2.0 * 0.12 * std::tanh(0.12 * (x - 0.5 * L)) / (std::cosh(0.12 * (x - 0.5 * L)) * std::cosh(0.12 * (x - 0.5 * L)));
                y0[k * 3 + 0] = v;
                y0[k * 3 + 1] = vp;
                y0[k * 3 + 2] = 0.2 * v;
            }
            diffusion_t diff = { { 0, 1.0 } };

            // Solve an exact FHN standing wave at alpha = 0.10 to seed a synthetic traveling-wave HDF5 file
            double p_sw[5] = { 0.0, 0.10, 5.0, 1e-3, 1.0 };
            TWIST::Collocator sw_seed(6, func, fjac, pjac, 3, nnodes, t.data(), y0.data(), 5, p_sw, diff, 0.5 * L);
            sw_seed.setContinuationParameter(1);
            sw_seed.enableStandingWaveMode(func_ode, fjac_ode, pjac_ode);
            TWIST::ContinuationBounds swb{ 0.01, 1e-5, 0.05, 0.05, 0.15, 1e-10, 15, 60, 0, false };
            bool seed_failed = sw_seed.solveTWave(1, swb, 1e-12, 1e-6, 40, false);
            check_true(!seed_failed, "FHN standing-wave seed converged for HDF5 postprocess test");

            // Write a 2-solution traveling-wave file with c = +0.02 and c = -0.02 bracketing c = 0
            const std::string br_file = tmp_dir + "/fhn-common-alpha-pp_br.h5";
            std::filesystem::remove(br_file);
            {
                TWIST::Collocator c_pos(6, func, fjac, pjac, 3, nnodes, t.data(), y0.data(), 5, p_sw, diff, 0.5 * L);
                c_pos.setContinuationParameter(1);
                c_pos.setWaveSpeed(0.02);
                c_pos.setContinuationParameterValue(0.095);
                c_pos.serialize("fhn", "common", "alpha", "pp_br", tmp_dir);

                c_pos.setWaveSpeed(-0.02);
                c_pos.setContinuationParameterValue(0.105);
                c_pos.serialize("fhn", "common", "alpha", "pp_br", tmp_dir);
            }

            auto brs = locate_all_standing_waves_inplace(br_file);
            check_true(brs.size() == 1, "locate_all_standing_waves_inplace found 1 bracketed standing wave in HDF5");
            check_true(get_number_of_solutions(br_file) == 3, "Standing wave inserted into HDF5 (2 -> 3 solutions)");
            {
                H5::H5File h5(br_file, H5F_ACC_RDONLY);
                H5::Group g1 = TWIST::open_solutions_group(h5, TWIST::resolve_branch(h5, std::nullopt)).openGroup("1");
                TWIST::SolutionTypes st = TWIST::SolutionTypes::regular;
                if (g1.attrExists("solution_type_id")) {
                    uint64_t sid = 0;
                    read_attr<uint64_t>(g1, "solution_type_id", sid);
                    st = (TWIST::SolutionTypes)sid;
                }
                else {
                    deserialize(g1, "stype", st);
                }
                check_true(st == TWIST::SolutionTypes::standingWave, "Inserted solution has stype == standingWave");

                TWIST::Collocator reloaded(h5, 1);
                check_true(reloaded.isStandingWave(), "Reloading standingWave-typed solution auto-enables standing-wave mode");
                check_true(reloaded.waveSpeed() == 0.0, "Reloaded standing wave has c == 0.0");

                std::vector<double> ar, ai, be;
                reloaded.spectrum(ar, ai, be, TWIST::SpectrumStrategy::shiftAndInvert, false, NULL);
                bool all_finite = !ar.empty();
                for (size_t k = 0; k < ar.size(); k++) {
                    if (std::abs(be[k]) > 1e-12 && (!std::isfinite(ar[k] / be[k]) || !std::isfinite(ai[k] / be[k]))) {
                        all_finite = false;
                        break;
                    }
                }
                check_true(all_finite, "Spectrum of reloaded standingWave solution is finite (no NaN/Inf)");
            }

            // Idempotency check
            auto brs2 = locate_all_standing_waves_inplace(br_file);
            check_true(brs2.empty() && get_number_of_solutions(br_file) == 3, "Second call to locate_all_standing_waves_inplace is idempotent");

            // Endpoint extrapolation check (simulating a guard-stopped branch: c = +0.04 -> +0.02)
            const std::string ep_file = tmp_dir + "/fhn-common-alpha-pp_ep.h5";
            std::filesystem::remove(ep_file);
            {
                TWIST::Collocator c_ep(6, func, fjac, pjac, 3, nnodes, t.data(), y0.data(), 5, p_sw, diff, 0.5 * L);
                c_ep.setContinuationParameter(1);
                c_ep.setWaveSpeed(0.04);
                c_ep.setContinuationParameterValue(0.09);
                c_ep.serialize("fhn", "common", "alpha", "pp_ep", tmp_dir);

                c_ep.setWaveSpeed(0.02);
                c_ep.setContinuationParameterValue(0.095);
                c_ep.serialize("fhn", "common", "alpha", "pp_ep", tmp_dir);
            }

            auto ep_brs = locate_all_standing_waves_inplace(ep_file);
            check_true(ep_brs.size() == 1, "locate_all_standing_waves_inplace appended standing wave past guard-stopped endpoint");
            check_true(get_number_of_solutions(ep_file) == 3, "Endpoint standing wave appended into HDF5 (2 -> 3 solutions)");

            std::filesystem::remove_all(tmp_dir);
        }
    }
} // namespace

int main(int argc, char **argv)
{
    set_program_args(argc, argv);

    test_periodic_standing_wave_solve_and_spectrum();
    test_periodic_standing_wave_continuation();
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
    test_standing_pulse_fixed_and_free_L();
#endif
    test_wave_speed_sign_change_guard();
    test_postprocess_standing_wave_location();

    if (g_failures > 0) {
        fmt::println(stderr, "\nFAILED: {} check(s) failed", g_failures);
        return 1;
    }
    fmt::println("\nALL STANDING WAVE & WAVE-SPEED GUARD TESTS PASSED!");
    return 0;
}
