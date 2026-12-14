#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "H5Cpp.h"
#include "h5_archive.h"
#include "libloader.h"
#include "numpy_like.h"
#include "postprocess.h"
#include "preprocess/radau_ivp_init.h"
#include "pulse/pulse_collocator.h"
#include "pulse_test_helpers.h"
#include "serialize.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace TWIST::Tests::PulseTests
{
    namespace
    {
        // =========================================================================
        // Coupled 3D Poschl-Teller traveling-pulse benchmark
        //
        // PDE in co-moving frame xi = x + c * t:
        //   u_t = u_{xi xi} - (c - c_star) * u_xi - u + 1.5 * u^2
        //   w_t = -c * w_xi - gamma * w + beta_couple * u
        //
        // Exact pulse at c = c_star: u(xi) = sech^2(xi / 2), r = u_xi.
        // Because the coupling is lower-triangular, the point spectrum on R is
        // analytically { +1.25, 0.0, -0.75 } with exact u-eigenfunctions:
        //   lambda = +1.25 : sech^3(xi / 2)
        //   lambda =  0.00 : -tanh(xi / 2) * sech^2(xi / 2)
        // and the essential spectrum has two exact branches:
        //   lambda_1(k) = -1 - k^2 +/- i * c * k   (diffusive branch)
        //   lambda_2(k) = -gamma   +/- i * c * k   (non-diffusive branch)
        // =========================================================================
        constexpr double PT_C_STAR = 0.7;
        constexpr double PT_BETA = 0.3;
        constexpr double PT_D = 1.0;

        void pt_func(const double *z, const double *p, double *out)
        {
            const double u = z[0];
            const double r = z[1];
            const double w = z[2];
            const double c = p[0];
            const double gamma = p[1];
            const double sps = p[2];

            out[0] = sps * r;
            out[1] = sps * ((c - PT_C_STAR) * r + u - 1.5 * u * u) / PT_D;
            out[2] = sps * (-gamma * w + PT_BETA * u) / c;
        }

        void pt_fjac(const double *z, const double *p, double *out)
        {
            const double u = z[0];
            const double c = p[0];
            const double gamma = p[1];
            const double sps = p[2];

            out[0] = 0.0;
            out[1] = sps;
            out[2] = 0.0;
            out[3] = sps * (1.0 - 3.0 * u) / PT_D;
            out[4] = sps * (c - PT_C_STAR) / PT_D;
            out[5] = 0.0;
            out[6] = sps * PT_BETA / c;
            out[7] = 0.0;
            out[8] = -sps * gamma / c;
        }

        void pt_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double u = z[0];
            const double r = z[1];
            const double w = z[2];
            const double c = p[0];
            const double gamma = p[1];
            const double sps = p[2];
            const double fw = -gamma * w + PT_BETA * u;

            for (int q = 0; q < nparam; q++) {
                const int pid = pmask[q];
                double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                if (pid == 0) {
                    d1 = sps * r / PT_D;
                    d2 = -sps * fw / (c * c);
                }
                else if (pid == 1) {
                    d2 = -sps * w / c;
                }
                else if (pid == 2) {
                    d0 = r;
                    d1 = ((c - PT_C_STAR) * r + u - 1.5 * u * u) / PT_D;
                    d2 = fw / c;
                }
                out[0 * nparam + q] = d0;
                out[1 * nparam + q] = d1;
                out[2 * nparam + q] = d2;
            }
        }

        void pt_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double u = z[0];
            const double c = p[0];
            const double gamma = p[1];
            const double sps = p[2];

            memset(out, 0, (size_t)nparam * 9 * sizeof(double));
            for (int q = 0; q < nparam; q++) {
                double *blk = &out[(size_t)q * 9];
                const int pid = pmask[q];
                if (pid == 0) {
                    blk[4] = sps / PT_D;
                    blk[6] = -sps * PT_BETA / (c * c);
                    blk[8] = sps * gamma / (c * c);
                }
                else if (pid == 1) {
                    blk[8] = -sps / c;
                }
                else if (pid == 2) {
                    blk[1] = 1.0;
                    blk[3] = (1.0 - 3.0 * u) / PT_D;
                    blk[4] = (c - PT_C_STAR) / PT_D;
                    blk[6] = PT_BETA / c;
                    blk[8] = -gamma / c;
                }
            }
        }

        void pt_fhess_vec(const double *, const double *p, const double *vec, double *out)
        {
            const double sps = p[2];
            memset(out, 0, 9 * sizeof(double));
            out[3] = sps * (-3.0 * vec[0]) / PT_D;
        }

        /**
         * @brief Build a converged 3D coupled Poschl-Teller pulse collocator on [-L0, L0].
         */
        TWIST::Pulse::PulseCollocator build_pt_pulse(const size_t ncol, const size_t nnodes, const double L0, const double gamma, const bool free_length, const double eps_target)
        {
            constexpr size_t node = 3;
            constexpr size_t np = 3;
            std::vector<double> t(nnodes);
            std::vector<double> y0(nnodes * node, 0.0);
            const double L = 2.0 * L0;
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
                const double xi = (t[i] - 0.5) * L;
                const double ch = std::cosh(0.5 * xi);
                const double s2 = 1.0 / (ch * ch);
                const double th = std::tanh(0.5 * xi);
                y0[i * node + 0] = s2;
                y0[i * node + 1] = -th * s2;
                y0[i * node + 2] = 0.1 * s2;
            }
            const double yhat[node] = { 0.0, 0.0, 0.0 };
            double p[np] = { PT_C_STAR - 0.03, gamma, 1.0 };
            const diffusion_t diffusion = { { 0, PT_D } };
            return TWIST::Pulse::PulseCollocator(ncol, pt_func, pt_fjac, pt_pjac, pt_fpjac, pt_fhess_vec, node, nnodes, t.data(), y0.data(), np, p, diffusion, L0, yhat, free_length, eps_target, eps_target);
        }

        /**
         * @brief Extract finite eigenvalues from generalized pencil (alphar, alphai, beta), sorted by descending real part.
         */
        std::vector<std::complex<double>> extract_finite_eigenvalues(const std::vector<double> &ar, const std::vector<double> &ai, const std::vector<double> &bt)
        {
            const size_t n = ar.size();
            const double thresh = (double)n * std::numeric_limits<double>::epsilon();
            std::vector<std::complex<double>> eigs;
            eigs.reserve(n);
            for (size_t i = 0; i < n; i++) {
                if (std::abs(bt[i]) <= thresh) {
                    continue;
                }
                const double re = ar[i] / bt[i];
                const double im = ai[i] / bt[i];
                if (std::isfinite(re) && std::isfinite(im)) {
                    eigs.emplace_back(re, im);
                }
            }
            std::sort(eigs.begin(), eigs.end(), [](const std::complex<double> &a, const std::complex<double> &b) {
                if (std::abs(a.real() - b.real()) > 1e-9) {
                    return a.real() > b.real();
                }
                return a.imag() > b.imag();
            });
            return eigs;
        }

        /**
         * @brief Return the minimum distance in the complex plane from a target eigenvalue to any computed eigenvalue.
         */
        double min_eig_distance(const std::vector<std::complex<double>> &eigs, const std::complex<double> target)
        {
            double best = std::numeric_limits<double>::infinity();
            for (const auto &ev : eigs) {
                best = std::min(best, std::abs(ev - target));
            }
            return best;
        }

        /**
         * @brief Locate the peak parameter tau in [0, 1] where u'(tau) = 0 near the pulse center.
         */
        double locate_pulse_peak_tau(const TWIST::Pulse::PulseCollocator &pulse)
        {
            double tau_lo = 0.4, tau_hi = 0.6;
            for (int it = 0; it < 60; it++) {
                const double mid = 0.5 * (tau_lo + tau_hi);
                double val[3] = { 0.0, 0.0, 0.0 };
                pulse.denseOutput(&mid, 1, val);
                if (val[1] > 0.0) {
                    tau_lo = mid;
                }
                else {
                    tau_hi = mid;
                }
            }
            return 0.5 * (tau_lo + tau_hi);
        }

        /**
         * @brief Find the raw eigenvalue index closest to a target real eigenvalue.
         */
        size_t find_closest_eig_index(const std::vector<double> &ar, const std::vector<double> &ai, const std::vector<double> &bt, const double target_re)
        {
            const size_t n = ar.size();
            const double thresh = (double)n * std::numeric_limits<double>::epsilon();
            size_t best_idx = 0;
            double best_dist = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n; i++) {
                if (std::abs(bt[i]) <= thresh) {
                    continue;
                }
                const double re = ar[i] / bt[i];
                const double im = ai[i] / bt[i];
                if (!std::isfinite(re) || !std::isfinite(im)) {
                    continue;
                }
                const double dist = std::hypot(re - target_re, im);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = i;
                }
            }
            return best_idx;
        }

        /**
         * @brief Compute 1 - |<a, b>| / (||a|| ||b||) between two vectors.
         */
        double cosine_alignment_error(const std::vector<double> &a, const std::vector<double> &b)
        {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); i++) {
                dot += a[i] * b[i];
                na += a[i] * a[i];
                nb += b[i] * b[i];
            }
            const double denom = std::sqrt(na * nb);
            if (denom <= 0.0) {
                return 1.0;
            }
            return 1.0 - std::abs(dot) / denom;
        }
    } // namespace

    void test_spectra_poschl_teller_exact(TestContext &)
    {
        constexpr double gamma = 0.5;
        constexpr double exact_lam0 = 1.25;
        constexpr double exact_lam1 = 0.0;
        constexpr double exact_lam2 = -0.75;

        // 1. Solve coupled 3D Poschl-Teller pulse on [-18, 18] and check exact point spectrum + eigenfunctions
        TWIST::Pulse::PulseCollocator pulse = build_pt_pulse(8, 35, 18.0, gamma, false, 0.0);
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-12, 20, 120, 1e-13, std::pow(0.5, 15), 50, false), "3D Poschl-Teller pulse solve failed");
        TWIST_TEST_CHECK_MSG(std::abs(pulse.waveSpeed() - PT_C_STAR) < 1e-10, fmt::format("Poschl-Teller speed error: {:.3e}", std::abs(pulse.waveSpeed() - PT_C_STAR)));
        TWIST_TEST_CHECK_MSG(pulse.stableDim() == 2 && pulse.unstableDim() == 1, fmt::format("Expected ns=2, nu=1, got ns={}, nu={}", pulse.stableDim(), pulse.unstableDim()));

        std::vector<double> ar, ai, bt;
        double *V = nullptr;
        pulse.spectrum(ar, ai, bt, TWIST::SpectrumStrategy::shiftAndInvert, true, &V);
        TWIST_TEST_CHECK_MSG(V != nullptr, "shiftAndInvert with eigenfunctions=true returned null V");

        const auto eigs = extract_finite_eigenvalues(ar, ai, bt);
        const double err0 = min_eig_distance(eigs, { exact_lam0, 0.0 });
        const double err1 = min_eig_distance(eigs, { exact_lam1, 0.0 });
        const double err2 = min_eig_distance(eigs, { exact_lam2, 0.0 });
        TWIST_TEST_CHECK_MSG(err0 < 1e-6, fmt::format("Poschl-Teller lambda=+1.25 error too large: {:.3e}", err0));
        TWIST_TEST_CHECK_MSG(err1 < 1e-6, fmt::format("Poschl-Teller lambda=0.0 error too large: {:.3e}", err1));
        TWIST_TEST_CHECK_MSG(err2 < 1e-5, fmt::format("Poschl-Teller lambda=-0.75 error too large: {:.3e}", err2));

        // Verify no spurious eigenvalues with Re(lambda) > -0.45 outside {+1.25, 0.0}
        int n_right_of_ess = 0;
        for (const auto &ev : eigs) {
            if (ev.real() > -0.45) {
                n_right_of_ess++;
            }
        }
        TWIST_TEST_CHECK_MSG(n_right_of_ess == 2, fmt::format("Expected exactly 2 eigenvalues with Re > -0.45 (+1.25 and 0), found {}", n_right_of_ess));

        // Check normalized right eigenfunctions for lambda = +1.25 and lambda = 0.0
        const size_t N = pulse.NUnknowns();
        const size_t node = pulse.getNode();
        const size_t npts = N / node;
        const std::vector<double> tc = pulse.plottablePoints();
        const double L = pulse.spatialPeriod();
        const double tau_peak = locate_pulse_peak_tau(pulse);

        const size_t idx0 = find_closest_eig_index(ar, ai, bt, exact_lam0);
        const size_t idx1 = find_closest_eig_index(ar, ai, bt, exact_lam1);
        std::vector<double> v0_num(npts), v0_ex(npts), v1_num(npts), v1_ex(npts);
        for (size_t p = 0; p < npts; p++) {
            const double xi = (tc[p] - tau_peak) * L;
            const double ch = std::cosh(0.5 * xi);
            const double se = 1.0 / ch;
            const double th = std::tanh(0.5 * xi);
            v0_num[p] = V[idx0 * N + p * node + 0];
            v0_ex[p] = se * se * se;
            v1_num[p] = V[idx1 * N + p * node + 0];
            v1_ex[p] = -th * se * se;
        }
        free(V);

        const double ef0_err = cosine_alignment_error(v0_num, v0_ex);
        const double ef1_err = cosine_alignment_error(v1_num, v1_ex);
        TWIST_TEST_CHECK_MSG(ef0_err < 1e-5, fmt::format("Unstable eigenfunction sech^3 alignment error: {:.3e}", ef0_err));
        TWIST_TEST_CHECK_MSG(ef1_err < 1e-5, fmt::format("Translation eigenfunction u' alignment error: {:.3e}", ef1_err));

        // 2. Verify two-branch exact essential spectrum: {-1 - k^2 +/- i c k} U {-gamma +/- i c k}
        std::vector<double> ess_r, ess_i;
        pulse.essentialSpectrumCurve(ess_r, ess_i, 200, 10.0);
        TWIST_TEST_CHECK_MSG(!ess_r.empty() && ess_r.size() == ess_i.size(), "Poschl-Teller essential spectrum empty");
        double max_ess_re = -std::numeric_limits<double>::infinity();
        double max_branch_err = 0.0;
        const double c_val = pulse.waveSpeed();
        for (size_t i = 0; i < ess_r.size(); i++) {
            max_ess_re = std::max(max_ess_re, ess_r[i]);
            const double k_from_im = std::abs(ess_i[i]) / c_val;
            const double err_non_diff = std::abs(ess_r[i] - (-gamma));
            const double err_diff = std::abs(ess_r[i] - (-1.0 - PT_D * k_from_im * k_from_im));
            max_branch_err = std::max(max_branch_err, std::min(err_non_diff, err_diff));
        }
        TWIST_TEST_CHECK_MSG(std::abs(max_ess_re - (-gamma)) < 1e-12, fmt::format("Essential spectrum max Re mismatch: got {:.6e}, expected {:.6e}", max_ess_re, -gamma));
        TWIST_TEST_CHECK_MSG(max_branch_err < 1e-11, fmt::format("Essential spectrum analytic curve mismatch: {:.3e}", max_branch_err));

        // 3. Domain-size convergence: errors in {+1.25, 0.0, -0.75} decrease strictly as L0 increases
        const double L0_seq[3] = { 8.0, 12.0, 18.0 };
        double max_pt_err[3] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < 3; k++) {
            TWIST::Pulse::PulseCollocator pk = build_pt_pulse(6, 25, L0_seq[k], gamma, false, 0.0);
            TWIST_TEST_CHECK_MSG(!pk.solveWithAdaptation(1, 1e-12, 20, 100, 1e-13, std::pow(0.5, 15), 50, false), fmt::format("Poschl-Teller solve failed at L0={}", L0_seq[k]));
            std::vector<double> kar, kai, kbt;
            pk.spectrum(kar, kai, kbt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            const auto keigs = extract_finite_eigenvalues(kar, kai, kbt);
            max_pt_err[k] = std::max({ min_eig_distance(keigs, { exact_lam0, 0.0 }), min_eig_distance(keigs, { exact_lam1, 0.0 }), min_eig_distance(keigs, { exact_lam2, 0.0 }) });
        }
        TWIST_TEST_CHECK_MSG((max_pt_err[1] < max_pt_err[0]) && (max_pt_err[2] < max_pt_err[1]), fmt::format("Expected monotonic domain-size convergence: L0=8 ({:.3e}) > L0=12 ({:.3e}) > L0=18 ({:.3e})", max_pt_err[0], max_pt_err[1], max_pt_err[2]));

        // 4. Fixed-L vs Free-L invariance at matching endpoint distances
        double d0 = 0.0, d1 = 0.0;
        pulse.endpointDistances(d0, d1);
        TWIST::Pulse::PulseCollocator pulse_fl(pulse);
        pulse_fl.setFreeLength(true);
        pulse_fl.setEndpointDistances(d0, d1);
        TWIST_TEST_CHECK_MSG(!pulse_fl.solveWithAdaptation(1, 1e-12, 20, 120, 1e-13, std::pow(0.5, 15), 50, false), "Free-L Poschl-Teller solve failed");
        std::vector<double> fl_ar, fl_ai, fl_bt;
        pulse_fl.spectrum(fl_ar, fl_ai, fl_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
        const auto fl_eigs = extract_finite_eigenvalues(fl_ar, fl_ai, fl_bt);
        TWIST_TEST_CHECK_MSG(min_eig_distance(fl_eigs, { exact_lam0, 0.0 }) < 1e-6, "Free-L lambda=+1.25 mismatch");
        TWIST_TEST_CHECK_MSG(min_eig_distance(fl_eigs, { exact_lam1, 0.0 }) < 1e-6, "Free-L lambda=0.0 mismatch");
        TWIST_TEST_CHECK_MSG(min_eig_distance(fl_eigs, { exact_lam2, 0.0 }) < 1e-5, "Free-L lambda=-0.75 mismatch");
    }

    void test_spectra_solver_strategies(TestContext &)
    {
        constexpr double gamma = 0.5;
        TWIST::Pulse::PulseCollocator pulse = build_pt_pulse(6, 21, 16.0, gamma, false, 0.0);
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(1, 1e-11, 15, 40, 1e-12, std::pow(0.5, 15), 50, false), "Poschl-Teller strategy test solve failed");

        const TWIST::SpectrumStrategy strategies[4] = {
            TWIST::SpectrumStrategy::shiftAndInvert,
            TWIST::SpectrumStrategy::ggev3,
            TWIST::SpectrumStrategy::ggev4,
            TWIST::SpectrumStrategy::ggev5,
        };
        const char *strategy_names[4] = { "shiftAndInvert", "ggev3", "ggev4", "ggev5" };

        double ref_re[3] = { 0.0, 0.0, 0.0 };
        const double targets[3] = { 1.25, 0.0, -0.75 };

        for (int s = 0; s < 4; s++) {
            std::vector<double> ar, ai, bt;
            pulse.spectrum(ar, ai, bt, strategies[s], false, nullptr);
            const auto eigs = extract_finite_eigenvalues(ar, ai, bt);
            TWIST_TEST_CHECK_MSG(!eigs.empty(), fmt::format("Strategy {} returned no finite eigenvalues", strategy_names[s]));

            for (int k = 0; k < 3; k++) {
                const size_t idx = find_closest_eig_index(ar, ai, bt, targets[k]);
                const double re = ar[idx] / bt[idx];
                const double im = ai[idx] / bt[idx];
                const double err = std::hypot(re - targets[k], im);
                TWIST_TEST_CHECK_MSG(err < 1e-4, fmt::format("Strategy {} target {} error too large: {:.3e}", strategy_names[s], targets[k], err));
                if (s == 0) {
                    ref_re[k] = re;
                }
                else {
                    TWIST_TEST_CHECK_MSG(std::abs(re - ref_re[k]) < 1e-6, fmt::format("Strategy {} disagrees with shiftAndInvert at target {}: {:.3e}", strategy_names[s], targets[k], std::abs(re - ref_re[k])));
                }
            }
        }
    }

    void test_spectra_fhn_fast_vs_slow_fold(TestContext &)
    {
        // Self-contained FHN fast pulse -> continue around saddle-node fold -> slow pulse
        constexpr size_t node_ode = 2;
        constexpr size_t node_twave = 3;
        constexpr double L_init = 200.0;
        const double rest_ode[node_ode] = { 0.0, 0.0 };
        const double yhat[node_twave] = { 0.0, 0.0, 0.0 };
        double p[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
        const diffusion_t diffusion = { { 0, Models::FHN_D } };

        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3;
        rcfg.ncol = 8;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 150;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        const double target_eps = 1e-5;
        TWIST::Pulse::PulseCollocator fast_pulse = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(8, Models::fhn_func_ode, Models::fhn_fjac_ode, Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, Models::fhn_fpjac, Models::fhn_fhess_vec, node_ode, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, L_init, 5, p, rcfg, yhat, true, target_eps, target_eps, true, false);
        TWIST_TEST_CHECK_MSG(fast_pulse.prepareFreeLengthTarget(target_eps, target_eps, 1e-12, std::pow(0.5, 15), 80, false), "FHN fast pulse prepareFreeLengthTarget failed");
        TWIST_TEST_CHECK_MSG(!fast_pulse.solveWithAdaptation(2, 1e-11, 20, 120, 1e-12, std::pow(0.5, 15), 80, false), "FHN fast pulse solve failed");

        // Fast pulse spectrum: spectrally stable (n_unstable == 0, translation mode ~ 0)
        {
            std::vector<double> ar, ai, bt, lr, li;
            fast_pulse.spectrum(ar, ai, bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            int n_unst = -1;
            double min_abs = 0.0;
            TWIST::compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), lr, li, n_unst, min_abs);
            TWIST_TEST_CHECK_MSG(min_abs < 1e-4, fmt::format("FHN fast pulse translation mode too large: {:.3e}", min_abs));
            TWIST_TEST_CHECK_MSG(n_unst == 0, fmt::format("FHN fast pulse should be spectrally stable (n_unstable=0), got {}", n_unst));

            std::vector<double> ess_r, ess_i;
            fast_pulse.essentialSpectrumCurve(ess_r, ess_i, 300, 20.0);
            double max_ess = -std::numeric_limits<double>::infinity();
            for (double v : ess_r) {
                max_ess = std::max(max_ess, v);
            }
            TWIST_TEST_CHECK_MSG(std::abs(max_ess - (-0.015)) < 1e-5, fmt::format("FHN fast pulse essential spectrum max Re mismatch: {:.6e}", max_ess));
        }

        // Continue in alpha around the saddle-node fold onto the slow pulse branch
        TWIST::Pulse::PulseCollocator cont(fast_pulse);
        cont.setContinuationParameter(1);
        cont.generateNullspace();
        TWIST::ContinuationBounds cb{ 0.02, 1e-6, 0.1, 0.05, 0.4, 1e-11, 20, 120, 1, true };
        double alpha_max = cont.p()[1];
        bool reached_slow = false;
        for (int step = 0; step < 80; step++) {
            const bool fail = cont.solveTWave(3, cb, 1e-12, std::pow(0.5, 15), 80, false);
            TWIST_TEST_CHECK_MSG(!fail, fmt::format("FHN alpha continuation failed at step {}", step + 1));
            const double alpha_now = cont.p()[1];
            alpha_max = std::max(alpha_max, alpha_now);
            if ((alpha_max > 0.27) && (alpha_now < alpha_max - 0.01)) {
                reached_slow = true;
                break;
            }
        }
        TWIST_TEST_CHECK_MSG(reached_slow, fmt::format("FHN continuation did not reach slow branch past fold (alpha_max={:.4f}, alpha_now={:.4f})", alpha_max, cont.p()[1]));
        TWIST_TEST_CHECK_MSG(cont.waveSpeed() < fast_pulse.waveSpeed(), "Slow pulse branch should have lower wave speed than fast pulse");

        // Slow pulse spectrum: spectrally unstable with exactly 1 real positive eigenvalue
        {
            std::vector<double> ar, ai, bt, lr, li;
            cont.spectrum(ar, ai, bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            int n_unst = -1;
            double min_abs = 0.0;
            TWIST::compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), lr, li, n_unst, min_abs);
            TWIST_TEST_CHECK_MSG(min_abs < 1e-4, fmt::format("FHN slow pulse translation mode too large: {:.3e}", min_abs));
            TWIST_TEST_CHECK_MSG(n_unst == 1, fmt::format("FHN slow pulse should have n_unstable=1, got {}", n_unst));

            const auto eigs = extract_finite_eigenvalues(ar, ai, bt);
            TWIST_TEST_CHECK_MSG(!eigs.empty() && eigs[0].real() > 1e-3 && std::abs(eigs[0].imag()) < 1e-6, fmt::format("FHN slow pulse leading eigenvalue expected real positive, got ({:.4e}, {:.4e})", eigs.empty() ? 0.0 : eigs[0].real(), eigs.empty() ? 0.0 : eigs[0].imag()));

            std::vector<double> ess_r, ess_i;
            cont.essentialSpectrumCurve(ess_r, ess_i, 300, 20.0);
            double max_ess = -std::numeric_limits<double>::infinity();
            for (double v : ess_r) {
                max_ess = std::max(max_ess, v);
            }
            TWIST_TEST_CHECK_MSG(std::abs(max_ess - (-0.015)) < 1e-5, fmt::format("FHN slow pulse essential spectrum max Re mismatch: {:.6e}", max_ess));
        }
    }

    void test_spectra_postprocess_hdf5(TestContext &ctx)
    {
        const std::string fhn_lib = fmt::format(".cache/models/lib/fhn{}", TWIST_LIB_EXT);
        if (!std::filesystem::exists(fhn_lib)) {
            TWIST_TEST_SKIP("requires compiled fhn library (.cache/models/lib/fhn) for HDF5 postprocess reload");
        }

        // Create a compact 4-solution FHN pulse continuation archive in a temp directory
        constexpr size_t node_ode = 2;
        constexpr size_t node_twave = 3;
        const double rest_ode[node_ode] = { 0.0, 0.0 };
        const double yhat[node_twave] = { 0.0, 0.0, 0.0 };
        double p[5] = { 0.0, 0.25, 5.0, 0.003, 1.0 };
        const diffusion_t diffusion = { { 0, Models::FHN_D } };

        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3;
        rcfg.ncol = 8;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 120;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        const double target_eps = 1e-5;
        TWIST::Pulse::PulseCollocator pulse = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(6, Models::fhn_func_ode, Models::fhn_fjac_ode, Models::fhn_func, Models::fhn_fjac, Models::fhn_pjac, Models::fhn_fpjac, Models::fhn_fhess_vec, node_ode, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, 200.0, 5, p, rcfg, yhat, true, target_eps, target_eps, true, false);
        TWIST_TEST_CHECK_MSG(pulse.prepareFreeLengthTarget(target_eps, target_eps, 1e-12, std::pow(0.5, 15), 80, false), "FHN postprocess prep failed");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-11, 20, 100, 1e-12, std::pow(0.5, 15), 80, false), "FHN postprocess solve failed");

        const std::string out_dir = ctx.makeTempSubdir("pulse_spectra_pp").string();
        TWIST::ContinuationBounds cb{ 0.015, 1e-6, 0.05, 0.05, 0.4, 1e-11, 20, 100, 1, true };
        TWIST::Pulse::pulse_continuation_work_loop(pulse, 1, cb, 4, "fhn", "default", "alpha", "pp", out_dir, true, false);
        const std::string h5_path = out_dir + "/fhn-default-alpha-pp.h5";
        TWIST_TEST_CHECK_MSG(std::filesystem::exists(h5_path), "Pulse continuation archive not written");

        auto verify_archive_spectra = [&](const char *mode_label, std::vector<int> &unst_out) {
            H5::H5File f(h5_path, H5F_ACC_RDONLY);
            const TWIST::BranchInfo br = TWIST::resolve_branch(f, std::nullopt);
            TWIST_TEST_CHECK_MSG(br.type == TWIST::BranchType::pulse && br.nsolutions >= 3, fmt::format("{}: unexpected pulse branch layout", mode_label));

            H5::Group sols = TWIST::open_solutions_group(f, br);
            unst_out.clear();
            for (size_t i = 0; i < br.nsolutions; i++) {
                H5::Group sg = sols.openGroup(fmt::format("{}", i));
                TWIST_TEST_CHECK_MSG(sg.nameExists("spectrum"), fmt::format("{}: missing spectrum group at solution {}", mode_label, i));
                H5::Group spg = sg.openGroup("spectrum");
                TWIST_TEST_CHECK_MSG(spg.nameExists("alphar") && spg.nameExists("alphai") && spg.nameExists("beta") && spg.nameExists("lambda_real") && spg.nameExists("lambda_imag"), fmt::format("{}: missing spectrum datasets at solution {}", mode_label, i));
                int n_unst = -1;
                double min_abs = 1e9;
                read_attr<int>(spg, "n_unstable", n_unst);
                read_attr<double>(spg, "min_abs_lambda", min_abs);
                TWIST_TEST_CHECK_MSG(n_unst == 0, fmt::format("{}: expected fast FHN pulse n_unstable=0 at sol {}, got {}", mode_label, i, n_unst));
                TWIST_TEST_CHECK_MSG(min_abs < 1e-4, fmt::format("{}: translation mode too large at sol {}: {:.3e}", mode_label, i, min_abs));
                unst_out.push_back(n_unst);
            }

            // Verify v2 branch summary n_unstable was synced
            H5::Group bg = TWIST::open_branch_group(f, br);
            H5::Group sumg = bg.openGroup("summary");
            int *sum_unst = nullptr;
            size_t sum_len = 0;
            deserialize(sumg, "n_unstable", sum_unst, sum_len);
            TWIST_TEST_CHECK_MSG(sum_len == br.nsolutions, fmt::format("{}: summary n_unstable length mismatch", mode_label));
            for (size_t i = 0; i < sum_len; i++) {
                TWIST_TEST_CHECK_MSG(sum_unst[i] == unst_out[i], fmt::format("{}: summary n_unstable mismatch at sol {}", mode_label, i));
            }
            free(sum_unst);
        };

        // 1. Serial postprocess
        evaluate_spectrum_for_each_solution_inplace(std::vector<std::string>{ h5_path }, TWIST::SpectrumStrategy::shiftAndInvert, TWIST::ExistingDataPolicy::force);
        std::vector<int> serial_unst;
        verify_archive_spectra("serial", serial_unst);

        // 2. OpenMP-distributed postprocess
        evaluate_spectrum_for_each_solution_inplace_distributed(std::vector<std::string>{ h5_path }, TWIST::SpectrumStrategy::shiftAndInvert, TWIST::ExistingDataPolicy::force);
        std::vector<int> dist_unst;
        verify_archive_spectra("distributed", dist_unst);
        TWIST_TEST_CHECK_MSG(serial_unst == dist_unst, "Serial vs distributed pulse postprocess n_unstable mismatch");

        // 3. skip_existing policy preserves existing spectra cleanly
        evaluate_spectrum_for_each_solution_inplace(std::vector<std::string>{ h5_path }, TWIST::SpectrumStrategy::shiftAndInvert, TWIST::ExistingDataPolicy::skip_existing);
        std::vector<int> skip_unst;
        verify_archive_spectra("skip_existing", skip_unst);
        TWIST_TEST_CHECK_MSG(skip_unst == serial_unst, "skip_existing altered pulse spectra");
    }
} // namespace TWIST::Tests::PulseTests

#endif // TWIST_INCLUDE_TRAVELING_PULSE
