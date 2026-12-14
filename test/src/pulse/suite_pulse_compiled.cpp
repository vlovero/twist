#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "H5Cpp.h"
#include "cli/load.h"
#include "collocator.h"
#include "h5_archive.h"
#include "libloader.h"
#include "numpy_like.h"
#include "preprocess/radau_ivp_init.h"
#include "pulse/projection_bc.h"
#include "pulse/pulse_cli_helpers.h"
#include "pulse_test_helpers.h"
#include "serialize.h"
#include "simdjson.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace TWIST::Tests::PulseTests
{
    namespace
    {
        /**
         * @brief RAII guard that caps OpenMP threads during large-model continuation tests and restores on exit.
         */
        struct OmpThreadGuard
        {
            int prev_threads = 1;

            explicit OmpThreadGuard(const int num_threads) : prev_threads(omp_get_max_threads())
            {
                omp_set_num_threads(num_threads);
            }

            ~OmpThreadGuard()
            {
                omp_set_num_threads(prev_threads);
            }
        };

        /**
         * @brief Load a cached periodic initialization profile (t, y, nnodes, wave_speed) from .cache/models/init_data.
         */
        void load_cached_init_h5(const std::string &h5_path, size_t &nnodes_out, double &wave_speed_out, std::vector<double> &t_out, std::vector<double> &y_out, const size_t node)
        {
            double *t_raw = nullptr;
            double *y_raw = nullptr;
            H5::H5File h5_file(h5_path, H5F_ACC_RDONLY);
            H5::Group group = h5_file.openGroup("data");
            deserialize(group, "nnodes", nnodes_out);
            deserialize(group, "wave_speed", wave_speed_out);
            deserialize(group, "t", t_raw);
            deserialize(group, "y", y_raw);
            t_out.assign(t_raw, t_raw + nnodes_out);
            y_out.assign(y_raw, y_raw + nnodes_out * node);
            free(t_raw);
            free(y_raw);
        }

        /**
         * @brief Resolve a model parameter index (1-based, accounting for wave speed p[0]) and expanded rest state from JSON.
         */
        void load_spec_param_and_yhat(const std::string &spec_path, const std::string &param_name, const diffusion_t &diffusion, const size_t node_twave, int &parnum_out, std::vector<double> &yhat_out)
        {
            simdjson::dom::parser parser;
            simdjson::dom::element doc;
            verified_json_load(spec_path, doc, parser);
            const auto params = entry_to_list<std::string>("params", doc, false);
            auto it = std::find(params.begin(), params.end(), param_name);
            TWIST_TEST_CHECK_MSG(it != params.end(), fmt::format("Parameter '{}' not found in {}", param_name, spec_path));
            parnum_out = (int)(it - params.begin()) + 1;

            const std::vector<double> rest_ode = TWIST::Pulse::load_transformed_ode_rest_state(doc);
            yhat_out = TWIST::Pulse::expand_ode_state_to_twave(rest_ode, diffusion, node_twave);
        }

        /**
         * @brief Verify compiled model's fpjac/fhess_vec via ProjectionBCWorkspace::computeLinearizationBCp against central FD.
         */
        void verify_compiled_projection_bcp_fd(const char *label, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const size_t node, const std::vector<double> &p_base, const std::vector<double> &yhat_init, const int parnum, const double fd_tol = 1e-6)
        {
            const int sps_idx = (int)p_base.size() - 1;
            const int pmask[3] = { 0, parnum, sps_idx };

            TWIST::Pulse::ProjectionBCWorkspace ws;
            ws.reserve(node, 3);
            std::vector<double> yhat = yhat_init;
            TWIST_TEST_CHECK_MSG(ws.refineEquilibrium(func, fjac, p_base.data(), yhat.data()), fmt::format("{}: refineEquilibrium failed", label));
            ws.evaluateSubspaces(fjac, yhat.data(), p_base.data(), p_base[sps_idx]);
            ws.commitReferenceBases();

            std::vector<double> y0(node), yn(node);
            for (size_t i = 0; i < node; i++) {
                const double s = 1e-3 * (1.0 + 0.1 * (double)i);
                y0[i] = yhat[i] + ((i % 2 == 0) ? s : -0.7 * s);
                yn[i] = yhat[i] + ((i % 2 == 0) ? -0.6 * s : 0.9 * s);
            }

            std::vector<double> BCp(3 * node, 0.0);
            std::vector<double> dyhat(3 * node, 0.0);
            ws.computeLinearizationBCp(fjac, pjac, fpjac, fhess_vec, y0.data(), yn.data(), yhat.data(), p_base.data(), pmask, 3, sps_idx, BCp.data(), dyhat.data());

            double max_rel_err = 0.0;
            for (int q = 0; q < 3; q++) {
                const double pval = p_base[pmask[q]];
                const double h = 1e-6 * std::max(1.0, std::abs(pval));
                std::vector<double> pp = p_base;
                std::vector<double> pm = p_base;
                pp[pmask[q]] += h;
                pm[pmask[q]] -= h;

                TWIST::Pulse::ProjectionBCWorkspace wsp = ws;
                std::vector<double> yp = yhat;
                TWIST_TEST_CHECK_MSG(wsp.refineEquilibrium(func, fjac, pp.data(), yp.data()), fmt::format("{}: wsp refineEquilibrium failed", label));
                wsp.evaluateSubspaces(fjac, yp.data(), pp.data(), pp[sps_idx]);
                std::vector<double> rp(node, 0.0);
                wsp.computeResidualBC(y0.data(), yn.data(), yp.data(), rp.data());

                TWIST::Pulse::ProjectionBCWorkspace wsm = ws;
                std::vector<double> ym = yhat;
                TWIST_TEST_CHECK_MSG(wsm.refineEquilibrium(func, fjac, pm.data(), ym.data()), fmt::format("{}: wsm refineEquilibrium failed", label));
                wsm.evaluateSubspaces(fjac, ym.data(), pm.data(), pm[sps_idx]);
                std::vector<double> rm(node, 0.0);
                wsm.computeResidualBC(y0.data(), yn.data(), ym.data(), rm.data());

                for (size_t i = 0; i < node; i++) {
                    const double fd = (rp[i] - rm[i]) / (2.0 * h);
                    const double an = BCp[(size_t)q * node + i];
                    const double scale = std::max(1.0, std::max(std::abs(fd), std::abs(an)));
                    max_rel_err = std::max(max_rel_err, std::abs(an - fd) / scale);
                }
            }
            TWIST_TEST_CHECK_MSG(max_rel_err < fd_tol, fmt::format("{}: ProjectionBC analytical vs FD relative error too large: {:.3e}", label, max_rel_err));
        }

        /**
         * @brief Compute max Re(lambda_ess) from essentialSpectrumCurve and assert all entries are finite.
         */
        double check_stable_essential_spectrum(const char *label, const TWIST::Pulse::PulseCollocator &pulse, const size_t nk = 300, const double k_max = 20.0)
        {
            std::vector<double> ess_r, ess_i;
            pulse.essentialSpectrumCurve(ess_r, ess_i, nk, k_max);
            TWIST_TEST_CHECK_MSG(!ess_r.empty() && ess_r.size() == ess_i.size(), fmt::format("{}: essentialSpectrumCurve returned empty output", label));
            double max_re = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < ess_r.size(); i++) {
                TWIST_TEST_CHECK_MSG(std::isfinite(ess_r[i]) && std::isfinite(ess_i[i]), fmt::format("{}: non-finite essential spectrum entry", label));
                max_re = std::max(max_re, ess_r[i]);
            }
            TWIST_TEST_CHECK_MSG(max_re < 0.0, fmt::format("{}: expected excitable rest state essential spectrum in LHP, got max Re = {:.3e}", label, max_re));
            return max_re;
        }
    } // namespace
    void test_compiled_fhn_and_perf(TestContext &ctx)
    {
        const std::string fhn_spec = "example_models/fhn.json";
        const std::string fhn_h5 = ".cache/continuation_data/fhn-default-sps-latest.h5";
        if (!std::filesystem::exists(fhn_spec) || !std::filesystem::exists(fhn_h5)) {
            TWIST_TEST_SKIP("requires prebuilt fhn continuation data (.cache/continuation_data/fhn-default-sps-latest.h5)");
        }

        H5::H5File h5_in(fhn_h5, H5F_ACC_RDONLY);
        const TWIST::ArchiveInfo ainfo_in = TWIST::read_archive_info(h5_in);
        const size_t np_fhn = ainfo_in.np;
        const auto all_branches = TWIST::list_branches(h5_in);
        const TWIST::BranchInfo *periodic_br = nullptr;
        for (const auto &br : all_branches) {
            if (br.type == TWIST::BranchType::periodic && br.nsolutions > 0) {
                periodic_br = &br;
                break;
            }
        }
        TWIST_TEST_CHECK_MSG(periodic_br != nullptr, "No periodic branch found in fhn-default-sps-latest.h5");
        const int n_in = (int)periodic_br->nsolutions;
        const size_t ncol_in = periodic_br->nstages;
        TWIST::LibHandle lib;
        TWIST::Collocator periodic = load_collocator_from_h5data_and_index(h5_in, periodic_br->group_path, n_in - 1, ncol_in, &lib);
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        TWIST_TEST_CHECK_MSG(fpjac != nullptr && fhess_vec != nullptr, "fhn library missing fpjac/fhess_vec symbols");

        const size_t node = periodic.getNode();
        std::vector<double> yhat(node, 0.0);

        TWIST_TEST_CHECK_MSG(!periodic.solveWithAdaptation(1, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "Periodic FHN solve failed");
        const double c_periodic = periodic.waveSpeed();

        const double eps = 1e-5;
        TWIST::Pulse::PulseCollocator pulse(periodic, fpjac, fhess_vec, yhat.data(), true, eps, eps, true);

        TWIST_TEST_CHECK_MSG(pulse.prepareFreeLengthTarget(eps, eps, 1e-13, std::pow(0.5, 15), 50, false), "FHN prepareFreeLengthTarget failed");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "FHN pulse solve failed");
        std::vector<double> res(pulse.NUnknowns() + 2, 0.0), ypt(pulse.NUnknowns() + 2, 0.0);
        pulse.evaluatePulseResidual(res.data(), ypt.data());
        const double rnorm = norm2(res.data(), pulse.NUnknowns() + 2);
        double d0 = 0.0, d1 = 0.0;
        pulse.endpointDistances(d0, d1);
        const double c_diff = std::abs(pulse.waveSpeed() - c_periodic);
        TWIST_TEST_CHECK_MSG(rnorm < 1e-12, fmt::format("FHN pulse residual too large: {:.3e}", rnorm));
        TWIST_TEST_CHECK_MSG(std::abs(d0 - eps) < 1e-12 && std::abs(d1 - eps) < 1e-12, "FHN endpoint distance mismatch");
        TWIST_TEST_CHECK_MSG(c_diff < 1e-9, fmt::format("FHN pulse vs periodic speed mismatch: {:.3e}", c_diff));

        // Spectrum comparison
        {
            const size_t N_pulse = pulse.NUnknowns();
            double *A_fhn = nullptr, *B_fhn = nullptr;
            const int N_pencil = pulse.setupABPencilForSpectrum(&A_fhn, &B_fhn, false);
            TWIST_TEST_CHECK_MSG((size_t)N_pencil == N_pulse, "FHN pulse spectrum pencil size mismatch");

            std::mt19937_64 rng_spec(123);
            std::uniform_real_distribution<double> dist_spec(-1.0, 1.0);
            std::vector<double> xv(N_pulse), Ax(N_pulse, 0.0);
            for (size_t i = 0; i < N_pulse; i++) {
                xv[i] = dist_spec(rng_spec);
            }
            for (size_t r = 0; r < N_pulse; r++) {
                double acc = 0.0;
                for (size_t c = 0; c < N_pulse; c++) {
                    acc += A_fhn[r * N_pulse + c] * xv[c];
                }
                Ax[r] = acc;
            }
            {
                const double fd_h = 1e-6;
                TWIST::Pulse::PulseCollocator pp(pulse), pm(pulse);
                for (size_t i = 0; i < N_pulse; i++) {
                    pp.y()[i] += fd_h * xv[i];
                    pm.y()[i] -= fd_h * xv[i];
                }
                std::vector<double> rp(N_pulse + 2, 0.0), rm(N_pulse + 2, 0.0), ypt_fd(N_pulse + 2, 0.0);
                pp.evaluatePulseResidual(rp.data(), ypt_fd.data());
                pm.evaluatePulseResidual(rm.data(), ypt_fd.data());
                double max_fd_err = 0.0;
                for (size_t r = 0; r < N_pulse; r++) {
                    const double fd = (rp[r] - rm[r]) / (2.0 * fd_h);
                    max_fd_err = std::max(max_fd_err, std::abs(Ax[r] - fd));
                }
                TWIST_TEST_CHECK_MSG(max_fd_err < 1e-9, fmt::format("FHN spectrum pencil A vs FD mismatch: {:.3e}", max_fd_err));
            }

            double max_B_bc = 0.0;
            for (size_t r = N_pulse - node; r < N_pulse; r++) {
                for (size_t c = 0; c < N_pulse; c++) {
                    max_B_bc = std::max(max_B_bc, std::abs(B_fhn[r * N_pulse + c]));
                }
            }
            free(A_fhn);
            free(B_fhn);
            TWIST_TEST_CHECK_MSG(max_B_bc == 0.0, "FHN spectrum pencil B boundary rows non-zero");

            auto extract_sorted_eigs = [](const std::vector<double> &ar, const std::vector<double> &ai, const std::vector<double> &bt) {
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
            };

            std::vector<double> p_ar, p_ai, p_bt, per_ar, per_ai, per_bt;
            pulse.spectrum(p_ar, p_ai, p_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            periodic.spectrum(per_ar, per_ai, per_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            TWIST_TEST_CHECK_MSG(p_ar.size() == N_pulse, "FHN pulse spectrum count mismatch");

            const auto p_eigs = extract_sorted_eigs(p_ar, p_ai, p_bt);
            const auto per_eigs = extract_sorted_eigs(per_ar, per_ai, per_bt);
            double min_abs_p = std::numeric_limits<double>::infinity();
            for (const auto &ev : p_eigs) {
                min_abs_p = std::min(min_abs_p, std::abs(ev));
            }
            TWIST_TEST_CHECK_MSG(min_abs_p < 1e-4, fmt::format("FHN pulse translation eigenvalue too large: {:.3e}", min_abs_p));
            TWIST_TEST_CHECK_MSG(!p_eigs.empty() && !per_eigs.empty(), "FHN spectrum returned no finite eigenvalues");
            TWIST_TEST_CHECK_MSG(std::abs(p_eigs[0].real() - per_eigs[0].real()) < 1e-3, "FHN leading eigenvalue mismatch");

            std::vector<double> ess_r, ess_i;
            pulse.essentialSpectrumCurve(ess_r, ess_i, 400, 20.0);
            TWIST_TEST_CHECK_MSG(!ess_r.empty() && ess_r.size() == ess_i.size(), "FHN slow pulse essential spectrum empty");
            double max_ess_re = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < ess_r.size(); i++) {
                max_ess_re = std::max(max_ess_re, ess_r[i]);
            }
            TWIST_TEST_CHECK_MSG(std::abs(max_ess_re - (-0.015)) < 1e-5, "FHN slow pulse essential spectrum max Re mismatch");
        }

        // HDF5 serialize + reload round-trip + alpha continuation across fold
        const std::string rt_dir = ctx.makeTempSubdir("fhn_pulse_rt").string();
        pulse.serializePulse("fhn", "default", "alpha", "rt", rt_dir);
        const std::string rt_h5 = rt_dir + "/fhn-default-alpha-rt.h5";
        {
            TWIST::Pulse::PulseCollocator reloaded(rt_h5, 0);
            std::vector<double> r2(reloaded.NUnknowns() + 2, 0.0), yp2(reloaded.NUnknowns() + 2, 0.0);
            reloaded.evaluatePulseResidual(r2.data(), yp2.data());
            const double r2n = norm2(r2.data(), reloaded.NUnknowns() + 2);
            TWIST_TEST_CHECK_MSG(r2n < 1e-12, "FHN reloaded pulse residual mismatch");
            TWIST_TEST_CHECK_MSG(std::abs(reloaded.waveSpeed() - pulse.waveSpeed()) < 1e-14, "HDF5 speed round-trip mismatch");
            TWIST_TEST_CHECK_MSG(reloaded.stableDim() == pulse.stableDim() && reloaded.unstableDim() == pulse.unstableDim(), "HDF5 stable/unstable dim round-trip mismatch");
        }

        TWIST::Pulse::PulseCollocator cont_pulse(pulse);
        TWIST::ContinuationBounds cb{ 0.02, 1e-6, 0.1, 0.01, 0.4, 1e-11, 20, 200, 1, true };
        TWIST::Pulse::pulse_continuation_work_loop(cont_pulse, 1, cb, 50, "fhn", "default", "alpha", "cont", rt_dir, true, false);
        const std::string cont_h5 = rt_dir + "/fhn-default-alpha-cont.h5";
        H5::H5File cf(cont_h5, H5F_ACC_RDONLY);
        const int c_nsol = get_number_of_solutions(cf);
        double alpha_max = -1e9;
        double alpha_last = 0.0;
        H5::Group cf_sols = TWIST::open_solutions_group(cf, TWIST::resolve_branch(cf, std::nullopt));
        for (int i = 0; i < c_nsol; i++) {
            H5::Group g = cf_sols.openGroup(fmt::format("{}", i));
            size_t pdim = 0;
            double *pv = nullptr;
            deserialize(g, "p", pv, pdim);
            alpha_max = std::max(alpha_max, pv[1]);
            alpha_last = pv[1];
            free(pv);
        }
        TWIST_TEST_CHECK_MSG(c_nsol >= 10 && alpha_max > 0.27 && alpha_last < alpha_max - 1e-3, "FHN continuation did not traverse saddle-node fold");
        (void)np_fhn;
    }

    void test_radau_ivp_initialization(TestContext &ctx)
    {
        const std::string fhn_spec = "example_models/fhn.json";
        const std::string fhn_lib = fmt::format(".cache/models/lib/fhn{}", TWIST_LIB_EXT);
        if (!std::filesystem::exists(fhn_spec) || !std::filesystem::exists(fhn_lib)) {
            TWIST_TEST_SKIP("requires compiled fhn model (.cache/models/lib/fhn)");
        }

        auto [name, func, fjac, pjac, node, p, diffusion, L, lib] = load_base_twave_data_from_spec(fhn_spec, "default");
        func_t func_ode = TWIST::load_symbol<func_t>(lib, "func_ode", false);
        func_t fjac_ode = TWIST::load_symbol<func_t>(lib, "fjac_ode", false);
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        TWIST_TEST_CHECK_MSG(func_ode != nullptr && fjac_ode != nullptr && fpjac != nullptr && fhess_vec != nullptr, "fhn library missing required symbols");

        TWIST::RadauIVPConfig cfg;
        cfg.st = 3;
        cfg.ncol = 8;
        cfg.min_nodes = 20;
        cfg.max_nodes = 150;
        cfg.geps = 1e-7;
        cfg.steady_tol = 1e-6;
        cfg.quiet = true;

        const double rest_ode[2] = { 0.0, 0.0 };
        const double yhat[3] = { 0.0, 0.0, 0.0 };
        const double target_eps = 1e-5;

        bool caught_bad_tf = false;
        try {
            TWIST::Pulse::PulseCollocator::initFromODEWithRadau(10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec, 2, 600, rest_ode, 0.0, { 1.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(), cfg, yhat, true, target_eps, target_eps, true, false);
        }
        catch (const std::invalid_argument &) {
            caught_bad_tf = true;
        }
        TWIST_TEST_CHECK_MSG(caught_bad_tf, "initFromODEWithRadau should reject non-positive tf_ode");

        TWIST::Pulse::PulseCollocator pulse_ode = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec, 2, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(), cfg, yhat, true, target_eps, target_eps, true, false);
        TWIST_TEST_CHECK_MSG(pulse_ode.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false), "prepareFreeLengthTarget after ODE Radau failed");
        TWIST_TEST_CHECK_MSG(!pulse_ode.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "ODE Radau PulseCollocator solve failed");

        std::vector<double> r1(pulse_ode.NUnknowns() + 2, 0.0), yp1(pulse_ode.NUnknowns() + 2, 0.0);
        pulse_ode.evaluatePulseResidual(r1.data(), yp1.data());
        const double rnorm1 = norm2(r1.data(), pulse_ode.NUnknowns() + 2);
        const double c_ref = pulse_ode.waveSpeed();
        double d0_1 = 0.0, d1_1 = 0.0;
        pulse_ode.endpointDistances(d0_1, d1_1);
        TWIST_TEST_CHECK_MSG(rnorm1 < 1e-12, "ODE Radau residual too large");
        TWIST_TEST_CHECK_MSG(std::abs(d0_1 - target_eps) < 1e-12 && std::abs(d1_1 - target_eps) < 1e-12, "Endpoint mismatch");
        {
            std::vector<double> ess_r, ess_i;
            pulse_ode.essentialSpectrumCurve(ess_r, ess_i, 400, 20.0);
            TWIST_TEST_CHECK_MSG(!ess_r.empty() && ess_r.size() == ess_i.size(), "FHN fast pulse essential spectrum empty");
            double max_ess_re = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < ess_r.size(); i++) {
                max_ess_re = std::max(max_ess_re, ess_r[i]);
            }
            TWIST_TEST_CHECK_MSG(std::abs(max_ess_re - (-0.015)) < 1e-5, "FHN fast pulse essential spectrum max Re mismatch");
        }

        // Relax a perturbed Collocator via initFromCollocatorWithRadau (RADAU_DG1)
        TWIST::RadauIVPConfig cfg1 = cfg;
        cfg1.st = 2;
        cfg1.init_speed = c_ref * 1.15;
        TWIST::Pulse::PulseCollocator pulse_col_relaxed = TWIST::Pulse::PulseCollocator::initFromCollocatorWithRadau(10, pulse_ode, fpjac, fhess_vec, L, cfg1, yhat, true, target_eps, target_eps, true);
        TWIST_TEST_CHECK_MSG(pulse_col_relaxed.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false), "prepareFreeLengthTarget after Collocator Radau failed");
        TWIST_TEST_CHECK_MSG(!pulse_col_relaxed.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "Collocator Radau PulseCollocator solve failed");
        std::vector<double> r2(pulse_col_relaxed.NUnknowns() + 2, 0.0), yp2(pulse_col_relaxed.NUnknowns() + 2, 0.0);
        pulse_col_relaxed.evaluatePulseResidual(r2.data(), yp2.data());
        TWIST_TEST_CHECK_MSG(norm2(r2.data(), pulse_col_relaxed.NUnknowns() + 2) < 1e-12 && std::abs(pulse_col_relaxed.waveSpeed() - c_ref) < 1e-9, "Collocator Radau relaxation failed");

        // Relax nodal DAE data via initFromNodalDAEWithRadau (RADAU_DG3)
        const size_t n_nodal = 80;
        std::vector<double> t_nodal = linspace(0.0, 1.0, n_nodal);
        std::vector<double> y_nodal(n_nodal * node);
        pulse_ode.denseOutput(t_nodal.data(), n_nodal, y_nodal.data());
        TWIST::RadauIVPConfig cfg3 = cfg;
        cfg3.st = 4;
        TWIST::Pulse::PulseCollocator pulse_nodal = TWIST::Pulse::PulseCollocator::initFromNodalDAEWithRadau(10, func, fjac, pjac, fpjac, fhess_vec, node, n_nodal, t_nodal.data(), y_nodal.data(), c_ref * 0.9, diffusion, L, p.size(), p.data(), cfg3, yhat, true, target_eps, target_eps, true);
        TWIST_TEST_CHECK_MSG(pulse_nodal.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false), "prepareFreeLengthTarget after nodal DAE Radau failed");
        TWIST_TEST_CHECK_MSG(!pulse_nodal.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "Nodal DAE Radau PulseCollocator solve failed");
        std::vector<double> r3(pulse_nodal.NUnknowns() + 2, 0.0), yp3(pulse_nodal.NUnknowns() + 2, 0.0);
        pulse_nodal.evaluatePulseResidual(r3.data(), yp3.data());
        TWIST_TEST_CHECK_MSG(norm2(r3.data(), pulse_nodal.NUnknowns() + 2) < 1e-12 && std::abs(pulse_nodal.waveSpeed() - c_ref) < 1e-9, "Nodal DAE Radau relaxation failed");

        // Warmup + serializePulseToFile round-trip
        TWIST::Pulse::PulseCollocator pulse_auto = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec, 2, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(), cfg, yhat, true, 0.0, 0.0, true, false);
        TWIST_TEST_CHECK_MSG(pulse_auto.warmupFreeLengthFromPeriodic(0.0, std::pow(0.5, 15), 100, -1, false), "warmupFreeLengthFromPeriodic failed");
        TWIST_TEST_CHECK_MSG(!pulse_auto.solveWithAdaptation(2, 1e-12, 20, 200, 0.0, std::pow(0.5, 15), 100, false), "solveWithAdaptation after warmup failed");

        const std::string init_snap_path = (ctx.makeTempSubdir("pulse_init_snap") / "fhn-default.h5").string();
        pulse_auto.serializePulseToFile(init_snap_path, "fhn");
        {
            TWIST::Pulse::PulseCollocator reloaded_init(init_snap_path, 0);
            std::vector<double> r4(reloaded_init.NUnknowns() + 2, 0.0), yp4(reloaded_init.NUnknowns() + 2, 0.0);
            reloaded_init.evaluatePulseResidual(r4.data(), yp4.data());
            TWIST_TEST_CHECK_MSG(norm2(r4.data(), reloaded_init.NUnknowns() + 2) < 1e-12 && std::abs(reloaded_init.waveSpeed() - pulse_auto.waveSpeed()) < 1e-14, "serializePulseToFile round-trip mismatch");
        }

        // Compact domain sps-continuation growth + trim
        const double L_compact = 60.0;
        TWIST::Pulse::PulseCollocator pulse_compact = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec, 2, 600, rest_ode, 500.0, { 30.0, 2.0, 0.4 }, diffusion, L_compact, p.size(), p.data(), cfg, yhat, false, 1e-6, 1e-6, true, false);
        double d0_before = 0.0, d1_before = 0.0;
        pulse_compact.endpointDistances(d0_before, d1_before);
        TWIST_TEST_CHECK_MSG(d0_before > 1e-6 || d1_before > 1e-6, "Compact domain should exceed 1e-6 before sps continuation");

        TWIST::Pulse::PulseCollocator pulse_fx = TWIST::Pulse::PulseCollocator::initFromODEWithRadau(10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec, 2, 600, rest_ode, 500.0, { 30.0, 2.0, 0.4 }, diffusion, L_compact, p.size(), p.data(), cfg, yhat, false, 1e-6, 1e-6, true, false);
        TWIST_TEST_CHECK_MSG(pulse_fx.continueSpsUntilEndpoints(1e-6, 1e-6, 1e-12, 1e-12, 2, 200, std::pow(0.5, 15), 100, false), "continueSpsUntilEndpoints failed");
        double d0_fx = 0.0, d1_fx = 0.0;
        pulse_fx.endpointDistances(d0_fx, d1_fx);
        std::vector<double> r5a(pulse_fx.NUnknowns() + 2, 0.0), yp5a(pulse_fx.NUnknowns() + 2, 0.0);
        pulse_fx.evaluatePulseResidual(r5a.data(), yp5a.data());
        TWIST_TEST_CHECK_MSG(d0_fx <= 1e-6 && d1_fx <= 1e-6 && pulse_fx.spatialPeriod() > L_compact && norm2(r5a.data(), pulse_fx.NUnknowns() + 2) < 1e-12 && std::abs(pulse_fx.waveSpeed() - c_ref) < 1e-6, "Fixed-L sps continuation postconditions failed");

        TWIST_TEST_CHECK_MSG(pulse_compact.prepareFreeLengthTarget(1e-6, 1e-6, 1e-12, std::pow(0.5, 15), 100, false), "prepareFreeLengthTarget from compact periodic wave failed");
        double d0_fl = 0.0, d1_fl = 0.0;
        pulse_compact.endpointDistances(d0_fl, d1_fl);
        std::vector<double> r5b(pulse_compact.NUnknowns() + 2, 0.0), yp5b(pulse_compact.NUnknowns() + 2, 0.0);
        pulse_compact.evaluatePulseResidual(r5b.data(), yp5b.data());
        TWIST_TEST_CHECK_MSG(d0_fl <= 1.01e-6 && d1_fl <= 1.01e-6 && pulse_compact.spatialPeriod() > L_compact && norm2(r5b.data(), pulse_compact.NUnknowns() + 2) < 1e-12 && std::abs(pulse_compact.waveSpeed() - c_ref) < 1e-6 && std::abs(pulse_compact.waveSpeed() - pulse_fx.waveSpeed()) < 1e-8, "prepareFreeLengthTarget postconditions failed");
    }

    void test_compiled_br_lca_end_to_end(TestContext &ctx)
    {
        const std::string br_spec = "example_models/br_lca.json";
        const std::string br_lib = fmt::format(".cache/models/lib/br_lca{}", TWIST_LIB_EXT);
        const std::string br_init = ".cache/models/init_data/br_lca-default.h5";
        if (!std::filesystem::exists(br_spec) || !std::filesystem::exists(br_lib) || !std::filesystem::exists(br_init)) {
            TWIST_TEST_SKIP("requires compiled br_lca library and .cache/models/init_data/br_lca-default.h5");
        }

        auto [name, func, fjac, pjac, node, p, diffusion, L_spec, lib] = load_base_twave_data_from_spec(br_spec, "default");
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        TWIST_TEST_CHECK_MSG(fpjac != nullptr && fhess_vec != nullptr, "br_lca library missing fpjac or fhess_vec");

        double *t_init = nullptr;
        double *y_init = nullptr;
        size_t nnodes_init = 0;
        double wave_speed_init = 0.0;
        {
            H5::H5File h5_file(br_init, H5F_ACC_RDONLY);
            H5::Group group = h5_file.openGroup("data");
            deserialize(group, "nnodes", nnodes_init);
            deserialize(group, "wave_speed", wave_speed_init);
            deserialize(group, "t", t_init);
            deserialize(group, "y", y_init);
        }

        const double yhat_init[9] = { (-83.3 + 85.0) / 120.0, 0.0, -15.49, 0.1644, 0.01, 0.9814, 0.9673, 0.0033, 0.9884 };

        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3;
        rcfg.ncol = 8;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 150;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        TWIST::Pulse::PulseCollocator pulse = TWIST::Pulse::PulseCollocator::initFromNodalDAEWithRadau(10, func, fjac, pjac, fpjac, fhess_vec, node, nnodes_init, t_init, y_init, wave_speed_init, diffusion, L_spec, p.size(), p.data(), rcfg, yhat_init, true, 0.0, 0.0, true);
        free(t_init);
        free(y_init);

        TWIST::Pulse::PulseAutoInitConfig acfg;
        acfg.eps_rel = 1e-4;
        acfg.solve_geps = 1e-12;
        acfg.solve_min_nodes = 2;
        acfg.solve_max_nodes = -1;
        acfg.min_damp = std::pow(0.5, 15);
        acfg.max_iter = 100;
        acfg.verbose = false;
        TWIST_TEST_CHECK_MSG(pulse.autoInitializePulse(acfg, true, -1), "autoInitializePulse failed on br_lca");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-12, 2, -1, 0.0, std::pow(0.5, 15), 100, false), "solveWithAdaptation failed on br_lca");

        const size_t N_auto = pulse.NUnknowns() + 2;
        std::vector<double> r_auto(N_auto, 0.0), yp_auto(N_auto, 0.0);
        pulse.evaluatePulseResidual(r_auto.data(), yp_auto.data());
        const double rnorm_auto = norm2(r_auto.data(), N_auto);
        const TWIST::Pulse::PulseTailMetrics tm = pulse.computeTailMetrics();
        const double c_ref = pulse.waveSpeed();
        TWIST_TEST_CHECK_MSG(pulse.spatialPeriod() > 70.0, "br_lca expected L > 70");
        TWIST_TEST_CHECK_MSG(rnorm_auto < 1e-12, "br_lca auto residual too large");
        TWIST_TEST_CHECK_MSG(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-2, "br_lca linearity defect too large");

        const std::string snap_path = (ctx.makeTempSubdir("br_lca_pulse") / "br_lca-default.h5").string();
        pulse.serializePulseToFile(snap_path, "br_lca");

        {
            TWIST::Pulse::PulseCollocator reloaded(snap_path, 0);
            const size_t N_rel = reloaded.NUnknowns() + 2;
            std::vector<double> r_rel(N_rel, 0.0), yp_rel(N_rel, 0.0);
            reloaded.evaluatePulseResidual(r_rel.data(), yp_rel.data());
            TWIST_TEST_CHECK_MSG(norm2(r_rel.data(), N_rel) < 1e-12, "br_lca reloaded residual too large");
            TWIST_TEST_CHECK_MSG(std::abs(reloaded.waveSpeed() - c_ref) < 1e-14, "br_lca reloaded speed mismatch");

            reloaded.setContinuationParameter(1);
            reloaded.generateNullspace();
            TWIST::ContinuationBounds bounds{ -0.05, 1e-6, 0.2, 0.5, 5.0, 1e-12, 2, -1, 1, true };
            int accepted = 0;
            double max_cont_res = 0.0;
            for (int step = 0; step < 12; step++) {
                const bool fail = reloaded.solveTWave(3, bounds, 0.0, std::pow(0.5, 15), 100, false);
                TWIST_TEST_CHECK_MSG(!fail, fmt::format("br_lca Free-L g_Na continuation failed at step {}", step + 1));
                const size_t N_c = reloaded.NUnknowns() + 3;
                std::vector<double> r_c(N_c, 0.0), yp_c(N_c, 0.0);
                reloaded.evaluatePulseResidual(r_c.data(), yp_c.data());
                max_cont_res = std::max(max_cont_res, norm2(r_c.data(), N_c));
                accepted++;
            }
            TWIST_TEST_CHECK_MSG(accepted >= 10 && max_cont_res < 1e-12, "br_lca continuation checks failed");
        }

        const double eps_list[4] = { 1e-4, 1e-5, 1e-6, 1e-7 };
        for (int k = 0; k < 4; k++) {
            const double eps_k = eps_list[k];
            TWIST::Pulse::PulseCollocator p_sw(snap_path, 0);
            TWIST_TEST_CHECK_MSG(p_sw.prepareFreeLengthTarget(eps_k, eps_k, 0.0, std::pow(0.5, 15), 100, false), fmt::format("br_lca prepareFreeLengthTarget failed at eps={:.1e}", eps_k));
            TWIST_TEST_CHECK_MSG(!p_sw.solveWithAdaptation(2, 1e-12, 2, -1, 0.0, std::pow(0.5, 15), 100, false), fmt::format("br_lca solveWithAdaptation failed at eps={:.1e}", eps_k));
            const size_t N_sw = p_sw.NUnknowns() + 2;
            std::vector<double> r_sw(N_sw, 0.0), yp_sw(N_sw, 0.0);
            p_sw.evaluatePulseResidual(r_sw.data(), yp_sw.data());
            const double r_sw_norm = norm2(r_sw.data(), N_sw);
            TWIST_TEST_CHECK_MSG(r_sw_norm < 1e-11, fmt::format("br_lca sweep eps={:.1e} residual too large: {:.3e}", eps_k, r_sw_norm));
            TWIST_TEST_CHECK_MSG(std::abs(p_sw.waveSpeed() - c_ref) < 1e-8, fmt::format("br_lca sweep eps={:.1e} speed mismatch", eps_k));
        }

        // Verify br_lca essential spectrum is strictly in LHP
        check_stable_essential_spectrum("br_lca", pulse, 300, 20.0);
    }

    void test_compiled_tp06_end_to_end(TestContext &ctx)
    {
        OmpThreadGuard omp_guard(4);

        const std::string spec = "example_models/tp06.json";
        const std::string lib_path = fmt::format(".cache/models/lib/tp06{}", TWIST_LIB_EXT);
        const std::string init_path = ".cache/models/init_data/tp06-default.h5";
        if (!std::filesystem::exists(spec) || !std::filesystem::exists(lib_path) || !std::filesystem::exists(init_path)) {
            TWIST_TEST_SKIP("requires compiled tp06 library and .cache/models/init_data/tp06-default.h5");
        }

        auto [name, func, fjac, pjac, node, p, diffusion, L_spec, lib] = load_base_twave_data_from_spec(spec, "default");
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        if ((fpjac == nullptr) || (fhess_vec == nullptr)) {
            TWIST_TEST_SKIP("tp06 library missing fpjac/fhess_vec (rebuild with `twist build example_models/tp06.json`)");
        }
        TWIST_TEST_CHECK_MSG(node == 10, fmt::format("Expected tp06 node=10, got {}", node));

        int gna_idx = -1;
        std::vector<double> yhat_init;
        load_spec_param_and_yhat(spec, "GNa", diffusion, node, gna_idx, yhat_init);

        size_t nnodes_init = 0;
        double wave_speed_init = 0.0;
        std::vector<double> t_init, y_init;
        load_cached_init_h5(init_path, nnodes_init, wave_speed_init, t_init, y_init, node);

        // 1. Validate compiled 10D / 31-parameter fpjac and fhess_vec via ProjectionBC FD check
        std::vector<double> p_check = p;
        p_check[0] = wave_speed_init;
        verify_compiled_projection_bcp_fd("tp06", func, fjac, pjac, fpjac, fhess_vec, node, p_check, yhat_init, gna_idx, 1e-5);

        // 2. Initialize via Radau DG IVP relaxation + autoInitializePulse + adaptive collocation solve
        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3;
        rcfg.ncol = 6;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 150;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        // Use L = 60 cm (tp06 default L_spec = 30 cm is shorter than full refractory recovery)
        const double L_tp06_init = 60.0;
        TWIST::Pulse::PulseCollocator pulse = TWIST::Pulse::PulseCollocator::initFromNodalDAEWithRadau(8, func, fjac, pjac, fpjac, fhess_vec, node, nnodes_init, t_init.data(), y_init.data(), wave_speed_init, diffusion, L_tp06_init, p.size(), p.data(), rcfg, yhat_init.data(), true, 0.0, 0.0, true);

        TWIST::Pulse::PulseAutoInitConfig acfg;
        acfg.eps_rel = 1e-4;
        acfg.solve_geps = 1e-11;
        acfg.solve_min_nodes = 10;
        acfg.solve_max_nodes = 200;
        acfg.min_damp = std::pow(0.5, 15);
        acfg.max_iter = 100;
        acfg.verbose = false;
        TWIST_TEST_CHECK_MSG(pulse.autoInitializePulse(acfg, true, -1), "autoInitializePulse failed on tp06");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-11, 10, 200, 0.0, std::pow(0.5, 15), 100, false), "solveWithAdaptation failed on tp06");

        const size_t N_auto = pulse.NUnknowns() + 2;
        std::vector<double> r_auto(N_auto, 0.0), yp_auto(N_auto, 0.0);
        pulse.evaluatePulseResidual(r_auto.data(), yp_auto.data());
        const double rnorm_auto = norm2(r_auto.data(), N_auto);
        const TWIST::Pulse::PulseTailMetrics tm = pulse.computeTailMetrics();
        const double c_ref = pulse.waveSpeed();

        TWIST_TEST_CHECK_MSG(pulse.stableDim() + pulse.unstableDim() == node && pulse.stableDim() > 0 && pulse.unstableDim() > 0, "tp06 saddle dimensions invalid");
        TWIST_TEST_CHECK_MSG(rnorm_auto < 1e-11, fmt::format("tp06 pulse residual too large: {:.3e}", rnorm_auto));
        TWIST_TEST_CHECK_MSG(tm.lin_defect0 < 1e-2 && tm.lin_defect1 < 1e-2, fmt::format("tp06 tail linearity defect too large: ({:.2e}, {:.2e})", tm.lin_defect0, tm.lin_defect1));

        // 3. Serialize + reload round-trip + Free-L continuation in GNa (decreasing from 14.838)
        const std::string out_dir = ctx.makeTempSubdir("tp06_pulse").string();
        const std::string snap_path = out_dir + "/tp06-default.h5";
        pulse.serializePulseToFile(snap_path, "tp06");
        {
            TWIST::Pulse::PulseCollocator reloaded(snap_path, 0);
            const size_t N_rel = reloaded.NUnknowns() + 2;
            std::vector<double> r_rel(N_rel, 0.0), yp_rel(N_rel, 0.0);
            reloaded.evaluatePulseResidual(r_rel.data(), yp_rel.data());
            TWIST_TEST_CHECK_MSG(norm2(r_rel.data(), N_rel) < 1e-11, "tp06 reloaded residual too large");
            TWIST_TEST_CHECK_MSG(std::abs(reloaded.waveSpeed() - c_ref) < 1e-14, "tp06 reloaded speed mismatch");

            TWIST::ContinuationBounds cb{ -0.5, 1e-6, 2.0, 4.0, 20.0, 1e-11, 10, 200, 1, true };
            TWIST::Pulse::pulse_continuation_work_loop(reloaded, gna_idx, cb, 8, "tp06", "default", "GNa", "cont", out_dir, true, false);
            const std::string cont_h5 = out_dir + "/tp06-default-GNa-cont.h5";
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(cont_h5), "tp06 continuation HDF5 not created");

            H5::H5File cf(cont_h5, H5F_ACC_RDONLY);
            const int nsol = get_number_of_solutions(cf);
            TWIST_TEST_CHECK_MSG(nsol >= 6, fmt::format("tp06 continuation took too few steps: {}", nsol));

            TWIST::Pulse::PulseCollocator last_sol(cf, nsol - 1);
            const size_t N_last = last_sol.NUnknowns() + 2;
            std::vector<double> r_last(N_last, 0.0), yp_last(N_last, 0.0);
            last_sol.evaluatePulseResidual(r_last.data(), yp_last.data());
            TWIST_TEST_CHECK_MSG(norm2(r_last.data(), N_last) < 1e-10, "tp06 last continuation solution residual too large");
            TWIST_TEST_CHECK_MSG(last_sol.p()[gna_idx] < p[gna_idx] - 0.1, "tp06 GNa did not advance as expected");
            TWIST_TEST_CHECK_MSG(last_sol.waveSpeed() < c_ref, "tp06 wave speed should decrease as GNa decreases");
        }

        // 4. Endpoint-distance convergence check (speed invariance across eps = 1e-4, 1e-5)
        const double eps_list[2] = { 1e-4, 1e-5 };
        for (int k = 0; k < 2; k++) {
            TWIST::Pulse::PulseCollocator p_sw(snap_path, 0);
            TWIST_TEST_CHECK_MSG(p_sw.prepareFreeLengthTarget(eps_list[k], eps_list[k], 0.0, std::pow(0.5, 15), 100, false), fmt::format("tp06 prepareFreeLengthTarget failed at eps={:.1e}", eps_list[k]));
            TWIST_TEST_CHECK_MSG(!p_sw.solveWithAdaptation(2, 1e-11, 10, 200, 0.0, std::pow(0.5, 15), 100, false), fmt::format("tp06 solveWithAdaptation failed at eps={:.1e}", eps_list[k]));
            TWIST_TEST_CHECK_MSG(std::abs(p_sw.waveSpeed() - c_ref) < 1e-6, fmt::format("tp06 speed mismatch at eps={:.1e}: {:.3e}", eps_list[k], std::abs(p_sw.waveSpeed() - c_ref)));
        }

        // 5. Essential spectrum + pulse spectrum check on converged tp06 pulse
        check_stable_essential_spectrum("tp06", pulse, 300, 20.0);
        {
            std::vector<double> ar, ai, bt, lr, li;
            pulse.spectrum(ar, ai, bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            int n_unst = -1;
            double min_abs = 1e9;
            TWIST::compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), lr, li, n_unst, min_abs);
            TWIST_TEST_CHECK_MSG(!lr.empty(), "tp06 spectrum returned no finite eigenvalues");
            TWIST_TEST_CHECK_MSG(min_abs < 1e-3, fmt::format("tp06 translation eigenvalue too large: {:.3e}", min_abs));
        }
    }

    void test_compiled_tnnp_full_end_to_end(TestContext &ctx)
    {
        OmpThreadGuard omp_guard(4);

        const std::string spec = "example_models/tnnp_full_m_p.json";
        const std::string lib_path = fmt::format(".cache/models/lib/tnnp_full_m_p{}", TWIST_LIB_EXT);
        const std::string init_path = ".cache/models/init_data/tnnp_full_m_p-default.h5";
        if (!std::filesystem::exists(spec) || !std::filesystem::exists(lib_path) || !std::filesystem::exists(init_path)) {
            TWIST_TEST_SKIP("requires compiled tnnp_full_m_p library and .cache/models/init_data/tnnp_full_m_p-default.h5");
        }

        auto [name, func, fjac, pjac, node, p, diffusion, L_spec, lib] = load_base_twave_data_from_spec(spec, "default");
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        if ((fpjac == nullptr) || (fhess_vec == nullptr)) {
            TWIST_TEST_SKIP("tnnp_full_m_p library missing fpjac/fhess_vec (rebuild with `twist build example_models/tnnp_full_m_p.json`)");
        }
        TWIST_TEST_CHECK_MSG(node == 18, fmt::format("Expected tnnp_full_m_p node=18, got {}", node));

        int gna_idx = -1;
        std::vector<double> yhat_init;
        load_spec_param_and_yhat(spec, "g_Na", diffusion, node, gna_idx, yhat_init);

        size_t nnodes_init = 0;
        double wave_speed_init = 0.0;
        std::vector<double> t_init, y_init;
        load_cached_init_h5(init_path, nnodes_init, wave_speed_init, t_init, y_init, node);

        // 1. Validate compiled 18D fpjac/fhess_vec via ProjectionBC FD check
        std::vector<double> p_check = p;
        p_check[0] = wave_speed_init;
        verify_compiled_projection_bcp_fd("tnnp_full_m_p", func, fjac, pjac, fpjac, fhess_vec, node, p_check, yhat_init, gna_idx, 1e-5);

        // 2. Build PulseCollocator directly from the converged periodic profile and grow to asymmetric
        // Free-L targets (eps0=1e-4, eps1=0.08): intracellular Na_i has a ~30s recovery timescale
        // (~1900 cm spatial decay), whereas the action potential & wave speed converge by L ~ 60 cm.
        p[0] = wave_speed_init;
        TWIST::Collocator periodic(6, func, fjac, pjac, node, nnodes_init, t_init.data(), y_init.data(), p.size(), p.data(), diffusion, 0.5 * L_spec);
        periodic.setLibHandle(lib);
        const double eps0_target = 1e-4;
        const double eps1_target = 0.08;
        TWIST::Pulse::PulseCollocator pulse(periodic, fpjac, fhess_vec, yhat_init.data(), true, eps0_target, eps1_target, true);
        TWIST_TEST_CHECK_MSG(pulse.prepareFreeLengthTarget(eps0_target, eps1_target, 0.0, std::pow(0.5, 15), 100, false), "prepareFreeLengthTarget failed on tnnp_full_m_p");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-10, 10, 350, 0.0, std::pow(0.5, 15), 100, false), "solveWithAdaptation failed on tnnp_full_m_p");

        const size_t N_auto = pulse.NUnknowns() + 2;
        std::vector<double> r_auto(N_auto, 0.0), yp_auto(N_auto, 0.0);
        pulse.evaluatePulseResidual(r_auto.data(), yp_auto.data());
        const double rnorm_auto = norm2(r_auto.data(), N_auto);
        const double c_ref = pulse.waveSpeed();

        TWIST_TEST_CHECK_MSG(pulse.stableDim() == 17 && pulse.unstableDim() == 1, fmt::format("Expected tnnp_full_m_p ns=17, nu=1, got ns={}, nu={}", pulse.stableDim(), pulse.unstableDim()));
        TWIST_TEST_CHECK_MSG(rnorm_auto < 1e-10, fmt::format("tnnp_full_m_p pulse residual too large: {:.3e}", rnorm_auto));

        // 3. HDF5 round-trip + Free-L continuation in g_Na
        const std::string out_dir = ctx.makeTempSubdir("tnnp_full_pulse").string();
        const std::string snap_path = out_dir + "/tnnp_full_m_p-default.h5";
        pulse.serializePulseToFile(snap_path, "tnnp_full_m_p");
        {
            TWIST::Pulse::PulseCollocator reloaded(snap_path, 0);
            const size_t N_rel = reloaded.NUnknowns() + 2;
            std::vector<double> r_rel(N_rel, 0.0), yp_rel(N_rel, 0.0);
            reloaded.evaluatePulseResidual(r_rel.data(), yp_rel.data());
            TWIST_TEST_CHECK_MSG(norm2(r_rel.data(), N_rel) < 1e-10, "tnnp_full_m_p reloaded residual too large");
            TWIST_TEST_CHECK_MSG(std::abs(reloaded.waveSpeed() - c_ref) < 1e-13, "tnnp_full_m_p reloaded speed mismatch");

            TWIST::ContinuationBounds cb{ -0.5, 1e-6, 2.0, 4.0, 20.0, 1e-10, 10, 350, 1, true };
            TWIST::Pulse::pulse_continuation_work_loop(reloaded, gna_idx, cb, 6, "tnnp_full_m_p", "default", "g_Na", "cont", out_dir, true, false);
            const std::string cont_h5 = out_dir + "/tnnp_full_m_p-default-g_Na-cont.h5";
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(cont_h5), "tnnp_full_m_p continuation HDF5 not created");

            H5::H5File cf(cont_h5, H5F_ACC_RDONLY);
            const int nsol = get_number_of_solutions(cf);
            TWIST_TEST_CHECK_MSG(nsol >= 5, fmt::format("tnnp_full_m_p continuation took too few steps: {}", nsol));

            TWIST::Pulse::PulseCollocator last_sol(cf, nsol - 1);
            const size_t N_last = last_sol.NUnknowns() + 2;
            std::vector<double> r_last(N_last, 0.0), yp_last(N_last, 0.0);
            last_sol.evaluatePulseResidual(r_last.data(), yp_last.data());
            TWIST_TEST_CHECK_MSG(norm2(r_last.data(), N_last) < 1e-10, "tnnp_full_m_p last continuation solution residual too large");
            TWIST_TEST_CHECK_MSG(last_sol.p()[gna_idx] < p[gna_idx] - 0.1, "tnnp_full_m_p g_Na did not advance as expected");
            TWIST_TEST_CHECK_MSG(last_sol.waveSpeed() < c_ref, "tnnp_full_m_p wave speed should decrease as g_Na decreases");
        }

        // 4. Essential spectrum check on 18D cardiac resting state
        check_stable_essential_spectrum("tnnp_full_m_p", pulse, 300, 20.0);
    }

    void test_compiled_ap_multidiff_pulse(TestContext &ctx)
    {
        OmpThreadGuard omp_guard(4);

        const std::string spec = "example_models/ap.json";
        const std::string lib_path = fmt::format(".cache/models/lib/ap{}", TWIST_LIB_EXT);
        const std::string init_path = ".cache/models/init_data/ap-default.h5";
        if (!std::filesystem::exists(spec) || !std::filesystem::exists(lib_path) || !std::filesystem::exists(init_path)) {
            TWIST_TEST_SKIP("requires compiled ap library and .cache/models/init_data/ap-default.h5");
        }

        auto [name, func, fjac, pjac, node, p, diffusion, L_spec, lib] = load_base_twave_data_from_spec(spec, "default");
        fpjac_t fpjac = TWIST::load_symbol<fpjac_t>(lib, "fpjac", false);
        fhess_vec_t fhess_vec = TWIST::load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
        if ((fpjac == nullptr) || (fhess_vec == nullptr)) {
            TWIST_TEST_SKIP("ap library missing fpjac/fhess_vec (rebuild with `twist build example_models/ap.json`)");
        }
        TWIST_TEST_CHECK_MSG(node == 4 && diffusion.size() == 2, fmt::format("Expected ap node=4, ndiff=2, got node={}, ndiff={}", node, diffusion.size()));

        int b_idx = -1;
        std::vector<double> yhat_init;
        load_spec_param_and_yhat(spec, "b", diffusion, node, b_idx, yhat_init);

        size_t nnodes_init = 0;
        double wave_speed_init = 0.0;
        std::vector<double> t_init, y_init;
        load_cached_init_h5(init_path, nnodes_init, wave_speed_init, t_init, y_init, node);

        // 1. Validate multi-diffusion fpjac/fhess_vec via ProjectionBC FD check
        std::vector<double> p_check = p;
        p_check[0] = wave_speed_init;
        verify_compiled_projection_bcp_fd("ap", func, fjac, pjac, fpjac, fhess_vec, node, p_check, yhat_init, b_idx, 1e-6);

        // 2. Initialize via Radau DG IVP + autoInitializePulse
        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3;
        rcfg.ncol = 8;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 150;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        TWIST::Pulse::PulseCollocator pulse = TWIST::Pulse::PulseCollocator::initFromNodalDAEWithRadau(8, func, fjac, pjac, fpjac, fhess_vec, node, nnodes_init, t_init.data(), y_init.data(), wave_speed_init, diffusion, L_spec, p.size(), p.data(), rcfg, yhat_init.data(), true, 0.0, 0.0, true);

        TWIST::Pulse::PulseAutoInitConfig acfg;
        acfg.eps_rel = 1e-4;
        acfg.solve_geps = 1e-11;
        acfg.solve_min_nodes = 10;
        acfg.solve_max_nodes = 150;
        acfg.min_damp = std::pow(0.5, 15);
        acfg.max_iter = 100;
        acfg.verbose = false;
        TWIST_TEST_CHECK_MSG(pulse.autoInitializePulse(acfg, true, -1), "autoInitializePulse failed on ap");
        TWIST_TEST_CHECK_MSG(!pulse.solveWithAdaptation(2, 1e-11, 10, 150, 0.0, std::pow(0.5, 15), 100, false), "solveWithAdaptation failed on ap");
        TWIST_TEST_CHECK_MSG(pulse.stableDim() == 2 && pulse.unstableDim() == 2, fmt::format("Expected ap multi-diff ns=2, nu=2, got ns={}, nu={}", pulse.stableDim(), pulse.unstableDim()));

        const size_t N_auto = pulse.NUnknowns() + 2;
        std::vector<double> r_auto(N_auto, 0.0), yp_auto(N_auto, 0.0);
        pulse.evaluatePulseResidual(r_auto.data(), yp_auto.data());
        TWIST_TEST_CHECK_MSG(norm2(r_auto.data(), N_auto) < 1e-11, "ap pulse residual too large");

        // 3. Free-L continuation in b
        const std::string out_dir = ctx.makeTempSubdir("ap_pulse").string();
        TWIST::Pulse::PulseCollocator cont(pulse);
        TWIST::ContinuationBounds cb{ 0.05, 1e-6, 0.2, 0.5, 2.0, 1e-11, 10, 150, 1, true };
        TWIST::Pulse::pulse_continuation_work_loop(cont, b_idx, cb, 8, "ap", "default", "b", "cont", out_dir, true, false);
        const std::string cont_h5 = out_dir + "/ap-default-b-cont.h5";
        TWIST_TEST_CHECK_MSG(std::filesystem::exists(cont_h5), "ap continuation HDF5 not created");
        H5::H5File cf(cont_h5, H5F_ACC_RDONLY);
        TWIST_TEST_CHECK_MSG(get_number_of_solutions(cf) >= 6, "ap continuation took too few steps");

        // 4. Multi-diffusion pulse spectrum and exact essential spectrum check
        // At rest (0,0), J_ode = [[-a, -1], [eps*d*b*cc, -eps]] with a=0.07, eps=0.011, d=0.21, b=1.1, cc=3.0
        std::vector<double> ar, ai, bt, lr, li;
        pulse.spectrum(ar, ai, bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
        int n_unst = -1;
        double min_abs = 1e9;
        TWIST::compute_filtered_shifted_spectrum(ar.data(), ai.data(), bt.data(), bt.size(), lr, li, n_unst, min_abs);
        TWIST_TEST_CHECK_MSG(!lr.empty(), "ap spectrum returned no finite eigenvalues");
        TWIST_TEST_CHECK_MSG(min_abs < 1e-4, fmt::format("ap translation eigenvalue too large: {:.3e}", min_abs));
        check_stable_essential_spectrum("ap", pulse, 300, 20.0);
    }
} // namespace TWIST::Tests::PulseTests

#endif // TWIST_INCLUDE_TRAVELING_PULSE
