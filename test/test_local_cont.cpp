#include "local/local_equilibrium.h"
#include "local/local_hdf5.h"
#include "local/local_limit_cycle.h"
#include "local/local_system.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fmt/core.h>
#include <stdexcept>

using namespace TWIST::Local;

namespace
{
    int g_failures = 0;

    void check(const bool cond, const char *msg)
    {
        if (!cond) {
            fmt::println(stderr, "FAIL: {}", msg);
            g_failures++;
        }
    }

    // -------------------------------------------------------------------------
    // Model 1: Supercritical Hopf normal form
    //   dx/dt = mu*x - y - x*(x^2 + y^2)
    //   dy/dt = x + mu*y - y*(x^2 + y^2)
    // -------------------------------------------------------------------------
    void hopf_super_func(const RP(double) u, const RP(double) p, RP(double) out)
    {
        const double x = u[0], y = u[1], mu = p[0];
        const double r2 = x * x + y * y;
        out[0] = mu * x - y - x * r2;
        out[1] = x + mu * y - y * r2;
    }

    void hopf_super_fjac(const RP(double) u, const RP(double) p, RP(double) J)
    {
        const double x = u[0], y = u[1], mu = p[0];
        const double r2 = x * x + y * y;
        J[0] = mu - r2 - 2.0 * x * x;
        J[1] = -1.0 - 2.0 * x * y;
        J[2] = 1.0 - 2.0 * x * y;
        J[3] = mu - r2 - 2.0 * y * y;
    }

    void hopf_super_pjac(const RP(double) u, const RP(double), const RP(int) pmask, const int nparam, RP(double) Jp)
    {
        for (int c = 0; c < nparam; c++) {
            const int pidx = pmask[c];
            Jp[0 * nparam + c] = (pidx == 0) ? u[0] : 0.0;
            Jp[1 * nparam + c] = (pidx == 0) ? u[1] : 0.0;
        }
    }

    // -------------------------------------------------------------------------
    // Model 2: Bautin (subcritical Hopf at mu=0 with l1=+1, LPC at mu=-0.25)
    //   dx/dt = mu*x - y + x*r^2 - x*r^4
    //   dy/dt = x + mu*y + y*r^2 - y*r^4
    // -------------------------------------------------------------------------
    void bautin_func(const RP(double) u, const RP(double) p, RP(double) out)
    {
        const double x = u[0], y = u[1], mu = p[0];
        const double r2 = x * x + y * y;
        const double radial = mu + r2 - r2 * r2;
        out[0] = radial * x - y;
        out[1] = x + radial * y;
    }

    void bautin_fjac(const RP(double) u, const RP(double) p, RP(double) J)
    {
        const double x = u[0], y = u[1], mu = p[0];
        const double r2 = x * x + y * y;
        const double radial = mu + r2 - r2 * r2;
        const double dr_dr2 = 1.0 - 2.0 * r2;
        J[0] = radial + 2.0 * x * x * dr_dr2;
        J[1] = -1.0 + 2.0 * x * y * dr_dr2;
        J[2] = 1.0 + 2.0 * x * y * dr_dr2;
        J[3] = radial + 2.0 * y * y * dr_dr2;
    }

    void bautin_pjac(const RP(double) u, const RP(double), const RP(int) pmask, const int nparam, RP(double) Jp)
    {
        for (int c = 0; c < nparam; c++) {
            const int pidx = pmask[c];
            Jp[0 * nparam + c] = (pidx == 0) ? u[0] : 0.0;
            Jp[1 * nparam + c] = (pidx == 0) ? u[1] : 0.0;
        }
    }

    // -------------------------------------------------------------------------
    // Model 3: Fold (LP): dx/dt = mu - x^2, dy/dt = -y
    // -------------------------------------------------------------------------
    void fold_func(const RP(double) u, const RP(double) p, RP(double) out)
    {
        out[0] = p[0] - u[0] * u[0];
        out[1] = -u[1];
    }

    void fold_fjac(const RP(double) u, const RP(double), RP(double) J)
    {
        J[0] = -2.0 * u[0];
        J[1] = 0.0;
        J[2] = 0.0;
        J[3] = -1.0;
    }

    void fold_pjac(const RP(double), const RP(double), const RP(int) pmask, const int nparam, RP(double) Jp)
    {
        for (int c = 0; c < nparam; c++) {
            Jp[0 * nparam + c] = (pmask[c] == 0) ? 1.0 : 0.0;
            Jp[1 * nparam + c] = 0.0;
        }
    }

    // -------------------------------------------------------------------------
    // Model 4: Pitchfork (BP): dx/dt = mu*x - x^3, dy/dt = -y
    // -------------------------------------------------------------------------
    void pitchfork_func(const RP(double) u, const RP(double) p, RP(double) out)
    {
        out[0] = p[0] * u[0] - u[0] * u[0] * u[0];
        out[1] = -u[1];
    }

    void pitchfork_fjac(const RP(double) u, const RP(double) p, RP(double) J)
    {
        J[0] = p[0] - 3.0 * u[0] * u[0];
        J[1] = 0.0;
        J[2] = 0.0;
        J[3] = -1.0;
    }

    void pitchfork_pjac(const RP(double) u, const RP(double), const RP(int) pmask, const int nparam, RP(double) Jp)
    {
        for (int c = 0; c < nparam; c++) {
            Jp[0 * nparam + c] = (pmask[c] == 0) ? u[0] : 0.0;
            Jp[1 * nparam + c] = 0.0;
        }
    }

    // -------------------------------------------------------------------------
    // Model 5: Rossler system (p = [a, b, c], continue in c)
    //   dx/dt = -y - z
    //   dy/dt = x + a*y
    //   dz/dt = b + z*(x - c)
    // -------------------------------------------------------------------------
    void rossler_func(const RP(double) u, const RP(double) p, RP(double) out)
    {
        out[0] = -u[1] - u[2];
        out[1] = u[0] + p[0] * u[1];
        out[2] = p[1] + u[2] * (u[0] - p[2]);
    }

    void rossler_fjac(const RP(double) u, const RP(double) p, RP(double) J)
    {
        J[0] = 0.0;   J[1] = -1.0;  J[2] = -1.0;
        J[3] = 1.0;   J[4] = p[0];  J[5] = 0.0;
        J[6] = u[2];  J[7] = 0.0;   J[8] = u[0] - p[2];
    }

    void rossler_pjac(const RP(double) u, const RP(double), const RP(int) pmask, const int nparam, RP(double) Jp)
    {
        for (int col = 0; col < nparam; col++) {
            const int k = pmask[col];
            Jp[0 * nparam + col] = 0.0;
            Jp[1 * nparam + col] = (k == 0) ? u[1] : 0.0;
            Jp[2 * nparam + col] = (k == 1) ? 1.0 : ((k == 2) ? -u[2] : 0.0);
        }
    }

    void test_supercritical_hopf()
    {
        fmt::println("[Test 1] Supercritical Hopf normal form + limit cycle + Floquet...");
        const double y0[2] = { 0.0, 0.0 };
        const double p0[1] = { -0.4 };
        LocalODESystem sys;
        sys.initFromFunctions(hopf_super_func, hopf_super_fjac, hopf_super_pjac, 2, 1, 0, y0, p0, "hopf_super", "default", "mu");

        LocalContinuationConfig cfg;
        cfg.forward = true;
        cfg.backward = true;
        cfg.parmin = -0.5;
        cfg.parmax = 0.6;
        cfg.ds = 0.05;
        cfg.dsmax = 0.1;
        cfg.ncol = 4;
        cfg.nnodes = 20;
        cfg.hopf_amp = 1e-2;
        cfg.compute_floquet = true;

        EquilibriumContinuer eq;
        eq.init(sys);
        EquilibriumBranch eq_br;
        eq_br.name = "eq_0";
        eq.runFromStart(cfg, eq_br, false);

        int hb_idx = -1;
        for (ptrdiff_t i = 0; i < eq_br.count; i++) {
            if (eq_br.pts[i].stype == LocalBifType::hopf) {
                hb_idx = (int)i;
                break;
            }
        }
        check(hb_idx >= 0, "Supercritical Hopf detected");
        if (hb_idx < 0) {
            return;
        }
        const auto &hb = eq_br.pts[hb_idx];
        check(std::abs(hb.p[0] - 0.0) < 1e-7, "Supercritical Hopf at mu == 0");
        check(std::abs(hb.omega - 1.0) < 1e-7, "Supercritical Hopf omega == 1");
        check(std::abs(hb.l1 - (-2.0)) < 1e-4, "Supercritical Hopf first Lyapunov l1 == -2 (unit q)");

        LimitCycleContinuer lc;
        lc.init(sys, cfg.ncol);
        check(lc.initFromHopf(hb, cfg), "Hopf branch switch initialization succeeded");

        LimitCycleBranch lc_br;
        lc_br.name = "lc_0";
        lc_br.parent_branch = "eq_0";
        lc_br.parent_index = hb_idx;
        lc.continueBranch(cfg, lc_br, false, false);

        check(lc_br.count >= 5, "Supercritical limit-cycle branch continued across [0, 0.6]");
        const auto &last = lc_br.pts[lc_br.count - 1];
        const double mu_end = last.p[0];
        const double r_exact = std::sqrt(std::max(0.0, mu_end));
        check(mu_end > 0.4, "Supercritical LC reached mu > 0.4");
        check(std::abs(last.y_max[0] - r_exact) < 5e-4, "LC amplitude matches sqrt(mu)");
        check(std::abs(last.T - 2.0 * M_PI) < 1e-4, "LC period matches 2*pi");
        check(last.trivial_err < 1e-6, "LC trivial Floquet multiplier == 1");
        check(last.n_unstable == 0, "Supercritical LC is stable (n_unstable == 0)");

        // Check analytical non-trivial Floquet multiplier exp(-2 * mu * T) = exp(-4 * pi * mu)
        if (last.nfloq == 2) {
            const double d0 = std::hypot(last.mu_real[0] - 1.0, last.mu_imag[0]);
            const double d1 = std::hypot(last.mu_real[1] - 1.0, last.mu_imag[1]);
            const int nt_idx = (d0 < d1) ? 1 : 0;
            const double mu_exact_nt = std::exp(-4.0 * M_PI * mu_end);
            check(std::abs(last.mu_real[nt_idx] - mu_exact_nt) < 1e-4, "Non-trivial Floquet multiplier matches exp(-4*pi*mu)");
        }
    }

    void test_bautin_subcritical_lpc()
    {
        fmt::println("[Test 2] Bautin subcritical Hopf + LPC fold at mu=-0.25...");
        const double y0[2] = { 0.0, 0.0 };
        const double p0[1] = { -0.4 };
        LocalODESystem sys;
        sys.initFromFunctions(bautin_func, bautin_fjac, bautin_pjac, 2, 1, 0, y0, p0, "bautin", "default", "mu");

        LocalContinuationConfig cfg;
        cfg.forward = true;
        cfg.backward = true;
        cfg.parmin = -0.5;
        cfg.parmax = 0.25;
        cfg.ds = 0.05;
        cfg.dsmax = 0.1;
        cfg.ncol = 4;
        cfg.nnodes = 24;
        cfg.hopf_amp = 1e-2;
        cfg.compute_floquet = true;

        EquilibriumContinuer eq;
        eq.init(sys);
        EquilibriumBranch eq_br;
        eq_br.name = "eq_0";
        eq.runFromStart(cfg, eq_br, false);

        int hb_idx = -1;
        for (ptrdiff_t i = 0; i < eq_br.count; i++) {
            if (eq_br.pts[i].stype == LocalBifType::hopf) {
                hb_idx = (int)i;
                break;
            }
        }
        check(hb_idx >= 0, "Bautin Hopf detected");
        if (hb_idx < 0) {
            return;
        }
        check(eq_br.pts[hb_idx].l1 > 0.9, "Bautin Hopf has positive l1 (+1)");

        LimitCycleContinuer lc;
        lc.init(sys, cfg.ncol);
        check(lc.initFromHopf(eq_br.pts[hb_idx], cfg), "Bautin Hopf switch succeeded");

        LimitCycleBranch lc_br;
        lc_br.name = "lc_0";
        lc.continueBranch(cfg, lc_br, false, false);

        int lpc_idx = -1;
        for (ptrdiff_t i = 0; i < lc_br.count; i++) {
            if (lc_br.pts[i].stype == LocalBifType::foldPeriodic) {
                lpc_idx = (int)i;
                break;
            }
        }
        check(lpc_idx >= 0, "Bautin fold of limit cycles (LPC) detected");
        if (lpc_idx >= 0) {
            check(std::abs(lc_br.pts[lpc_idx].p[0] - (-0.25)) < 1e-4, "LPC located at exact mu = -0.25");
            check(std::abs(lc_br.pts[lpc_idx].y_max[0] - (1.0 / std::sqrt(2.0))) < 5e-3, "LPC radius matches 1/sqrt(2)");
        }
        check(lc_br.pts[0].n_unstable == 1, "Subcritical branch starts unstable (n_unstable == 1)");
        check(lc_br.pts[lc_br.count - 1].n_unstable == 0 && lc_br.pts[lc_br.count - 1].p[0] > 0.1,
            "Branch turns around LPC onto stable upper branch");
    }

    void test_lp_and_bp()
    {
        fmt::println("[Test 3] Fold (LP) & Pitchfork Branch Point (BP) switching...");
        // LP test: mu = x^2 (fold at x=0, mu=0)
        {
            const double y0[2] = { 1.0, 0.0 };
            const double p0[1] = { 1.0 };
            LocalODESystem sys;
            sys.initFromFunctions(fold_func, fold_fjac, fold_pjac, 2, 1, 0, y0, p0, "fold", "default", "mu");

            LocalContinuationConfig cfg;
            cfg.forward = true;
            cfg.backward = true;
            cfg.parmin = -0.5;
            cfg.parmax = 1.5;
            cfg.ds = 0.05;
            cfg.dsmax = 0.15;

            EquilibriumContinuer eq;
            eq.init(sys);
            EquilibriumBranch br;
            eq.runFromStart(cfg, br, false);

            int lp_idx = -1;
            for (ptrdiff_t i = 0; i < br.count; i++) {
                if (br.pts[i].stype == LocalBifType::saddleNode) {
                    lp_idx = (int)i;
                    break;
                }
            }
            check(lp_idx >= 0, "Saddle-node LP detected");
            if (lp_idx >= 0) {
                check(std::abs(br.pts[lp_idx].p[0]) < 1e-6, "LP located at mu == 0");
                check(std::abs(br.pts[lp_idx].y[0]) < 1e-6, "LP state at x == 0");
            }
        }

        // Pitchfork BP test + secondary branch switching
        {
            const double y0[2] = { 0.0, 0.0 };
            const double p0[1] = { -0.5 };
            LocalODESystem sys;
            sys.initFromFunctions(pitchfork_func, pitchfork_fjac, pitchfork_pjac, 2, 1, 0, y0, p0, "pitchfork", "default", "mu");

            LocalContinuationConfig cfg;
            cfg.forward = true;
            cfg.backward = true;
            cfg.parmin = -0.6;
            cfg.parmax = 1.0;
            cfg.ds = 0.05;
            cfg.dsmax = 0.12;

            EquilibriumContinuer eq;
            eq.init(sys);
            EquilibriumBranch eq0;
            eq.runFromStart(cfg, eq0, false);

            int bp_idx = -1;
            for (ptrdiff_t i = 0; i < eq0.count; i++) {
                if (eq0.pts[i].stype == LocalBifType::branchPoint) {
                    bp_idx = (int)i;
                    break;
                }
            }
            check(bp_idx >= 0, "Pitchfork BP detected on trivial branch");
            if (bp_idx >= 0) {
                check(std::abs(eq0.pts[bp_idx].p[0]) < 1e-6, "BP located at mu == 0");
                double sec_tang[3] = { 0.0, 0.0, 0.0 };
                check(eq.computeBPBranchTangent(eq0.pts[bp_idx], sec_tang), "Computed BP secondary tangent");

                EquilibriumPoint seed = eq0.pts[bp_idx];
                memcpy(seed.tangent, sec_tang, 3 * sizeof(double));
                EquilibriumBranch eq1;
                eq.run(seed, cfg, eq1, false);
                check(eq1.count > 4, "Continued secondary pitchfork branch");
                const auto &end_pt = eq1.pts[eq1.count - 1];
                check(std::abs(end_pt.y[0]) > 0.3 && std::abs(end_pt.y[0] * end_pt.y[0] - end_pt.p[0]) < 1e-5,
                    "Secondary pitchfork branch satisfies x^2 == mu");
            }
        }
    }

    void test_rossler_sim_pd_and_hdf5()
    {
        fmt::println("[Test 4] Rossler --from-sim -> PD -> 2T branch switch + HDF5 round-trip...");
        const double y0[3] = { 1.0, 1.0, 0.1 };
        const double p0[3] = { 0.2, 0.2, 2.4 };
        LocalODESystem sys;
        sys.initFromFunctions(rossler_func, rossler_fjac, rossler_pjac, 3, 3, 2, y0, p0, "rossler", "default", "c");

        LocalContinuationConfig cfg;
        cfg.forward = true;
        cfg.backward = false;
        cfg.parmin = 2.0;
        cfg.parmax = 3.2;
        cfg.ds = 0.04;
        cfg.dsmin = 1e-7;
        cfg.dsmax = 0.08;
        cfg.ncol = 4;
        cfg.nnodes = 30;
        cfg.min_nodes = 15;
        cfg.max_nodes = 120;
        cfg.hopf_amp = 2e-2;
        cfg.compute_floquet = true;

        LimitCycleContinuer lc;
        lc.init(sys, cfg.ncol);
        check(lc.initFromSimulation(cfg, 120.0, 200.0, y0), "Rossler initFromSimulation converged");

        LimitCycleBranch lc0;
        lc0.name = "lc_0";
        lc.continueBranch(cfg, lc0, false, false);

        int pd_idx = -1;
        for (ptrdiff_t i = 0; i < lc0.count; i++) {
            if (lc0.pts[i].stype == LocalBifType::periodDoubling) {
                pd_idx = (int)i;
                break;
            }
        }
        check(lc0.count > 10, "Rossler primary LC branch continued cleanly");
        check(pd_idx >= 0, "Rossler Period-Doubling (PD) bifurcation detected");
        if (pd_idx < 0) {
            return;
        }
        const auto &pd_pt = lc0.pts[pd_idx];
        check(pd_pt.p[2] > 2.6 && pd_pt.p[2] < 3.1, "Rossler PD c value in expected range (2.6..3.1)");
        check(pd_pt.has_pd_info && pd_pt.phi_pd != nullptr, "PD eigenfunction extracted");

        LimitCycleContinuer lc2_solver;
        lc2_solver.init(sys, cfg.ncol);
        check(lc2_solver.initFromPD(pd_pt, cfg), "Period-2T branch initialized from PD");

        LimitCycleBranch lc1;
        lc1.name = "lc_1";
        lc1.parent_branch = "lc_0";
        lc1.parent_index = pd_idx;
        lc2_solver.continueBranch(cfg, lc1, false, false);

        check(lc1.count >= 4, "Period-2T branch continued cleanly");
        check(lc1.pts[0].T > 1.8 * pd_pt.T && lc1.pts[0].T < 2.2 * pd_pt.T, "Period-2T cycle has doubled period ~ 2 * T_PD");
        check(lc1.pts[lc1.count - 1].trivial_err < 1e-4, "Period-2T Floquet trivial multiplier near 1");

        // HDF5 archive round-trip
        const std::string h5_tmp = "/tmp/twist_test_local_cont_rossler.h5";
        std::filesystem::remove(h5_tmp);
        LimitCycleBranch arr[2] = { std::move(lc0), std::move(lc1) };
        LocalHDF5Archive::write(h5_tmp, sys, nullptr, 0, arr, 2);

        const auto meta = LocalHDF5Archive::readMetadata(h5_tmp);
        check(meta.name == "rossler" && meta.parameter_name == "c" && meta.lc_branch_names.size() == 2,
            "HDF5 metadata round-trip matches");

        LimitCycleBranch loaded_lc1;
        LocalHDF5Archive::loadLimitCycleBranch(h5_tmp, "lc_1", loaded_lc1);
        check(loaded_lc1.count == arr[1].count && loaded_lc1.parent_branch == "lc_0" && loaded_lc1.parent_index == pd_idx,
            "HDF5 limit-cycle branch count and parent lineage preserved");

        const auto bifs = LocalHDF5Archive::listBifurcations(h5_tmp);
        bool saw_pd = false;
        for (const auto &b : bifs) {
            if (b.stype == LocalBifType::periodDoubling) {
                saw_pd = true;
            }
        }
        check(saw_pd, "HDF5 bifurcation index lists PD");
        std::filesystem::remove(h5_tmp);
    }

    void test_missing_symbol_error()
    {
        fmt::println("[Test 5] Strict null-symbol check (no FD fallback)...");
        const double y0[2] = { 0.0, 0.0 };
        const double p0[1] = { 0.0 };
        LocalODESystem sys;
        bool threw = false;
        try {
            sys.initFromFunctions(hopf_super_func, hopf_super_fjac, nullptr, 2, 1, 0, y0, p0, "bad", "default", "mu");
        }
        catch (const std::exception &) {
            threw = true;
        }
        check(threw, "Null pjac pointer rejected at load/init time");
    }
} // namespace

int main()
{
    test_supercritical_hopf();
    test_bautin_subcritical_lpc();
    test_lp_and_bp();
    test_rossler_sim_pd_and_hdf5();
    test_missing_symbol_error();

    if (g_failures == 0) {
        fmt::println("\nALL LOCAL CONTINUATION TESTS PASSED.");
        return 0;
    }
    fmt::println(stderr, "\n{} TEST ASSERTION(S) FAILED.", g_failures);
    return 1;
}
