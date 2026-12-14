#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "pulse/pulse_collocator.h"
#include "test_framework.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace TWIST::Tests::PulseTests
{
    /**
     * @brief Build a PulseCollocator initialized on a uniform nodal mesh via eval_xi(L*(tau - 0.5), y).
     */
    inline TWIST::Pulse::PulseCollocator build_pulse_collocator(const size_t ncol, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const size_t node, const size_t nnodes, const size_t np, const double *p, const double L0, const double *yhat_init, const bool free_length, const double eps0, const double eps1, const std::function<void(double xi, double *y_ptr)> &eval_xi)
    {
        std::vector<double> t(nnodes);
        std::vector<double> y_nodal(nnodes * node, 0.0);
        const double L = 2.0 * L0 * p[np - 1];
        for (size_t i = 0; i < nnodes; i++) {
            t[i] = (double)i / (double)(nnodes - 1);
            eval_xi(L * (t[i] - 0.5), &y_nodal[i * node]);
        }
        return TWIST::Pulse::PulseCollocator(ncol, func, fjac, pjac, fpjac, fhess_vec, node, nnodes, t.data(), y_nodal.data(), np, p, {}, L0, yhat_init, free_length, eps0, eps1);
    }

    // Projection BC and analytical Jacobian tests (suite_pulse_projection.cpp)
    void test_analytical_jacobian_vs_fd(TestContext &ctx);
    void test_complex_conjugate_crossing(TestContext &ctx);

    // Synthetic homoclinic pulse tests (suite_pulse_synthetic.cpp)
    void test_exact_sech2_pulse(TestContext &ctx);
    void test_moving_equilibrium_continuation(TestContext &ctx);
    void test_stiff_asymmetric_auto_init(TestContext &ctx);
    void test_saddle_focus_auto_init(TestContext &ctx);

    // Pulse spectra tests (suite_pulse_spectra.cpp)
    void test_spectra_poschl_teller_exact(TestContext &ctx);
    void test_spectra_solver_strategies(TestContext &ctx);
    void test_spectra_fhn_fast_vs_slow_fold(TestContext &ctx);
    void test_spectra_postprocess_hdf5(TestContext &ctx);

    // Compiled model regression tests (suite_pulse_compiled.cpp)
    void test_compiled_fhn_and_perf(TestContext &ctx);
    void test_radau_ivp_initialization(TestContext &ctx);
    void test_compiled_br_lca_end_to_end(TestContext &ctx);
    void test_compiled_tp06_end_to_end(TestContext &ctx);
    void test_compiled_tnnp_full_end_to_end(TestContext &ctx);
    void test_compiled_ap_multidiff_pulse(TestContext &ctx);
} // namespace TWIST::Tests::PulseTests

#endif // TWIST_INCLUDE_TRAVELING_PULSE
