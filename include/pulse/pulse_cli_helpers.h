#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "pulse/pulse_collocator.h"
#include "simdjson.h"
#include <string>
#include <vector>

namespace TWIST::Pulse
{
    /// @brief Load rest_state from a model spec and apply coordinate transforms.
    std::vector<double> load_transformed_ode_rest_state(const simdjson::dom::element &doc);

    /// @brief Expand an ODE-dimensional state vector to traveling-wave coordinates.
    std::vector<double> expand_ode_state_to_twave(const std::vector<double> &rest_ode, const diffusion_t &diffusion, size_t node_twave);

    /// @brief Extract an ODE-dimensional state vector from traveling-wave coordinates.
    std::vector<double> extract_ode_state_from_twave(const std::vector<double> &twave_state, const diffusion_t &diffusion, size_t n_ode);

    /// @brief Resolve the asymptotic equilibrium guess from CLI overrides or the model spec.
    std::vector<double> resolve_twave_yhat_init(const simdjson::dom::element &doc, const diffusion_t &diffusion, size_t n_ode, size_t node_twave, const std::vector<double> &rest_state, bool rest_from_endpoints, bool &use_endpoint_avg);

    /// @brief Construct a PulseCollocator from a periodic Collocator wave profile.
    void build_pulse_from_periodic_collocator(TWIST::Collocator &col, const TWIST::LibHandle &lib, const std::vector<double> &yhat_init, bool use_endpoint_avg, bool use_free_length, double eps0_req, double eps1_req, bool center_tail, PulseCollocator &dst);

    /// @brief Refine a traveling pulse solution and print convergence diagnostics.
    bool refine_and_report_pulse(PulseCollocator &pulse, bool use_free_length, bool from_periodic_source, double eps0_req, double eps1_req, int parnum, int solve_nadapt, double solve_geps, int solve_min_nodes, int solve_max_nodes, double solve_tol, double solve_min_damp, int solve_max_iter, bool quiet, bool auto_select_eps = false, double eps_rel = 1e-4, bool skip_if_converged = false);

    /// @brief Plot a traveling pulse profile and/or spectrum using the embedded Python visualizer.
    void plot_pulse_profile(PulseCollocator &pulse, const simdjson::dom::element &doc, const diffusion_t &diffusion, bool plot_wave, bool plot_dense, bool plot_spectrum = false, const std::vector<double> &alphar = {}, const std::vector<double> &alphai = {}, const std::vector<double> &beta = {}, const std::vector<double> &ess_real = {}, const std::vector<double> &ess_imag = {});
} // namespace TWIST::Pulse

#endif
