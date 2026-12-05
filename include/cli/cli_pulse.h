#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/cli_common.h"
#include "pulse/pulse_collocator.h"
#include "simdjson.h"
#include <cmath>
#include <optional>
#include <string>
#include <vector>

struct PulseArgs : public argparse::Args
{
    std::string &model = arg("model", "path to JSON spec file of the model (assumed that model is compiled and pulse initialized)");
    std::string &parameter_set = kwarg("parameter-set", "which parameter set to use").set_default("default");
    std::vector<std::string> &from_data = kwarg("from-data", "input HDF5 file and optional solution index: <file.h5> [index]").set_default(std::vector<std::string>{}).multi_argument();

    // pulse & boundary options (also used when importing periodic HDF5 files via --from-data)
    std::vector<double> &rest_state = kwarg("rest-state", "override initial asymptotic equilibrium state vector").set_default(std::vector<double>{}).multi_argument();
    bool &rest_from_endpoints = flag("rest-from-endpoints", "initialize equilibrium guess from endpoint average instead of JSON rest_state").set_default(false);
    bool &no_center = flag("no-center", "do not cyclically rotate periodic input profiles to place the tail at tau=0,1").set_default(false);
    std::optional<double> &eps = kwarg("eps", "target endpoint distance ||y(0)-yhat|| = ||y(1)-yhat|| = eps (Free-L mode)");
    std::optional<double> &eps0 = kwarg("eps0", "target left endpoint distance ||y(0)-yhat|| (Free-L mode)");
    std::optional<double> &eps1 = kwarg("eps1", "target right endpoint distance ||y(1)-yhat|| (Free-L mode)");
    double &eps_rel = kwarg("eps-rel", "target relative endpoint distance ||y-yhat|| / max||y-yhat|| when importing periodic data without --eps/--eps0/--eps1").set_default(1e-4);
    bool &fixed_length = flag("fixed-length", "use fixed-L projection BVP with integral phase condition instead of Free-L").set_default(false);
    bool &solve_only = flag("solve-only", "refine the initial traveling pulse without performing continuation").set_default(false);
    bool &plot = flag("plot", "plot the refined traveling pulse when --solve-only is set").set_default(false);
    bool &plot_dense = flag("plot-dense", "plot dense collocation output when --plot is set").set_default(false);
    bool &spectrum = flag("spectrum", "compute the spectrum of the refined traveling pulse when --solve-only is set").set_default(false);

    // continuation options
    bool &forward = flag("f,forward", "perform continuation in forward direction").set_default(false);
    bool &backward = flag("b,backward", "perform continuation in backward direction").set_default(false);
    std::optional<std::string> &parameter = kwarg("p,parameter", "name of continuation parameter");
    double &ds = kwarg("ds", "initial step size").set_default(0.05);
    double &dsmin = kwarg("dsmin", "min step size").set_default(1e-6);
    double &dsmax = kwarg("dsmax", "max step size").set_default(0.2);
    std::optional<double> &parmin = kwarg("parmin", "min parameter value");
    std::optional<double> &parmax = kwarg("parmax", "max parameter value");
    int &max_steps = kwarg("max-steps", "maximum number of continuation steps").set_default(5000);

    // solver options
    std::optional<int> &ncol = kwarg("ncol", "number of spatial collocation points when converting periodic --from-data (auto-inferred if omitted)");
    double &solve_tol = kwarg("solve-tol", "tolerance for traveling pulse solver").set_default(0.0);
    double &solve_geps = kwarg("solve-geps", "global tolerance for traveling pulse solution when adapting the mesh").set_default(1e-12);
    double &solve_min_damp = kwarg("solve-min-damp", "minimum damping factor when performing Newton's method").set_default(std::pow(0.5, 15));
    int &solve_max_iter = kwarg("solve-max-iter", "maximum number of Newton iterations for solver").set_default(100);
    int &solve_nadapt = kwarg("solve-nadapt", "number of times to adapt the mesh").set_default(2);
    int &solve_min_nodes = kwarg("solve-min-nodes", "minimum number of nodes required when adapting the mesh").set_default(2);
    int &solve_max_nodes = kwarg("solve-max-nodes", "maximum number of nodes required when adapting the mesh").set_default(-1);
    std::optional<int> &nthreads = kwarg("nthreads", "set the number of OpenMP threads to be used for the solver");
    bool &quiet = flag("q,solve-quietly", "don't show solver information").set_default(false);
    bool &verbose = flag("v,verbose", "print Newton iterations during continuation").set_default(false);

    // output options
    std::string &tag = kwarg("t,tag", "tag for output file").set_default("latest");
    std::string &prefix = kwarg("prefix", "output directory prefix").set_default(".cache/pulse_continuation");

    int run() override;
    void welcome() override;
};

namespace TWIST::PulseCLI
{
    std::vector<double> load_transformed_ode_rest_state(const simdjson::dom::element &doc);
    std::vector<double> expand_ode_state_to_twave(const std::vector<double> &rest_ode, const diffusion_t &diffusion, size_t node_twave);
    std::vector<double> extract_ode_state_from_twave(const std::vector<double> &twave_state, const diffusion_t &diffusion, size_t n_ode);

    std::vector<double> resolve_twave_yhat_init(
        const simdjson::dom::element &doc,
        const diffusion_t &diffusion,
        size_t n_ode,
        size_t node_twave,
        const std::vector<double> &rest_state,
        bool rest_from_endpoints,
        bool &use_endpoint_avg);

    void load_pulse_collocator_safely(const H5::H5File &h5data, int solution_index, TWIST::PulseCollocator &dst);

    void build_pulse_from_periodic_collocator(
        TWIST::Collocator &col,
        void *lib,
        const std::vector<double> &yhat_init,
        bool use_endpoint_avg,
        bool use_free_length,
        double eps0_req,
        double eps1_req,
        bool center_tail,
        TWIST::PulseCollocator &dst);

    bool refine_and_report_pulse(
        TWIST::PulseCollocator &pulse,
        bool use_free_length,
        bool from_periodic_source,
        double eps0_req,
        double eps1_req,
        int parnum,
        int solve_nadapt,
        double solve_geps,
        int solve_min_nodes,
        int solve_max_nodes,
        double solve_tol,
        double solve_min_damp,
        int solve_max_iter,
        bool quiet,
        bool auto_select_eps = false,
        double eps_rel = 1e-4,
        bool skip_if_converged = false);

    void plot_pulse_profile(
        TWIST::PulseCollocator &pulse,
        const simdjson::dom::element &doc,
        const diffusion_t &diffusion,
        bool plot_wave,
        bool plot_dense,
        bool plot_spectrum = false,
        const std::vector<double> &alphar = {},
        const std::vector<double> &alphai = {},
        const std::vector<double> &beta = {},
        const std::vector<double> &ess_real = {},
        const std::vector<double> &ess_imag = {});
} // namespace TWIST::PulseCLI

#endif
