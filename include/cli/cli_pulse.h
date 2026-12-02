#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/cli_common.h"
#include <limits>
#include <optional>
#include <string>
#include <vector>

enum class PulseInitMethod
{
    RADAU_DG1 = 0,
    RADAU_DG2,
    RADAU_DG3,
    DIRECT
};

struct PulseArgs : public argparse::Args
{
    std::string &model = arg("model", "path to JSON spec file of the model (assumed that model is compiled and processed)");
    std::string &parameter_set = kwarg("parameter-set", "which parameter set to use").set_default("default");
    std::vector<std::string> &from_data = kwarg("from-data", "input HDF5 file and optional solution index: <file.h5> [index]").set_default(std::vector<std::string>{}).multi_argument();

    // pulse & boundary options
    std::vector<double> &rest_state = kwarg("rest-state", "override initial asymptotic equilibrium state vector").set_default(std::vector<double>{}).multi_argument();
    bool &rest_from_endpoints = flag("rest-from-endpoints", "initialize equilibrium guess from endpoint average instead of JSON rest_state").set_default(false);
    bool &no_center = flag("no-center", "do not cyclically rotate periodic input profiles to place the tail at tau=0,1").set_default(false);

    // initialization options
    std::optional<PulseInitMethod> &init_method = kwarg("init-method", "initialization method: radau_dg1, radau_dg2, radau_dg3, direct (defaults to radau_dg2 without --from-data, direct with --from-data)");
    std::optional<double> &time_ode = kwarg("time-ode", "time duration for local ODE stimulus when initializing with radau_dg*");
    double &stim_time = kwarg("stim-time", "time at which stimulation is applied to variable 0 (inf = 0.1 * time-ode)").set_default(std::numeric_limits<double>::infinity());
    double &stim_dur = kwarg("stim-dur", "duration for which stimulation is applied to variable 0").set_default(2.0);
    double &stim_amp = kwarg("stim-amp", "amplitude of stimulation applied to variable 0").set_default(0.4);
    size_t &init_num_space = kwarg("init-num-space", "number of grid points for local ODE stimulus integration").set_default(600);
    size_t &init_ncol = kwarg("init-ncol", "spatial GL collocation stages for radau_dg* initialization").set_default(8);
    double &init_geps = kwarg("init-geps", "spatial adaptive mesh error tolerance for radau_dg* initialization").set_default(1e-7);
    double &init_steady_tol = kwarg("init-steady-tol", "steady traveling wave convergence tolerance for radau_dg* initialization").set_default(1e-6);
    double &init_rtol = kwarg("init-rtol", "temporal relative tolerance for radau_dg* initialization").set_default(1e-3);
    double &init_atol = kwarg("init-atol", "temporal absolute tolerance for radau_dg* initialization").set_default(1e-6);
    size_t &init_min_nodes = kwarg("init-min-nodes", "minimum spatial mesh nodes during AMR for radau_dg* initialization").set_default(20);
    size_t &init_max_nodes = kwarg("init-max-nodes", "maximum spatial mesh nodes during AMR for radau_dg* initialization").set_default(150);
    bool &init_no_adapt = flag("init-no-adapt", "disable spatial adaptive mesh refinement for radau_dg* initialization").set_default(false);
    int &init_max_steps = kwarg("init-max-steps", "maximum number of accepted Radau steps for radau_dg* initialization").set_default(2000);
    double &init_max_time = kwarg("init-max-time", "maximum simulation time cap for radau_dg* initialization (0=auto)").set_default(0.0);
    double &init_speed = kwarg("init-speed", "initial wave speed estimate for radau_dg* initialization (0=auto)").set_default(0.0);
    bool &init_refine_rest_state = flag("init-refine-rest-state", "refine the rest state with root-finding before local ODE stimulus").set_default(false);
    std::optional<double> &init_domain_length = kwarg("init-domain-length", "override domain length L during radau_dg* initialization");

    std::optional<double> &eps = kwarg("eps", "target endpoint distance ||y(0)-yhat|| = ||y(1)-yhat|| = eps (Free-L mode)");
    std::optional<double> &eps0 = kwarg("eps0", "target left endpoint distance ||y(0)-yhat|| (Free-L mode)");
    std::optional<double> &eps1 = kwarg("eps1", "target right endpoint distance ||y(1)-yhat|| (Free-L mode)");
    bool &fixed_length = flag("fixed-length", "use fixed-L projection BVP with integral phase condition instead of Free-L").set_default(false);
    bool &solve_only = flag("solve-only", "refine the initial traveling pulse without performing continuation").set_default(false);
    bool &plot = flag("plot", "plot the refined traveling pulse when --solve-only is set").set_default(false);
    bool &plot_dense = flag("plot-dense", "plot dense collocation output when --plot is set").set_default(false);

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
    std::optional<int> &ncol = kwarg("ncol", "number of spatial collocation points (auto-inferred from HDF5 if omitted)");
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

#endif
