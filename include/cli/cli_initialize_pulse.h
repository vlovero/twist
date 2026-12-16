#pragma once

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/cli_common.h"
#include "pulse/pulse_collocator.h"
#include <limits>
#include <optional>
#include <string>
#include <vector>

enum class PulseInitMethod
{
    RADAU_DG1 = 0,
    RADAU_DG2,
    RADAU_DG3,
    RADAU_DG4,
    RADAU_DG5,
    RADAU_DG6,
    RADAU_DG7,
    RADAU_DG8,
    RADAU_DG9,
    DIRECT
};

struct InitializePulseArgs : public argparse::Args
{
    std::string &model = arg("model", "path to JSON spec file of the model (assumed that model is compiled)");
    std::string &parameter_set = kwarg("p,parameter-set", "which parameter set to use").set_default("default");
    std::vector<std::string> &from_data = kwarg("from-data", "optional HDF5 file and solution index to initialize from: <file.h5> [index]").set_default(std::vector<std::string>{}).multi_argument();
    std::optional<PulseInitMethod> &method = kwarg("m,method", "initialization method: radau_dg1..radau_dg9, direct (defaults to radau_dg2 without --from-data, direct with --from-data)");

    // local ODE + co-moving Radau-DG IVP options (matching `initialize`)
    std::optional<double> &time_ode = kwarg("time-ode", "time duration for local ODE stimulus when initializing with radau_dg*");
    double &stim_time = kwarg("stim-time", "time at which stimulation is applied to variable 0 (inf = 0.1 * time-ode)").set_default(std::numeric_limits<double>::infinity());
    double &stim_dur = kwarg("stim-dur", "duration for which stimulation is applied to variable 0").set_default(2.0);
    double &stim_amp = kwarg("stim-amp", "amplitude of stimulation applied to variable 0").set_default(0.4);
    size_t &num_space = kwarg("num-space", "number of grid points for local ODE stimulus integration").set_default(600);
    size_t &ncol = kwarg("ncol", "spatial GL collocation stages for radau_dg* IVP integration").set_default(8);
    double &geps = kwarg("geps", "spatial adaptive mesh error tolerance for radau_dg*").set_default(1e-7);
    double &steady_tol = kwarg("steady-tol", "steady traveling wave convergence tolerance for radau_dg*").set_default(1e-6);
    double &rtol = kwarg("rtol", "temporal relative tolerance for radau_dg*").set_default(1e-3);
    double &atol = kwarg("atol", "temporal absolute tolerance for radau_dg*").set_default(1e-6);
    size_t &min_nodes = kwarg("min-nodes", "minimum spatial mesh nodes during AMR for radau_dg*").set_default(20);
    size_t &max_nodes = kwarg("max-nodes", "maximum spatial mesh nodes during AMR for radau_dg*").set_default(150);
    bool &no_adapt = flag("no-adapt", "disable spatial adaptive mesh refinement for radau_dg*").set_default(false);
    int &max_steps = kwarg("max-steps", "maximum number of accepted Radau steps for radau_dg*").set_default(2000);
    double &max_time = kwarg("max-time", "maximum simulation time cap for radau_dg* (0=auto)").set_default(0.0);
    double &init_speed = kwarg("init-speed", "initial wave speed estimate for radau_dg* (0=auto)").set_default(0.0);
    bool &refine_rest_state = flag("r,refine-rest-state", "refine the rest state with root-finding before local ODE stimulus").set_default(false);
    std::optional<double> &domain_length = kwarg("domain-length", "override domain length L during radau_dg* initialization");

    // projection BVP & equilibrium options
    std::optional<int> &pulse_ncol = kwarg("pulse-ncol", "number of spatial collocation points for saved PulseCollocator (default: 10 or HDF5 source)");
    std::vector<double> &rest_state = kwarg("rest-state", "override initial asymptotic equilibrium state vector").set_default(std::vector<double>{}).multi_argument();
    bool &rest_from_endpoints = flag("rest-from-endpoints", "initialize equilibrium guess from endpoint average instead of JSON rest_state").set_default(false);
    bool &no_center = flag("no-center", "do not cyclically rotate periodic input profiles to place the tail at tau=0,1").set_default(false);
    std::optional<double> &eps = kwarg("eps", "target endpoint distance ||y(0)-yhat|| = ||y(1)-yhat|| = eps (Free-L mode)");
    std::optional<double> &eps0 = kwarg("eps0", "target left endpoint distance ||y(0)-yhat|| (Free-L mode)");
    std::optional<double> &eps1 = kwarg("eps1", "target right endpoint distance ||y(1)-yhat|| (Free-L mode)");
    double &eps_rel = kwarg("eps-rel", "target relative endpoint distance ||y-yhat|| / max||y-yhat|| when --eps/--eps0/--eps1 are omitted").set_default(1e-4);
    bool &fixed_length = flag("fixed-length", "use fixed-L projection BVP with integral phase condition instead of Free-L").set_default(false);

    // BVP refinement options
    double &solve_tol = kwarg("solve-tol", "tolerance for traveling pulse BVP refinement").set_default(0.0);
    double &solve_geps = kwarg("solve-geps", "global tolerance for traveling pulse mesh adaptation").set_default(1e-12);
    double &solve_min_damp = kwarg("solve-min-damp", "minimum damping factor for Newton iterations").set_default(std::pow(0.5, 15));
    int &solve_max_iter = kwarg("solve-max-iter", "maximum number of Newton iterations for BVP refinement").set_default(100);
    int &solve_nadapt = kwarg("solve-nadapt", "number of times to adapt the BVP mesh").set_default(2);
    int &solve_min_nodes = kwarg("solve-min-nodes", "minimum number of BVP nodes when adapting the mesh").set_default(2);
    int &solve_max_nodes = kwarg("solve-max-nodes", "maximum number of BVP nodes when adapting the mesh").set_default(-1);
    std::optional<int> &nthreads = kwarg("nthreads", "set the number of OpenMP threads to be used");

    // output & display options
    std::optional<std::string> &output = kwarg("o,output", "output HDF5 path (defaults to .cache/models/pulse_init/<name>-<parameter-set>.h5)");
    bool &plot = flag("plot", "plot the converged initial traveling pulse").set_default(false);
    bool &plot_dense = flag("plot-dense", "plot dense collocation output when --plot is set").set_default(false);
    bool &verbose = flag("v,verbose", "print per-step diagnostics during radau_dg* initialization").set_default(false);
    bool &quiet = flag("q,quiet", "suppress progress output").set_default(false);

    int run() override;
    void welcome() override;
};

#endif
