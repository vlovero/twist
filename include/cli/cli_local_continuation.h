#pragma once

#include "cli/cli_common.h"
#include <optional>
#include <string>
#include <vector>

struct LocalContinuationArgs : public argparse::Args
{
    std::string &target = arg("target", "path to model JSON spec file, or an existing local-continuation .h5 archive");

    // Model & parameter selection
    std::string &parameter_set = kwarg("parameter-set", "which parameter set to use").set_default("default");
    std::string &parameter = kwarg("p,parameter", "continuation parameter name").set_default("");
    std::vector<std::string> &param_overrides = kwarg("set", "override model parameter values as name=value").set_default(std::vector<std::string>{}).multi_argument();
    std::vector<double> &init_state = kwarg("init-state", "override initial state vector for equilibrium or simulation startup").set_default(std::vector<double>{}).multi_argument();

    // Coordinate mode (pure local ODE by default; opt-in traveling-wave frame)
    bool &twave_coords = flag("twave-coords", "use traveling-wave reduction (requires --wave-speed; assumes wave speed c is non-zero)").set_default(false);
    std::optional<double> &wave_speed = kwarg("wave-speed", "wave speed for --twave-coords reduction (and optional reference value)");

    // Startup & branch-following options
    std::vector<std::string> &from_data = kwarg("from-data", "restart/switch from local-continuation .h5 file [branch:index]").set_default(std::vector<std::string>{}).multi_argument();
    bool &limit_cycle = flag("limit-cycle", "continue limit cycles (from --from-sim, --from-data, or --follow-hopf)").set_default(false);
    bool &from_sim = flag("from-sim", "integrate ODE forward to converge onto a stable limit cycle before continuing").set_default(false);
    double &sim_time = kwarg("sim-time", "sampling duration after transient when --from-sim is used").set_default(100.0);
    double &transient_time = kwarg("transient-time", "transient integration burn-in before sampling in --from-sim").set_default(200.0);

    bool &follow_hopf = flag("follow-hopf", "automatically branch-switch to limit cycles at detected Hopf bifurcations").set_default(false);
    bool &follow_pd = flag("follow-pd", "automatically branch-switch to 2T cycles at detected Period-Doubling bifurcations").set_default(false);
    bool &follow_bp = flag("follow-bp", "automatically branch-switch to secondary branches at Branch Points").set_default(false);
    bool &auto_follow = flag("auto", "automatically follow all detected branches (Hopf, PD, BP)").set_default(false);
    int &max_depth = kwarg("max-depth", "maximum branching depth for PD cascades and BP trees").set_default(2);

    // Direction & pseudo-arclength parameters
    bool &forward = flag("f,forward", "perform continuation in forward direction (default runs both unless -f/-b is given)").set_default(false);
    bool &backward = flag("b,backward", "perform continuation in backward direction (default runs both unless -f/-b is given)").set_default(false);
    double &ds = kwarg("ds", "initial arclength step size").set_default(0.05);
    double &dsmin = kwarg("dsmin", "minimum arclength step size").set_default(1e-7);
    double &dsmax = kwarg("dsmax", "maximum arclength step size").set_default(0.2);
    std::optional<double> &parmin = kwarg("parmin", "minimum continuation parameter bound");
    std::optional<double> &parmax = kwarg("parmax", "maximum continuation parameter bound");
    int &max_steps = kwarg("max-steps", "maximum number of continuation steps per direction").set_default(2000);
    double &newton_tol = kwarg("newton-tol", "Newton residual tolerance (0 chooses precision default)").set_default(0.0);
    int &max_newton_iter = kwarg("max-newton-iter", "maximum Newton iterations per step").set_default(25);
    bool &no_refine_init = flag("no-refine-init", "do not refine initial state to exact equilibrium before continuing").set_default(false);

    // Limit-cycle GL collocation & Floquet parameters
    int &ncol = kwarg("ncol", "number of Gauss-Legendre collocation stages per interval (1..16)").set_default(4);
    int &nnodes = kwarg("nnodes", "initial number of mesh intervals + 1 for limit cycles").set_default(25);
    int &min_nodes = kwarg("min-nodes", "minimum adaptive mesh nodes").set_default(15);
    int &max_nodes = kwarg("max-nodes", "maximum adaptive mesh nodes").set_default(200);
    double &geps = kwarg("geps", "global adaptive mesh error tolerance").set_default(1e-9);
    bool &no_adapt = flag("no-adapt", "disable adaptive mesh refinement during limit-cycle continuation").set_default(false);
    double &hopf_amp = kwarg("hopf-amp", "initial oscillation amplitude for Hopf/PD branch switching").set_default(1e-2);
    double &max_period = kwarg("max-period", "stop limit-cycle continuation if period exceeds this limit").set_default(1e4);
    double &min_period = kwarg("min-period", "stop limit-cycle continuation if period falls below this limit").set_default(1e-8);
    bool &no_floquet = flag("no-floquet", "disable Floquet multiplier computation during limit-cycle continuation").set_default(false);

    // Output, inspection, and visualization
    std::string &tag = kwarg("t,tag", "tag appended to output HDF5 filename").set_default("latest");
    std::string &prefix = kwarg("prefix", "output directory prefix").set_default(".cache/local_continuation");
    std::optional<std::string> &output = kwarg("o,output", "explicit output .h5 file path (overrides --prefix/--tag naming)");
    bool &info = flag("info", "print summary of a local-continuation .h5 archive").set_default(false);
    bool &plot = flag("plot", "open interactive local-continuation bifurcation visualizer").set_default(false);
    std::optional<std::string> &save_fig = kwarg("save", "save bifurcation summary figure to image path (headless)");
    bool &verbose = flag("v,verbose", "print per-step continuation diagnostics").set_default(false);
    bool &quiet = flag("q,quiet", "suppress progress output").set_default(false);

    int run() override;
    void welcome() override;
};
