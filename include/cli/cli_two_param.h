#pragma once

#include "cli/cli_common.h"
#include <optional>
#include <string>
#include <vector>

struct TwoParamArgs : public argparse::Args
{
    std::string &model = arg("model", "path to JSON spec file of the model");
    std::vector<std::string> &from_data = kwarg("from-data", "1-parameter continuation HDF5 file and bifurcation solution index: <file.h5> [branch] [index]").set_default(std::vector<std::string>{}).multi_argument();
    std::vector<std::string> &resume = kwarg("resume", "resume an existing 2-parameter bifurcation branch: <file.h5> [branch] [index]").set_default(std::vector<std::string>{}).multi_argument();

    std::string &parameter_set = kwarg("parameter-set", "which parameter set to use").set_default("default");
    std::string &bif_type = kwarg("type", "codimension-1 bifurcation type (auto, fold, hopf, pd, bp)").set_default("auto");
    std::optional<std::string> &param1 = kwarg("param1", "first continuation parameter name (auto-inferred from HDF5 if omitted)");
    std::optional<std::string> &param2 = kwarg("param2", "second continuation parameter name");

    double &p1min = kwarg("p1min", "minimum value of parameter 1");
    double &p1max = kwarg("p1max", "maximum value of parameter 1");
    double &p2min = kwarg("p2min", "minimum value of parameter 2");
    double &p2max = kwarg("p2max", "maximum value of parameter 2");

    bool &forward = flag("f,forward", "perform continuation in forward direction").set_default(false);
    bool &backward = flag("b,backward", "perform continuation in backward direction").set_default(false);

    double &ds = kwarg("ds", "initial continuation step size").set_default(1e-2);
    double &dsmin = kwarg("dsmin", "minimum continuation step size").set_default(1e-6);
    double &dsmax = kwarg("dsmax", "maximum continuation step size").set_default(1e-1);
    int &max_steps = kwarg("max-steps", "maximum number of continuation steps").set_default(5000);

    double &solve_tol = kwarg("solve-tol", "tolerance for Newton solver (0 = automatic)").set_default(0.0);
    double &solve_geps = kwarg("solve-geps", "global tolerance for traveling wave solution when adapting the mesh").set_default(1e-12);
    double &solve_min_damp = kwarg("solve-min-damp", "minimum damping factor when performing Newton's method").set_default(std::pow(0.5, 15));
    int &solve_max_iter = kwarg("solve-max-iter", "maximum number of newton iterations for solver").set_default(100);
    int &min_nodes = kwarg("min-nodes", "minimum number of nodes required when adapting the mesh").set_default(20);
    int &max_nodes = kwarg("max-nodes", "maximum number of nodes required when adapting the mesh (-1 = unlimited)").set_default(-1);
    bool &no_adapt = flag("no-adapt", "disable adaptive spatial mesh refinement").set_default(false);

    double &gamma = kwarg("gamma", "optional Bloch phase shift gamma for Hopf continuation (0 = co-periodic)").set_default(0.0);
    bool &allow_speed_sign_change = flag("allow-speed-sign-change", "do not stop continuation if wave speed crosses zero").set_default(false);
    bool &no_codim2 = flag("no-codim2", "disable codimension-2 monitoring along the bifurcation curve").set_default(false);

    std::optional<int> &nthreads = kwarg("nthreads", "number of OpenMP threads");
    std::string &tag = kwarg("t,tag", "tag for output file").set_default("latest");
    std::string &prefix = kwarg("prefix", "output directory prefix").set_default(".cache/bifurcation_data");
    std::optional<std::string> &branch_name_opt = kwarg("branch-name", "explicit branch name in the output HDF5 archive");
    bool &verbose = flag("v,verbose", "print per-step Newton diagnostics").set_default(false);
    bool &quiet = flag("q,quiet", "suppress progress output").set_default(false);

    int run() override;
    void welcome() override;
};
