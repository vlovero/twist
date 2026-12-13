#pragma once

#include "cli/cli_common.h"
#include "krylov/gmres.h"

/// @brief CLI-facing preconditioner options for modulating wave continuation.
enum class HopfPrecondOption
{
    direct_lagged = 0,
    two_level,
    schur_bdf2,
    schur_be
};

/// @brief CLI-facing per-element Radau stage solver options for modulating wave continuation.
enum class HopfLocalSolverOption
{
    hw = 0,
    bgs,
    hybrid,
    umfpack,
    hybrid_umf
};

struct HopfArgs : public argparse::Args
{
    std::string &model = arg("model", "path to JSON spec file of the model");
    std::vector<std::string> &from_data = kwarg("from-data", "steady continuation HDF5 file and optional Hopf solution index: <file.h5> [index]").set_default(std::vector<std::string>{}).multi_argument();
    std::vector<std::string> &resume = kwarg("resume", "resume an existing Hopf branch: <file.h5> [branch] [index]").set_default(std::vector<std::string>{}).multi_argument();

    std::string &parameter_set = kwarg("parameter-set", "which parameter set to use").set_default("default");
    std::optional<std::string> &parameter = kwarg("p,parameter", "continuation parameter name (auto-inferred from HDF5 pmask if omitted)");
    double &parmin = kwarg("parmin", "minimum continuation parameter value");
    double &parmax = kwarg("parmax", "maximum continuation parameter value");

    double &ds = kwarg("ds", "initial continuation step size").set_default(0.05);
    double &dsmin = kwarg("dsmin", "minimum continuation step size").set_default(1e-6);
    double &dsmax = kwarg("dsmax", "maximum continuation step size").set_default(0.2);
    double &geps = kwarg("geps", "unified space-time global error tolerance").set_default(1e-10);

    std::optional<int> &ncol = kwarg("ncol", "spatial GL collocation stages (auto-inferred from HDF5 if omitted)");
    int &ncol_time = kwarg("ncol-time", "temporal Radau IIA dG stages (2=dG1, 3=dG2, 4=dG3, 5=dG4, 6=dG5)").set_default(3);
    int &nt = kwarg("nt", "initial number of temporal elements").set_default(20);
    int &min_nodes = kwarg("min-nodes", "minimum spatial nodes during adaptation").set_default(20);
    int &max_nodes = kwarg("max-nodes", "maximum spatial nodes during adaptation").set_default(200);
    int &min_nt = kwarg("min-nt", "minimum temporal elements during adaptation").set_default(16);
    int &max_nt = kwarg("max-nt", "maximum temporal elements during adaptation").set_default(200);
    bool &no_adapt = flag("no-adapt", "disable adaptive space-time mesh refinement").set_default(false);
    int &max_steps = kwarg("max-steps", "maximum number of continuation steps").set_default(5000);

    std::optional<int> &nthreads = kwarg("nthreads", "number of OpenMP threads");
    HopfPrecondOption &precond = kwarg("precond", "space-time preconditioner mode").set_default(HopfPrecondOption::direct_lagged);
    TWIST::Krylov::KrylovMethod &outer_solver = kwarg("outer-solver", "outer Krylov solver for bordered system").set_default(TWIST::Krylov::KrylovMethod::GMRES);
    HopfLocalSolverOption &local_solver = kwarg("local-solver", "per-element Radau stage linear solver").set_default(HopfLocalSolverOption::hybrid_umf);
    int &gmres_dim = kwarg("gmres-dim", "outer Krylov subspace / restart dimension").set_default(100);
    std::optional<int> &windows = kwarg("windows", "number of multiple-shooting windows (auto-selected if omitted)");
    int &direct_lag = kwarg("direct-lag", "max solves before refreshing direct_lagged preconditioner").set_default(16);
    int &recycle_k = kwarg("recycle-k", "recycled Krylov subspace size for lgmres/gcrodr").set_default(6);
    bool &verbose = flag("v,verbose", "print Newton/GMRES/adaptation diagnostics").set_default(false);

    std::string &tag = kwarg("t,tag", "tag for output file").set_default("latest");
    std::string &prefix = kwarg("prefix", "output directory prefix").set_default(".cache/continuation_data");
    std::optional<std::string> &branch_name_opt = kwarg("branch-name", "explicit name for the new modulating wave branch");

    int run() override;
    void welcome() override;
};
