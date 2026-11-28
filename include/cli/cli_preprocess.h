#pragma once

#include "cli/cli_common.h"
#include <optional>

struct PreprocessArgs : public argparse::Args
{
    std::string &file = arg("file", "path to JSON spec file of the model (it's assumed the model is already compiled)");
    std::string &parameter_set = kwarg("p,parameter-set", "which parameter set to be used").set_default("default");
    double &tf_ode = kwarg("time-ode", "time duration for local dynamics simulation");
    std::optional<double> &tf_pde = kwarg("time-pde", "time duration for PDE simulation (required for DIRK/IIF2; optional max-time cap for RADAU_DG*)");
    double &stim_time = kwarg("stim-time", "time which stimulation is applied to variable 0").set_default(std::numeric_limits<double>::infinity());
    double &stim_dur = kwarg("stim-dur", "duration which stimulation is applied to variable 0").set_default(2.0);
    double &stim_amp = kwarg("stim-amp", "amplitude if stimulation applied to variable 0").set_default(0.4);
    size_t &Nx = kwarg("num-space", "number of points in spatial discretization").set_default(600);
    PreprocessingMethods &method = kwarg("m,method", "method").set_default(PreprocessingMethods::RADAU_DG2);
    bool &display_start_and_end = flag("d,display-start-and-end", "show the solutions before and after performing the preprocessing").set_default(false);
    bool &refine_rest_state = flag("r,refine-rest-state", "Refine the supplied rest state using root-finding.").set_default(false);
    bool &stop_at_ode = flag("o,stop-at-ode", "Stop the preprocessing after the local dynamics have been intergrated.").set_default(false);

    // Radau-DG co-moving IVP options
    size_t &ncol = kwarg("ncol", "spatial GL collocation stages for RADAU_DG*").set_default(8);
    double &geps = kwarg("geps", "spatial adaptive mesh error tolerance for RADAU_DG*").set_default(1e-7);
    double &steady_tol = kwarg("steady-tol", "steady traveling wave convergence tolerance for RADAU_DG*").set_default(1e-6);
    double &rtol = kwarg("rtol", "temporal relative tolerance for RADAU_DG*").set_default(1e-3);
    double &atol = kwarg("atol", "temporal absolute tolerance for RADAU_DG*").set_default(1e-6);
    size_t &min_nodes = kwarg("min-nodes", "minimum spatial mesh nodes during AMR for RADAU_DG*").set_default(20);
    size_t &max_nodes = kwarg("max-nodes", "maximum spatial mesh nodes during AMR for RADAU_DG*").set_default(150);
    bool &no_adapt = flag("no-adapt", "disable spatial adaptive mesh refinement for RADAU_DG*").set_default(false);
    bool &center_wave = flag("c,center-wave", "center the wave so first- and second-half spatial averages match for RADAU_DG*").set_default(false);
    int &max_steps = kwarg("max-steps", "maximum number of accepted Radau steps for RADAU_DG*").set_default(2000);
    double &max_time = kwarg("max-time", "maximum simulation time cap for RADAU_DG* (0=auto)").set_default(0.0);
    double &init_speed = kwarg("init-speed", "initial wave speed estimate for RADAU_DG* (0=auto)").set_default(0.0);
    std::optional<int> &nthreads = kwarg("nthreads", "number of OpenMP threads for RADAU_DG*");
    bool &verbose = flag("v,verbose", "print per-step diagnostics for RADAU_DG*").set_default(false);
    bool &quiet = flag("q,quiet", "suppress progress output for RADAU_DG*").set_default(false);

    int run() override;
    void welcome() override;
};