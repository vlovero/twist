#pragma once

#include "argparse/argparse.hpp"

#include "cli/cli_build.h"
#include "cli/cli_continuation.h"
#include "cli/cli_hopf.h"
#include "cli/cli_import.h"
#include "cli/cli_info.h"
#ifdef TWIST_INCLUDE_LOCAL_CONTINUATION
#include "cli/cli_local_continuation.h"
#endif
#include "cli/cli_postprocess.h"
#include "cli/cli_preprocess.h"
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
#include "cli/cli_initialize_pulse.h"
#include "cli/cli_pulse.h"
#endif
#include "cli/cli_simulate.h"
#include "cli/cli_solve.h"
#include "cli/cli_tools.h"
#include "cli/cli_two_param.h"
#include "cli/cli_visualize.h"
#ifdef TWIST_WITH_GUI
#include "cli/cli_gui.h"
#endif

#ifndef TWIST_VERSION_MAJOR
#define TWIST_VERSION_MAJOR 0
#endif
#ifndef TWIST_VERSION_MINOR
#define TWIST_VERSION_MINOR 4
#endif
#ifndef TWIST_VERSION_PATCH
#define TWIST_VERSION_PATCH 1
#endif

struct TWISTArgs : public argparse::Args
{
    bool &print_version = flag("v,version", "show version").set_default(false);

    BuildArgs &build_args = subcommand("build");
    PreprocessArgs &initialize_args = subcommand("initialize");
    SolveArgs &solve_args = subcommand("solve");
    ContinuationArgs &continuation_args = subcommand("continuation");
    HopfArgs &hopf_args = subcommand("hopf");
    TwoParamArgs &two_param_args = subcommand("two-param");
    PostprocessArgs &postprocess_args = subcommand("postprocess");
    VisualizeArgs &visualize_args = subcommand("visualize");
    InfoArgs &info_args = subcommand("info");
    ToolsArgs &tools_args = subcommand("tools");
    ImportArgs &import_args = subcommand("import");
    SimulateArgs &simulate_args = subcommand("simulate");
#ifdef TWIST_INCLUDE_LOCAL_CONTINUATION
    LocalContinuationArgs &local_continuation_args = subcommand("local-continuation");
#endif
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
    InitializePulseArgs &initialize_pulse_args = subcommand("initialize-pulse");
    PulseArgs &pulse_args = subcommand("pulse");
#endif
#ifdef TWIST_WITH_GUI
    GuiArgs &gui_args = subcommand("gui");
#endif

    int run() override
    {
        if (print_version) {
            fmt::println("TWIST {}.{}.{}", TWIST_VERSION_MAJOR, TWIST_VERSION_MINOR, TWIST_VERSION_PATCH);
        }
        return 0;
    }

    void welcome() override
    {
        fmt::println("TWIST: A tool for the computation and analysis of dispersion curves in reaction-diffusion systems");
    }
};