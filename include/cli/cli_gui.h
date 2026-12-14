#pragma once

#include "cli/cli_common.h"
#include <string>
#include <vector>

#ifdef TWIST_WITH_GUI

/// @brief CLI launcher subcommand (`twist gui [files...]`) that invokes the sibling `twist-gui` executable.
struct GuiArgs : public argparse::Args
{
    std::vector<std::string> &files = arg("file", "optional HDF5 continuation archive(s) or model JSON spec(s) to open").multi_argument().set_default(std::vector<std::string>{});

    int run() override;
    void welcome() override;
};

#endif
