#pragma once

#include "cli/cli_common.h"
#include <vector>

enum WhichBifPoints : int32_t
{
    all = 0,
    saddle,
    branch,
    periodDoubling,
    hopf,
    standingWave,
    _numBifPoints
};

struct PostprocessArgs : public argparse::Args
{
    std::vector<std::string> &files = arg("file", "continuation data file(s) to do postprocessing on").multi_argument();
    bool &spectrum = flag("s,spectrum", "compute spectrum for given file(s)").set_default(false);
    bool &floquet = flag("f,floquet", "compute Floquet multipliers for Hopf branch(es)").set_default(false);
    std::vector<WhichBifPoints> &which = kwarg("w,which", "which bifurcation points too look for").multi_argument().set_default(std::vector<WhichBifPoints>({ WhichBifPoints::all }));
    bool &bifurcations = flag("b,bifurcations", "Locate bifurcation points for given file(s)").set_default(false);
    bool &get_length = flag("l,length", "compute how many solutions are stored in the given file(s)").set_default(false);
    TWIST::SpectrumStrategy &strategy = kwarg("spectrum-strategy", "Which algorithm to compute the spectrum").set_default(TWIST::SpectrumStrategy::shiftAndInvert);
    bool &use_less_memory = flag("less-memory", "Compute one spectrum or Floquet set at a time instead of many at once (assumes -s/--spectrum or -f/--floquet flag)").set_default(false);
    bool &force = flag("force", "recompute existing spectra or Floquet multipliers without prompting").set_default(false);
    bool &skip_existing = flag("skip-existing", "skip files/branches that already have spectra or Floquet multipliers without prompting").set_default(false);
    std::vector<std::string> &branches = kwarg("branch", "restrict postprocessing to specific branch name(s) in the input file(s)").set_default(std::vector<std::string>{}).multi_argument();

    int run() override;
    void welcome() override;
};
