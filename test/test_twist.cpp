#include "argparse/argparse.hpp"
#include "shared.h"
#include "suites.h"
#include "test_framework.h"
#include "test_process.h"

#include <string>
#include <vector>

namespace
{
    /**
     * @brief Command-line options for the unified twist test driver.
     */
    struct TestTwistArgs : public argparse::Args
    {
        std::string &twist = arg("twist", "path to the twist executable (auto-detected if omitted)").set_default("");
        std::vector<std::string> &suites = kwarg("s,suite", "run only the named test suite(s)").set_default(std::vector<std::string>{}).multi_argument();
        std::string &filter = kwarg("f,filter", "run only tests whose suite/name contains this substring").set_default("");
        bool &list = flag("l,list", "list all available test suites and test cases").set_default(false);
        bool &verbose = flag("v,verbose", "show full diagnostic output for all tests").set_default(false);
        bool &fail_fast = flag("fail-fast", "stop immediately after the first failing test").set_default(false);

        int run() override
        {
            const char *argv0 = (get_program_raw_argv() != nullptr) ? get_program_raw_argv()[0] : nullptr;
            (void)TWIST::Tests::ensure_repo_root_cwd(argv0);

            const std::string twist_bin = TWIST::Tests::find_twist_binary(twist, argv0);

            // Collect all compiled test suites from the _twist_tests library
            std::vector<TWIST::Tests::TestSuite> all_suites;
            all_suites.push_back(TWIST::Tests::make_cli_suite());
            all_suites.push_back(TWIST::Tests::make_h5_branches_suite());
            all_suites.push_back(TWIST::Tests::make_colmat_suite());
            all_suites.push_back(TWIST::Tests::make_krylov_suite());
            all_suites.push_back(TWIST::Tests::make_spacetime_dg_suite());
            all_suites.push_back(TWIST::Tests::make_spacetime_solvers_suite());
            all_suites.push_back(TWIST::Tests::make_radau_ivp_init_suite());
            all_suites.push_back(TWIST::Tests::make_radau_dg_sim_suite());
            all_suites.push_back(TWIST::Tests::make_standing_wave_suite());
            all_suites.push_back(TWIST::Tests::make_bp_pd_suite());
            all_suites.push_back(TWIST::Tests::make_bifcont_2p_suite());
#ifdef TWIST_INCLUDE_LOCAL_CONTINUATION
            all_suites.push_back(TWIST::Tests::make_local_cont_suite());
#endif
#ifdef TWIST_INCLUDE_TRAVELING_PULSE
            all_suites.push_back(TWIST::Tests::make_pulse_suite());
#endif
#ifdef TWIST_WITH_GUI
            all_suites.push_back(TWIST::Tests::make_gui_core_suite());
#endif

            TWIST::Tests::RunOptions opts;
            opts.suites = suites;
            opts.filter = filter;
            opts.verbose = verbose;
            opts.fail_fast = fail_fast;
            opts.list_only = list;

            if (opts.list_only) {
                TWIST::Tests::TestRunner::listTests(all_suites, opts);
                return 0;
            }

            TWIST::Tests::TestContext ctx(twist_bin, opts.verbose);
            const TWIST::Tests::RunSummary summary = TWIST::Tests::TestRunner::run(all_suites, ctx, opts);
            return (summary.failed == 0) ? 0 : 1;
        }
    };
} // namespace

int main(int argc, char **argv)
{
    set_program_args(argc, argv);
    auto args = argparse::parse<TestTwistArgs>(argc, argv, true);
    return args.run();
}
