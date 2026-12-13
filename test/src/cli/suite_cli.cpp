#include "libloader.h"
#include "suites.h"
#include "test_models.h"
#include "test_process.h"

#include <filesystem>
#include <string>

namespace TWIST::Tests
{
    namespace
    {
        struct CliSuiteState
        {
            std::filesystem::path temp_json_path;
            std::string lib_path;
            std::string src_path;
            std::string init_path;
            std::string cont_path;
            bool build_ok = false;
            bool init_ok = false;
            bool cont_ok = false;
        };

        CliSuiteState g_cli_state;

        void cli_setup(TestContext &ctx)
        {
            g_cli_state = CliSuiteState{};
            g_cli_state.temp_json_path = ctx.tempRoot() / "__twist_test_model_fhn.json";
            g_cli_state.lib_path = fmt::format(".cache/models/lib/__twist_test_model_fhn{}", TWIST_LIB_EXT);
            g_cli_state.src_path = ".cache/models/src/__twist_test_model_fhn.cpp";
            g_cli_state.init_path = ".cache/models/init_data/__twist_test_model_fhn-default.h5";
            g_cli_state.cont_path = ".cache/continuation_data/__twist_test_model_fhn-default-sps-latest.h5";

            // Remove any stale artifacts before running the pipeline
            std::error_code ec;
            std::filesystem::remove(g_cli_state.lib_path, ec);
            std::filesystem::remove(g_cli_state.src_path, ec);
            std::filesystem::remove(g_cli_state.init_path, ec);
            std::filesystem::remove(g_cli_state.cont_path, ec);

            TWIST_TEST_CHECK_MSG(write_text_file(g_cli_state.temp_json_path.string(), std::string(Models::FHN_CLI_JSON)), "Failed to write temporary FHN model spec");
        }

        void cli_teardown(TestContext &)
        {
            std::error_code ec;
            std::filesystem::remove(g_cli_state.temp_json_path, ec);
            std::filesystem::remove(g_cli_state.lib_path, ec);
            std::filesystem::remove(g_cli_state.src_path, ec);
            std::filesystem::remove(g_cli_state.init_path, ec);
            std::filesystem::remove(g_cli_state.cont_path, ec);
        }

        void test_cli_build(TestContext &ctx)
        {
            std::string output;
            const std::string cmd = fmt::format("{} build {} 2>&1", ctx.twistBin(), g_cli_state.temp_json_path.string());
            const int rc = run_command_capture(cmd, output);
            if (rc != 0) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist build exited with code {}", rc));
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(g_cli_state.lib_path), "Compiled FHN test library not created");
            g_cli_state.build_ok = true;
        }

        void test_cli_initialize(TestContext &ctx)
        {
            if (!g_cli_state.build_ok) {
                TWIST_TEST_SKIP("build step did not succeed");
            }
            std::string output;
            const std::string cmd = fmt::format("{} initialize {} --time-ode 500 --time-pde 4000 2>&1", ctx.twistBin(), g_cli_state.temp_json_path.string());
            const int rc = run_command_capture(cmd, output);
            if (rc != 0) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist initialize exited with code {}", rc));
            g_cli_state.init_ok = true;
        }

        void test_cli_solve(TestContext &ctx)
        {
            if (!g_cli_state.init_ok) {
                TWIST_TEST_SKIP("initialize step did not succeed");
            }
            std::string output;
            const std::string cmd = fmt::format("{} solve {} --solve-init 2>&1", ctx.twistBin(), g_cli_state.temp_json_path.string());
            const int rc = run_command_capture(cmd, output);
            if (rc != 0 || output.find("failed") != std::string::npos) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist solve exited with code {}", rc));
            TWIST_TEST_CHECK_MSG(output.find("failed") == std::string::npos, "twist solve reported failure in output");
        }

        void test_cli_continuation(TestContext &ctx)
        {
            if (!g_cli_state.init_ok) {
                TWIST_TEST_SKIP("initialize step did not succeed");
            }
            std::string output;
            const std::string cmd = fmt::format("{} continuation {} --solve-min-nodes 20 -b -p sps --parmin 0 --parmax 1 --ds 1e-2 --dsmax 0.1 --dsmin 1e-6 2>&1", ctx.twistBin(), g_cli_state.temp_json_path.string());
            const int rc = run_command_capture(cmd, output);
            if (rc != 0) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist continuation exited with code {}", rc));
            TWIST_TEST_CHECK_MSG(std::filesystem::exists(g_cli_state.cont_path), "Continuation HDF5 archive was not created");
            g_cli_state.cont_ok = true;
        }

        void test_cli_postprocess_spectra(TestContext &ctx)
        {
            if (!g_cli_state.cont_ok) {
                TWIST_TEST_SKIP("continuation step did not succeed");
            }
            std::string output;
            const std::string cmd = fmt::format("{} postprocess {} -s 2>&1", ctx.twistBin(), g_cli_state.cont_path);
            const int rc = run_command_capture(cmd, output);
            if (rc != 0) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist postprocess -s exited with code {}", rc));
        }

        void test_cli_postprocess_bifurcations(TestContext &ctx)
        {
            if (!g_cli_state.cont_ok) {
                TWIST_TEST_SKIP("continuation step did not succeed");
            }
            std::string output;
            const std::string cmd = fmt::format("{} postprocess {} -b -w saddle hopf 2>&1", ctx.twistBin(), g_cli_state.cont_path);
            const int rc = run_command_capture(cmd, output);
            if (rc != 0) {
                fmt::println("Command output:\n{}", output);
            }
            TWIST_TEST_CHECK_MSG(rc == 0, fmt::format("twist postprocess -b exited with code {}", rc));
        }
    } // namespace

    TestSuite make_cli_suite()
    {
        return TestSuite{
            "cli",
            "End-to-end twist CLI workflow (build, initialize, solve, continuation, postprocess)",
            {
            { "build", test_cli_build, true },
            { "initialize", test_cli_initialize, true },
            { "solve", test_cli_solve, true },
            { "continuation", test_cli_continuation, true },
            { "postprocess_spectra", test_cli_postprocess_spectra, true },
            { "postprocess_bifurcations", test_cli_postprocess_bifurcations, true },
            },
            cli_setup,
            cli_teardown,
        };
    }
} // namespace TWIST::Tests
