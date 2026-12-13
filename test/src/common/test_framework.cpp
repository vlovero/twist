#include "test_framework.h"
#include "H5Cpp.h"
#include "cli/colors.h"
#include "test_process.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>

#ifdef _WIN32
#include <process.h>
#define TWIST_GETPID() _getpid()
#else
#include <unistd.h>
#define TWIST_GETPID() getpid()
#endif

namespace TWIST::Tests
{
    namespace
    {
        /**
         * @brief Return true if a suite name matches the user's --suite filter list.
         * @param suite_name Suite name to test.
         * @param opts Active run options.
         */
        bool suite_matches(const char *suite_name, const RunOptions &opts)
        {
            if (opts.suites.empty()) {
                return true;
            }
            for (const std::string &requested : opts.suites) {
                if (requested == suite_name) {
                    return true;
                }
            }
            return false;
        }

        /**
         * @brief Return true if a test's full "suite/case" name matches the substring filter.
         * @param full_name Combined "suite/case" identifier.
         * @param opts Active run options.
         */
        bool case_matches(const std::string &full_name, const RunOptions &opts)
        {
            if (opts.filter.empty()) {
                return true;
            }
            return full_name.find(opts.filter) != std::string::npos;
        }

        /**
         * @brief Print captured output lines indented beneath a failed test line.
         * @param text Captured stdout/stderr buffer.
         */
        void print_indented_block(const std::string &text)
        {
            if (text.empty()) {
                return;
            }
            size_t start = 0;
            while (start < text.size()) {
                size_t end = text.find('\n', start);
                if (end == std::string::npos) {
                    end = text.size();
                }
                std::string line = text.substr(start, end - start);
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                fmt::println("    {}", line);
                start = end + 1;
            }
        }
    } // namespace

    TestContext::TestContext(const std::string &twist_bin, const bool verbose) : m_twist_bin(twist_bin), m_verbose(verbose)
    {
        m_temp_root = std::filesystem::temp_directory_path() / fmt::format("twist_test_suite_{}", (long long)TWIST_GETPID());
        std::error_code ec;
        std::filesystem::remove_all(m_temp_root, ec);
        std::filesystem::create_directories(m_temp_root, ec);
    }

    TestContext::~TestContext()
    {
        std::error_code ec;
        // Remove tracked paths in reverse registration order
        for (auto it = m_tracked_paths.rbegin(); it != m_tracked_paths.rend(); ++it) {
            std::filesystem::remove_all(*it, ec);
        }
        std::filesystem::remove_all(m_temp_root, ec);
    }

    std::filesystem::path TestContext::makeTempSubdir(const std::string &name)
    {
        std::filesystem::path dir = m_temp_root / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        return dir;
    }

    void TestContext::trackPath(const std::filesystem::path &path)
    {
        m_tracked_paths.push_back(path);
    }

    bool TestContext::expect(const bool cond, const std::string &message)
    {
        if (!cond) {
            m_soft_failures.push_back(message);
        }
        return cond;
    }

    void TestContext::clearSoftFailures()
    {
        m_soft_failures.clear();
    }

    void TestRunner::listTests(const std::vector<TestSuite> &suites, const RunOptions &opts)
    {
        size_t total_cases = 0;
        for (const TestSuite &suite : suites) {
            if (!suite_matches(suite.name, opts)) {
                continue;
            }
            bool printed_header = false;
            for (const TestCase &tc : suite.cases) {
                const std::string full_name = fmt::format("{}/{}", suite.name, tc.name);
                if (!case_matches(full_name, opts)) {
                    continue;
                }
                if (!printed_header) {
                    fmt::println(COLOR_CYAN "{}" COLOR_RESET " - {}", suite.name, suite.description);
                    printed_header = true;
                }
                fmt::println("  {}", full_name);
                total_cases++;
            }
        }
        fmt::println("\nTotal matching tests: {}", total_cases);
    }

    RunSummary TestRunner::run(const std::vector<TestSuite> &suites, TestContext &ctx, const RunOptions &opts)
    {
        RunSummary summary;
        const auto run_start = std::chrono::steady_clock::now();
        const std::filesystem::path capture_file = ctx.tempRoot() / "__capture.log";
        bool stop_early = false;

        for (const TestSuite &suite : suites) {
            if (stop_early) {
                break;
            }
            if (!suite_matches(suite.name, opts)) {
                continue;
            }

            // Collect matching test cases for this suite before running setup/teardown
            std::vector<const TestCase *> selected;
            for (const TestCase &tc : suite.cases) {
                const std::string full_name = fmt::format("{}/{}", suite.name, tc.name);
                if (case_matches(full_name, opts)) {
                    selected.push_back(&tc);
                }
            }
            if (selected.empty()) {
                continue;
            }

            fmt::println(COLOR_CYAN "\n=== {} ===" COLOR_RESET, suite.name);
            fflush(stdout);

            // Execute optional suite setup hook
            bool setup_ok = true;
            std::string setup_err;
            if (suite.setup != nullptr) {
                ScopedOutputCapture cap(!opts.verbose, capture_file);
                try {
                    suite.setup(ctx);
                }
                catch (const std::exception &e) {
                    setup_ok = false;
                    setup_err = e.what();
                }
                catch (...) {
                    setup_ok = false;
                    setup_err = "unknown exception during suite setup";
                }
                const std::string &setup_log = cap.release();
                if (!setup_ok) {
                    fmt::println(COLOR_RED "Suite setup failed: {}" COLOR_RESET, setup_err);
                    print_indented_block(setup_log);
                }
            }

            // Execute each selected test case in the suite
            for (const TestCase *tc : selected) {
                const std::string full_name = fmt::format("{}/{}", suite.name, tc->name);
                fmt::print("Testing: {} ", full_name);
                fflush(stdout);

                if (!setup_ok) {
                    summary.failed++;
                    fmt::println(COLOR_RED "[FAILED]" COLOR_RESET " (suite setup failed)");
                    if (opts.fail_fast) {
                        stop_early = true;
                        break;
                    }
                    continue;
                }

                if (tc->requires_twist_bin && ctx.twistBin().empty()) {
                    summary.skipped++;
                    fmt::println(COLOR_YELLOW "[SKIPPED]" COLOR_RESET " (twist binary not found)");
                    continue;
                }

                ctx.clearSoftFailures();
                TestStatus status = TestStatus::passed;
                std::string detail;
                const auto tc_start = std::chrono::steady_clock::now();

                std::string captured_output;
                {
                    ScopedOutputCapture cap(!opts.verbose, capture_file);
                    if (opts.verbose) {
                        fmt::println("");
                    }
                    try {
                        tc->fn(ctx);
                        if (!ctx.softFailures().empty()) {
                            status = TestStatus::failed;
                        }
                    }
                    catch (const TestSkip &e) {
                        status = TestStatus::skipped;
                        detail = e.what();
                    }
                    catch (const TestFailure &e) {
                        status = TestStatus::failed;
                        detail = e.what();
                    }
                    catch (const H5::Exception &e) {
                        status = TestStatus::failed;
                        detail = fmt::format("HDF5 Error ({}): {}", e.getFuncName(), e.getDetailMsg());
                    }
                    catch (const std::exception &e) {
                        status = TestStatus::failed;
                        detail = e.what();
                    }
                    catch (...) {
                        status = TestStatus::failed;
                        detail = "unknown exception";
                    }
                    captured_output = cap.release();
                }

                const auto tc_end = std::chrono::steady_clock::now();
                const double tc_sec = std::chrono::duration<double>(tc_end - tc_start).count();

                if (opts.verbose) {
                    fmt::print("Result: {} ", full_name);
                }

                switch (status) {
                case TestStatus::passed:
                    summary.passed++;
                    fmt::println(COLOR_GREEN "[PASSED]" COLOR_RESET " ({:.2f}s)", tc_sec);
                    break;
                case TestStatus::skipped:
                    summary.skipped++;
                    if (detail.empty()) {
                        fmt::println(COLOR_YELLOW "[SKIPPED]" COLOR_RESET);
                    }
                    else {
                        fmt::println(COLOR_YELLOW "[SKIPPED]" COLOR_RESET " ({})", detail);
                    }
                    break;
                case TestStatus::failed:
                    summary.failed++;
                    fmt::println(COLOR_RED "[FAILED]" COLOR_RESET " ({:.2f}s)", tc_sec);
                    if (!detail.empty()) {
                        fmt::println(COLOR_RED "  Error: {}" COLOR_RESET, detail);
                    }
                    for (const std::string &msg : ctx.softFailures()) {
                        fmt::println(COLOR_RED "  FAIL: {}" COLOR_RESET, msg);
                    }
                    if (!opts.verbose && !captured_output.empty()) {
                        fmt::println("  Captured output:");
                        print_indented_block(captured_output);
                    }
                    if (opts.fail_fast) {
                        stop_early = true;
                    }
                    break;
                }
                fflush(stdout);

                if (stop_early) {
                    break;
                }
            }

            // Always run optional suite teardown hook even if tests failed
            if (suite.teardown != nullptr) {
                ScopedOutputCapture cap(!opts.verbose, capture_file);
                try {
                    suite.teardown(ctx);
                }
                catch (...) {
                }
                (void)cap.release();
            }
        }

        const auto run_end = std::chrono::steady_clock::now();
        summary.elapsed_seconds = std::chrono::duration<double>(run_end - run_start).count();

        const char *summary_color = (summary.failed > 0) ? COLOR_RED : COLOR_GREEN;
        fmt::println("\n{}Summary: {} passed, {} failed, {} skipped ({:.2f}s)" COLOR_RESET, summary_color, summary.passed, summary.failed, summary.skipped, summary.elapsed_seconds);

        return summary;
    }
} // namespace TWIST::Tests
