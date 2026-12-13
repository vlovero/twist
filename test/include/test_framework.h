#pragma once

#include "fmt/core.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace TWIST::Tests
{
    /// @brief Outcome status for an individual test case execution.
    enum class TestStatus : int
    {
        passed = 0,
        failed,
        skipped
    };

    /// @brief Exception thrown when a fatal test assertion fails.
    class TestFailure : public std::runtime_error
    {
    public:
        /**
         * @brief Construct a test failure exception with source location.
         * @param message Human-readable failure description.
         * @param file Source file path where the check failed.
         * @param line Source line number where the check failed.
         */
        TestFailure(const std::string &message, const char *file, const int line) : std::runtime_error(fmt::format("{} ({}:{})", message, file, line))
        {
        }
    };

    /// @brief Exception thrown when a test case cannot run due to a missing precondition.
    class TestSkip : public std::runtime_error
    {
    public:
        /**
         * @brief Construct a test skip exception.
         * @param reason Explanation of why the test was skipped.
         */
        explicit TestSkip(const std::string &reason) : std::runtime_error(reason)
        {
        }
    };

    /// @brief Shared runtime context passed into each test case and suite hook.
    class TestContext
    {
        std::string m_twist_bin;
        bool m_verbose = false;
        std::filesystem::path m_temp_root;
        std::vector<std::filesystem::path> m_tracked_paths;
        std::vector<std::string> m_soft_failures;

    public:
        /**
         * @brief Construct a test context for a test run.
         * @param twist_bin Resolved path to the twist executable.
         * @param verbose Whether verbose diagnostic output is enabled.
         */
        TestContext(const std::string &twist_bin, const bool verbose);

        /// @brief Destroy the context and remove all tracked temporary files and directories.
        ~TestContext();

        /// @brief Return the resolved path to the twist executable.
        const std::string &twistBin() const
        {
            return m_twist_bin;
        }

        /// @brief Return whether verbose diagnostic mode is active.
        bool verbose() const
        {
            return m_verbose;
        }

        /// @brief Return the root temporary directory for this test process.
        const std::filesystem::path &tempRoot() const
        {
            return m_temp_root;
        }

        /**
         * @brief Create and return a clean temporary subdirectory under tempRoot().
         * @param name Subdirectory name.
         * @return Full path to the created temporary directory.
         */
        std::filesystem::path makeTempSubdir(const std::string &name);

        /**
         * @brief Track a file or directory for automatic deletion on context teardown.
         * @param path Path to remove when the test context is destroyed.
         */
        void trackPath(const std::filesystem::path &path);

        /**
         * @brief Record a non-fatal assertion failure and continue executing the current test.
         * @param cond Condition expected to be true.
         * @param message Failure message recorded if cond is false.
         * @return True if cond holds, false otherwise.
         */
        bool expect(const bool cond, const std::string &message);

        /// @brief Clear accumulated soft failure messages before starting a new test case.
        void clearSoftFailures();

        /// @brief Return the list of soft failures accumulated during the current test case.
        const std::vector<std::string> &softFailures() const
        {
            return m_soft_failures;
        }
    };

    /// @brief Function pointer signature for an individual test case.
    using TestFunc = void (*)(TestContext &ctx);

    /// @brief Function pointer signature for optional suite setup/teardown hooks.
    using SuiteHook = void (*)(TestContext &ctx);

    /// @brief Descriptor for a single runnable test case inside a suite.
    struct TestCase
    {
        const char *name;
        TestFunc fn;
        bool requires_twist_bin = false;
    };

    /// @brief Logical grouping of related test cases with optional setup/teardown hooks.
    struct TestSuite
    {
        const char *name;
        const char *description;
        std::vector<TestCase> cases;
        SuiteHook setup = nullptr;
        SuiteHook teardown = nullptr;
    };

    /// @brief Command-line execution options for TestRunner.
    struct RunOptions
    {
        std::vector<std::string> suites;
        std::string filter;
        bool verbose = false;
        bool fail_fast = false;
        bool list_only = false;
    };

    /// @brief Aggregate counts and timing returned by TestRunner::run.
    struct RunSummary
    {
        int passed = 0;
        int failed = 0;
        int skipped = 0;
        double elapsed_seconds = 0.0;
    };

    /// @brief Executes registered test suites and prints test_twist-style status output.
    class TestRunner
    {
    public:
        /**
         * @brief Print all available suites and test cases without executing them.
         * @param suites Registered test suites.
         * @param opts Filtering options.
         */
        static void listTests(const std::vector<TestSuite> &suites, const RunOptions &opts);

        /**
         * @brief Run all matching test cases across the provided suites.
         * @param suites Registered test suites.
         * @param ctx Shared test context.
         * @param opts Execution and filtering options.
         * @return Aggregate pass/fail/skip counts and wall time.
         */
        static RunSummary run(const std::vector<TestSuite> &suites, TestContext &ctx, const RunOptions &opts);
    };
} // namespace TWIST::Tests

/// @brief Fatal assertion macro for a test case (aborts only the current test case).
#define TWIST_TEST_CHECK(cond)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            throw TWIST::Tests::TestFailure("Check failed: " #cond, __FILE__, __LINE__); \
        }                                                                                \
    } while (0)

/// @brief Fatal assertion macro with a custom failure message.
#define TWIST_TEST_CHECK_MSG(cond, msg)                                 \
    do {                                                                \
        if (!(cond)) {                                                  \
            throw TWIST::Tests::TestFailure((msg), __FILE__, __LINE__); \
        }                                                               \
    } while (0)

/// @brief Non-fatal assertion macro that records a failure on TestContext and continues.
#define TWIST_TEST_EXPECT(ctx, cond, msg) (ctx).expect((cond), (msg))

/// @brief Mark the current test case as skipped with a human-readable reason.
#define TWIST_TEST_SKIP(reason)                 \
    do {                                        \
        throw TWIST::Tests::TestSkip((reason)); \
    } while (0)
