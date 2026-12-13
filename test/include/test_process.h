#pragma once

#include <filesystem>
#include <string>

namespace TWIST::Tests
{
    /**
     * @brief Execute a shell command and capture its combined output.
     * @param cmd Shell command string to execute.
     * @param output Receives captured stdout (and stderr if redirected by caller).
     * @return Process exit code, or -1 if the process could not be launched or terminated abnormally.
     */
    int run_command_capture(const std::string &cmd, std::string &output);

    /**
     * @brief Resolve the path to the twist executable.
     * @param explicit_path Optional user-supplied path (empty string triggers auto-discovery).
     * @param argv0 argv[0] of the running test binary.
     * @return Canonical or PATH-resolved path to the twist executable.
     */
    std::string find_twist_binary(const std::string &explicit_path, const char *argv0);

    /**
     * @brief Ensure the current working directory is the twist repository root.
     * @param argv0 argv[0] of the running test binary.
     * @return True if the repository root (containing example_models/fhn.json) was located.
     */
    bool ensure_repo_root_cwd(const char *argv0);

    /**
     * @brief Write text content to a file on disk, overwriting any existing content.
     * @param path Destination file path.
     * @param content Text payload to write.
     * @return True on success, false if the file could not be opened.
     */
    bool write_text_file(const std::string &path, const std::string &content);

    /**
     * @brief RAII helper that captures stdout and stderr to a temporary file when active.
     *
     * While active, all C stdio and C++ stream output written to file descriptors 1 and 2
     * is redirected into a temporary file. Calling release() (or destroying the guard)
     * flushes and restores the original descriptors and returns the captured text.
     */
    class ScopedOutputCapture
    {
        bool m_active = false;
        int m_saved_stdout = -1;
        int m_saved_stderr = -1;
        std::filesystem::path m_capture_path;
        std::string m_captured;

    public:
        /**
         * @brief Construct and optionally activate output capture.
         * @param enable If false, acts as a no-op so output streams live to the terminal.
         * @param capture_file Path to temporary capture file.
         */
        ScopedOutputCapture(const bool enable, const std::filesystem::path &capture_file);

        /// @brief Restore stdout/stderr if still active and remove the temporary capture file.
        ~ScopedOutputCapture();

        ScopedOutputCapture(const ScopedOutputCapture &) = delete;
        ScopedOutputCapture &operator=(const ScopedOutputCapture &) = delete;

        /**
         * @brief Stop capturing, restore stdout/stderr, and read captured text into memory.
         * @return Captured output text.
         */
        const std::string &release();
    };
} // namespace TWIST::Tests
