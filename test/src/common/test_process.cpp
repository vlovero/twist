#include "test_process.h"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#include <io.h>
#define popen _popen
#define pclose _pclose
#define TWIST_DUP _dup
#define TWIST_DUP2 _dup2
#define TWIST_CLOSE _close
#define TWIST_OPEN _open
#define TWIST_OPEN_FLAGS (_O_WRONLY | _O_CREAT | _O_TRUNC)
#define TWIST_OPEN_MODE 0600
#else
#include <sys/wait.h>
#include <unistd.h>
#define TWIST_DUP dup
#define TWIST_DUP2 dup2
#define TWIST_CLOSE close
#define TWIST_OPEN open
#define TWIST_OPEN_FLAGS (O_WRONLY | O_CREAT | O_TRUNC)
#define TWIST_OPEN_MODE 0600
#endif

namespace TWIST::Tests
{
    int run_command_capture(const std::string &cmd, std::string &output)
    {
        output.clear();
        FILE *proc = popen(cmd.c_str(), "r");
        if (proc == nullptr) {
            return -1;
        }
        char buf[4096];
        while (fgets(buf, sizeof(buf), proc) != nullptr) {
            output.append(buf);
        }
        const int status = pclose(proc);
#ifdef _WIN32
        return status;
#else
        if (WIFEXITED(status)) {
            return WEXITSTATUS(status);
        }
        return -1;
#endif
    }

    std::string find_twist_binary(const std::string &explicit_path, const char *argv0)
    {
        if (!explicit_path.empty()) {
            if (std::filesystem::exists(explicit_path)) {
                return std::filesystem::weakly_canonical(explicit_path).string();
            }
            return explicit_path;
        }
        if (argv0 != nullptr) {
            std::filesystem::path sibling = std::filesystem::path(argv0).parent_path() / "twist";
            if (std::filesystem::exists(sibling)) {
                return std::filesystem::weakly_canonical(sibling).string();
            }
        }
        if (std::filesystem::exists("./build/bin/twist")) {
            return std::filesystem::weakly_canonical("./build/bin/twist").string();
        }
        if (std::filesystem::exists("../bin/twist")) {
            return std::filesystem::weakly_canonical("../bin/twist").string();
        }
        return "twist";
    }

    bool ensure_repo_root_cwd(const char *argv0)
    {
        if (std::filesystem::exists("example_models/fhn.json")) {
            return true;
        }
        if (std::filesystem::exists("../example_models/fhn.json")) {
            std::filesystem::current_path("..");
            return true;
        }
        if (std::filesystem::exists("../../example_models/fhn.json")) {
            std::filesystem::current_path("../..");
            return true;
        }
        if (argv0 != nullptr) {
            std::error_code ec;
            std::filesystem::path bin_dir = std::filesystem::weakly_canonical(argv0, ec).parent_path();
            if (!ec) {
                std::filesystem::path candidate = bin_dir / "../.." / "example_models/fhn.json";
                if (std::filesystem::exists(candidate)) {
                    std::filesystem::current_path(bin_dir / "../..");
                    return true;
                }
            }
        }
        return false;
    }

    bool write_text_file(const std::string &path, const std::string &content)
    {
        FILE *f = fopen(path.c_str(), "w");
        if (f == nullptr) {
            return false;
        }
        const size_t written = fwrite(content.data(), 1, content.size(), f);
        fclose(f);
        return written == content.size();
    }

    ScopedOutputCapture::ScopedOutputCapture(const bool enable, const std::filesystem::path &capture_file) : m_capture_path(capture_file)
    {
        if (!enable) {
            return;
        }
        // Flush existing buffered output before redirecting descriptors
        fflush(stdout);
        fflush(stderr);
        std::cout.flush();
        std::cerr.flush();

        const int fd = TWIST_OPEN(m_capture_path.string().c_str(), TWIST_OPEN_FLAGS, TWIST_OPEN_MODE);
        if (fd < 0) {
            return;
        }

        m_saved_stdout = TWIST_DUP(1);
        m_saved_stderr = TWIST_DUP(2);
        if (m_saved_stdout < 0 || m_saved_stderr < 0) {
            if (m_saved_stdout >= 0) {
                TWIST_CLOSE(m_saved_stdout);
                m_saved_stdout = -1;
            }
            if (m_saved_stderr >= 0) {
                TWIST_CLOSE(m_saved_stderr);
                m_saved_stderr = -1;
            }
            TWIST_CLOSE(fd);
            return;
        }

        TWIST_DUP2(fd, 1);
        TWIST_DUP2(fd, 2);
        TWIST_CLOSE(fd);
        m_active = true;
    }

    ScopedOutputCapture::~ScopedOutputCapture()
    {
        (void)release();
    }

    const std::string &ScopedOutputCapture::release()
    {
        if (!m_active) {
            return m_captured;
        }
        fflush(stdout);
        fflush(stderr);
        std::cout.flush();
        std::cerr.flush();

        TWIST_DUP2(m_saved_stdout, 1);
        TWIST_DUP2(m_saved_stderr, 2);
        TWIST_CLOSE(m_saved_stdout);
        TWIST_CLOSE(m_saved_stderr);
        m_saved_stdout = -1;
        m_saved_stderr = -1;
        m_active = false;

        std::ifstream ifs(m_capture_path, std::ios::in | std::ios::binary);
        if (ifs.is_open()) {
            std::ostringstream ss;
            ss << ifs.rdbuf();
            m_captured = ss.str();
        }
        std::error_code ec;
        std::filesystem::remove(m_capture_path, ec);
        return m_captured;
    }
} // namespace TWIST::Tests
