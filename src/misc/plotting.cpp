#include "python/plotting.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "fmt/ranges.h"
#include "serialize.h"

#include <cstdlib>
#include <filesystem>
#include <sstream>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#else
#include <sys/wait.h>
#endif


void solve_plot(bool plot_after_solve_init, bool plot_dense, bool spectrum, int N, int node, int ncol, int nnodes, double *t, double *tc, double *y, double *td, double *yd, const std::vector<double> &alphar, const std::vector<double> &alphai, const std::vector<double> &beta, const std::vector<std::string> &var_names, const std::vector<double> &ess_real, const std::vector<double> &ess_imag)
{
    if (!(plot_after_solve_init || plot_dense || spectrum)) {
        return;
    }

    // dump all data
    {
        H5::H5File h5_file(".cache/solve_res.h5", H5F_ACC_TRUNC);
        H5::Group group = h5_file.createGroup("data");
        if (plot_after_solve_init) {
            assert(t);
            assert(tc);
            assert(y);
            serialize(group, "nnodes", nnodes);
            serialize(group, "node", node);
            serialize(group, "ncol", ncol);
            serialize<double, 1>(group, "t", t, { (hsize_t)nnodes });
            serialize<double, 1>(group, "tc", tc, { (hsize_t)((nnodes - 1) * (ncol + 1) + 1) });
            serialize<double, 1>(group, "y", y, { (hsize_t)N });
        }
        if (plot_dense) {
            assert(td);
            assert(yd);
            serialize<double, 1>(group, "td", td, { (hsize_t)10000 });
            serialize<double, 1>(group, "yd", yd, { (hsize_t)(10000 * node) });
        }
        if (spectrum) {
            // assert(alphar);
            // assert(alphai);
            // assert(beta);
            serialize<double, 1>(group, "alphar", alphar.data(), { alphar.size() });
            serialize<double, 1>(group, "alphai", alphai.data(), { alphai.size() });
            serialize<double, 1>(group, "beta", beta.data(), { beta.size() });
            if (!ess_real.empty() && (ess_real.size() == ess_imag.size())) {
                serialize<double, 1>(group, "ess_real", ess_real.data(), { ess_real.size() });
                serialize<double, 1>(group, "ess_imag", ess_imag.data(), { ess_imag.size() });
            }
        }
    }

    std::vector<std::string> flags = {};
    if (plot_after_solve_init) {
        flags.emplace_back("--solve-init");
        flags.emplace_back("--names");
        for (const auto &vn : var_names) {
            flags.emplace_back(vn);
        }
    }
    if (plot_dense) {
        flags.emplace_back("--dense");
    }
    if (spectrum) {
        flags.emplace_back("--spectrum");
    }
    run_python_script(TWIST::Python::plot::get_script(), flags, false);
    // std::string cmd = fmt::format("{}", fmt::join(flags, " "));
    // system(cmd.c_str());
}

/// @brief Search the system PATH environment variable for a Python executable.
/// @return Absolute path to the first discovered Python executable, or an empty string if none is found.
static std::string find_python_in_path()
{
    const char *path_env = getenv("PATH");
    if (!path_env || path_env[0] == '\0') {
        return "";
    }

#ifdef _WIN32
    constexpr char path_sep = ';';
    const char *candidates[] = { "python3.exe", "python.exe" };
#else
    constexpr char path_sep = ':';
    const char *candidates[] = { "python3", "python" };
#endif

    std::stringstream ss(path_env);
    std::string dir;
    std::error_code ec;
    while (std::getline(ss, dir, path_sep)) {
        if (dir.empty()) {
            continue;
        }
        for (const char *name : candidates) {
            std::filesystem::path candidate = std::filesystem::path(dir) / name;
            if (std::filesystem::is_regular_file(candidate, ec)) {
                return candidate.string();
            }
        }
    }
    return "";
}

/// @brief Resolve which Python executable to invoke for CLI plotting scripts.
///
/// Lookup order:
/// 1. `TWIST_PYTHON_PATH` environment variable (explicit user override)
/// 2. Compile-time `PYTHON_EXEC` (used for non-portable local builds)
/// 3. `python3` / `python` on the system `PATH` (used for portable builds or moved environments)
///
/// @return Path to a valid Python executable.
/// @throws std::runtime_error if no usable Python interpreter can be found.
static std::string resolve_python_executable()
{
    std::error_code ec;

    // 1. Honor explicit user override via TWIST_PYTHON_PATH
    if (const char *env_path = getenv("TWIST_PYTHON_PATH"); env_path && env_path[0] != '\0') {
        if (std::filesystem::exists(env_path, ec)) {
            return env_path;
        }
        throw std::runtime_error(fmt::format("TWIST_PYTHON_PATH is set to '{}' which does not exist.", env_path));
    }

    // 2. Use compile-time Python path if present and valid (empty in portable builds)
    const std::string compiled_python = PYTHON_EXEC;
    if (!compiled_python.empty() && std::filesystem::exists(compiled_python, ec)) {
        return compiled_python;
    }

    // 3. Fall back to searching PATH for python3 / python
    std::string path_python = find_python_in_path();
    if (!path_python.empty()) {
        return path_python;
    }

    if (!compiled_python.empty()) {
        throw std::runtime_error(fmt::format("TWIST was compiled with {} as the python path which no longer exists, and no python3/python was found on PATH. Set the 'TWIST_PYTHON_PATH' environment variable to a valid path to python or rebuild TWIST.", compiled_python));
    }
    throw std::runtime_error("Could not find 'python3' or 'python' on PATH. Install Python (with matplotlib and h5py) or set the 'TWIST_PYTHON_PATH' environment variable.");
}

static std::string shell_quote_python_arg(const std::string &arg)
{
#ifdef _WIN32
    std::string out = "\"";
    for (char ch : arg) {
        if (ch == '"') {
            out += "\\\"";
        }
        else {
            out += ch;
        }
    }
    out += '"';
    return out;
#else
    std::string out = "'";
    for (char ch : arg) {
        if (ch == '\'') {
            out += "'\\''";
        }
        else {
            out += ch;
        }
    }
    out += '\'';
    return out;
#endif
}

int run_python_script(const std::string_view &script, const std::vector<std::string> &args, const bool escape)
{
    (void)escape;
    int code;
    FILE *process;
    const std::string python_exe = resolve_python_executable();
    std::string cmd = fmt::format("{} -", shell_quote_python_arg(python_exe));
    for (const auto &arg : args) {
        cmd += ' ';
        cmd += shell_quote_python_arg(arg);
    }

    process = popen(cmd.c_str(), "w");
    if (process == NULL) {
        return -1;
    }

    fwrite(script.data(), 1, script.size(), process);

    code = pclose(process);
    if (code == -1) {
        return -1;
    }
#ifndef _WIN32
    if (WIFEXITED(code)) {
        return WEXITSTATUS(code);
    }
    if (WIFSIGNALED(code)) {
        return 128 + WTERMSIG(code);
    }
    return 1;
#else
    return code;
#endif
}