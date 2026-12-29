#include "cli/cli_gui.h"

#ifdef TWIST_WITH_GUI

#include "fmt/core.h"
#include "shared.h"
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace
{
    std::string resolve_gui_executable()
    {
#ifdef _WIN32
        const std::string gui_name = "twist-gui.exe";
#else
        const std::string gui_name = "twist-gui";
#endif
        char **raw_argv = get_program_raw_argv();
        if (raw_argv && raw_argv[0]) {
            std::error_code ec;
            std::filesystem::path self_path(raw_argv[0]);
            if (self_path.has_parent_path()) {
                std::filesystem::path sibling = self_path.parent_path() / gui_name;
                if (std::filesystem::exists(sibling, ec)) {
                    return sibling.string();
                }
            }
            // Also resolve symlinks (e.g., a top-level symlink into TWIST.app/Contents/MacOS/twist)
            std::filesystem::path canonical_self = std::filesystem::weakly_canonical(self_path, ec);
            if (!ec && canonical_self.has_parent_path()) {
                std::filesystem::path sibling = canonical_self.parent_path() / gui_name;
                if (std::filesystem::exists(sibling, ec)) {
                    return sibling.string();
                }
            }
        }
        return gui_name;
    }
} // namespace

int GuiArgs::run()
{
    const std::string gui_exe = resolve_gui_executable();

#ifdef _WIN32
    std::string cmd = fmt::format("\"{}\"", gui_exe);
    for (const auto &f : files) {
        cmd += fmt::format(" \"{}\"", f);
    }
    return system(cmd.c_str());
#else
    std::vector<std::string> argv_storage;
    argv_storage.reserve(files.size() + 1);
    argv_storage.push_back(gui_exe);
    for (const auto &f : files) {
        argv_storage.push_back(f);
    }
    std::vector<char *> argv_ptrs;
    argv_ptrs.reserve(argv_storage.size() + 1);
    for (auto &s : argv_storage) {
        argv_ptrs.push_back(s.data());
    }
    argv_ptrs.push_back(nullptr);

    execvp(gui_exe.c_str(), argv_ptrs.data());
    throw std::runtime_error(fmt::format("failed to launch '{}': make sure twist-gui is installed alongside twist or on PATH", gui_exe));
#endif
}

void GuiArgs::welcome()
{
    fmt::println("Launch the native TWIST graphical user interface");
}

#endif
