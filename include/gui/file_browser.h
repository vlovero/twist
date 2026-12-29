#pragma once

#include "gui/gui_types.h"
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Lightweight pure-C++ ImGui modal file browser with TWIST directory quick-jumps.
    class FileBrowser
    {
    public:
        FileBrowser();

        /// @brief Open the modal dialog for a specific purpose and extension filter.
        void open(FileBrowserMode mode, const std::string &title, const std::vector<std::string> &extensions, const std::string &start_dir = "", const std::string &default_filename = "");

        /// @brief Render the modal dialog if open. Returns true when the user confirmed a path (written to @p out_path).
        bool draw(std::string &out_path);

        FileBrowserMode mode() const
        {
            return m_mode;
        }
        bool isOpen() const
        {
            return m_is_open;
        }

    private:
        void refreshEntries();
        bool matchesExtension(const std::filesystem::path &p) const;

        struct DirEntry
        {
            std::string name;
            std::string full_path;
            bool is_dir = false;
            uintmax_t file_size = 0;
        };

        FileBrowserMode m_mode = FileBrowserMode::open_archive;
        std::string m_title = "Open File";
        std::vector<std::string> m_extensions;
        std::filesystem::path m_current_dir;
        std::vector<DirEntry> m_entries;
        char m_path_buf[1024] = { 0 };
        char m_filename_buf[256] = { 0 };
        char m_filter_buf[128] = { 0 };
        int m_selected_idx = -1;
        bool m_is_open = false;
        bool m_just_opened = false;
    };
} // namespace TWIST::Gui
