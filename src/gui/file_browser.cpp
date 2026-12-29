#include "gui/file_browser.h"
#include "fmt/core.h"
#include "imgui.h"
#include <algorithm>
#include <cctype>
#include <cstring>

namespace TWIST::Gui
{
    namespace
    {
        std::string to_lower_copy(const std::string &s)
        {
            std::string out = s;
            for (char &c : out) {
                c = (char)tolower((unsigned char)c);
            }
            return out;
        }
    } // namespace

    FileBrowser::FileBrowser()
    {
        std::error_code ec;
        m_current_dir = std::filesystem::current_path(ec);
        if (ec) {
            m_current_dir = ".";
        }
    }

    void FileBrowser::open(FileBrowserMode mode, const std::string &title, const std::vector<std::string> &extensions, const std::string &start_dir, const std::string &default_filename)
    {
        m_mode = mode;
        m_title = title;
        m_extensions = extensions;
        m_selected_idx = -1;
        snprintf(m_filename_buf, sizeof(m_filename_buf), "%s", default_filename.c_str());
        m_filter_buf[0] = '\0';

        std::error_code ec;
        if (!start_dir.empty() && std::filesystem::is_directory(start_dir, ec)) {
            m_current_dir = std::filesystem::weakly_canonical(start_dir, ec);
        }
        else if (!std::filesystem::is_directory(m_current_dir, ec)) {
            m_current_dir = std::filesystem::current_path(ec);
        }

        snprintf(m_path_buf, sizeof(m_path_buf), "%s", m_current_dir.string().c_str());
        refreshEntries();
        m_is_open = true;
        m_just_opened = true;
    }

    bool FileBrowser::matchesExtension(const std::filesystem::path &p) const
    {
        if (m_extensions.empty()) {
            return true;
        }
        const std::string ext = to_lower_copy(p.extension().string());
        for (const auto &allowed : m_extensions) {
            if (ext == to_lower_copy(allowed)) {
                return true;
            }
        }
        return false;
    }

    void FileBrowser::refreshEntries()
    {
        m_entries.clear();
        m_selected_idx = -1;
        std::error_code ec;
        if (!std::filesystem::is_directory(m_current_dir, ec)) {
            return;
        }

        for (const auto &it : std::filesystem::directory_iterator(m_current_dir, ec)) {
            if (ec) {
                break;
            }
            const auto &p = it.path();
            const std::string fname = p.filename().string();
            // Hide hidden files except .cache
            if (!fname.empty() && fname[0] == '.' && fname != ".cache") {
                continue;
            }
            std::error_code sec;
            const bool is_dir = it.is_directory(sec);
            if (!is_dir && !matchesExtension(p)) {
                continue;
            }
            DirEntry e;
            e.name = fname;
            e.full_path = p.string();
            e.is_dir = is_dir;
            e.file_size = is_dir ? 0 : it.file_size(sec);
            m_entries.push_back(std::move(e));
        }

        std::sort(m_entries.begin(), m_entries.end(), [](const DirEntry &a, const DirEntry &b) {
            if (a.is_dir != b.is_dir) {
                return a.is_dir > b.is_dir;
            }
            return to_lower_copy(a.name) < to_lower_copy(b.name);
        });
    }

    bool FileBrowser::draw(std::string &out_path)
    {
        if (!m_is_open) {
            return false;
        }
        if (m_just_opened) {
            ImGui::OpenPopup(m_title.c_str());
            m_just_opened = false;
        }

        bool confirmed = false;
        ImGui::SetNextWindowSize(ImVec2(760.0f, 480.0f), ImGuiCond_FirstUseEver);
        if (ImGui::BeginPopupModal(m_title.c_str(), &m_is_open)) {
            // Quick-jump bookmarks tailored to TWIST's layout
            auto jump_button = [&](const char *label, const char *rel_path) {
                std::error_code ec;
                const std::filesystem::path target = std::filesystem::path(rel_path);
                if (std::filesystem::is_directory(target, ec)) {
                    if (ImGui::SmallButton(label)) {
                        m_current_dir = std::filesystem::weakly_canonical(target, ec);
                        snprintf(m_path_buf, sizeof(m_path_buf), "%s", m_current_dir.string().c_str());
                        refreshEntries();
                    }
                    ImGui::SameLine();
                }
            };

            ImGui::TextUnformatted("Quick Jump:");
            ImGui::SameLine();
            jump_button("Project", ".");
            jump_button("example_models", "example_models");
            jump_button("continuation_data", ".cache/continuation_data");
            jump_button("init_data", ".cache/models/init_data");
            if (ImGui::SmallButton("Up ..")) {
                if (m_current_dir.has_parent_path()) {
                    m_current_dir = m_current_dir.parent_path();
                    snprintf(m_path_buf, sizeof(m_path_buf), "%s", m_current_dir.string().c_str());
                    refreshEntries();
                }
            }

            // Current directory path bar
            ImGui::SetNextItemWidth(-160.0f);
            if (ImGui::InputText("##dir_path", m_path_buf, sizeof(m_path_buf), ImGuiInputTextFlags_EnterReturnsTrue)) {
                std::error_code ec;
                std::filesystem::path candidate(m_path_buf);
                if (std::filesystem::is_directory(candidate, ec)) {
                    m_current_dir = std::filesystem::weakly_canonical(candidate, ec);
                    snprintf(m_path_buf, sizeof(m_path_buf), "%s", m_current_dir.string().c_str());
                    refreshEntries();
                }
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputTextWithHint("##filter", "Filter...", m_filter_buf, sizeof(m_filter_buf));

            ImGui::Separator();

            // Directory listing
            const std::string filter_lower = to_lower_copy(m_filter_buf);
            const float list_height = ImGui::GetContentRegionAvail().y - ImGui::GetFrameHeightWithSpacing() * 2.2f;
            if (ImGui::BeginTable("##file_list", 2, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_Resizable, ImVec2(0.0f, list_height))) {
                ImGui::TableSetupScrollFreeze(0, 1);
                ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, 95.0f);
                ImGui::TableHeadersRow();

                for (int i = 0; i < (int)m_entries.size(); i++) {
                    const auto &e = m_entries[i];
                    if (!filter_lower.empty() && to_lower_copy(e.name).find(filter_lower) == std::string::npos) {
                        continue;
                    }
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    const std::string label = e.is_dir ? fmt::format("[DIR] {}", e.name) : e.name;
                    const bool is_selected = (m_selected_idx == i);
                    if (ImGui::Selectable(label.c_str(), is_selected, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick)) {
                        m_selected_idx = i;
                        if (!e.is_dir) {
                            snprintf(m_filename_buf, sizeof(m_filename_buf), "%s", e.name.c_str());
                        }
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            if (e.is_dir) {
                                m_current_dir = e.full_path;
                                snprintf(m_path_buf, sizeof(m_path_buf), "%s", m_current_dir.string().c_str());
                                refreshEntries();
                                break;
                            }
                            else {
                                out_path = e.full_path;
                                confirmed = true;
                                m_is_open = false;
                                ImGui::CloseCurrentPopup();
                                break;
                            }
                        }
                    }
                    ImGui::TableSetColumnIndex(1);
                    if (!e.is_dir) {
                        if (e.file_size >= 1024 * 1024) {
                            ImGui::Text("%.1f MB", (double)e.file_size / (1024.0 * 1024.0));
                        }
                        else if (e.file_size >= 1024) {
                            ImGui::Text("%.1f KB", (double)e.file_size / 1024.0);
                        }
                        else {
                            ImGui::Text("%llu B", (unsigned long long)e.file_size);
                        }
                    }
                }
                ImGui::EndTable();
            }

            // Filename input & confirm buttons
            ImGui::SetNextItemWidth(-180.0f);
            const bool enter_pressed = ImGui::InputText("##filename", m_filename_buf, sizeof(m_filename_buf), ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::SameLine();
            const char *ok_label = (m_mode == FileBrowserMode::save_export) ? "Save" : "Open";
            if ((ImGui::Button(ok_label, ImVec2(82.0f, 0.0f)) || enter_pressed) && m_filename_buf[0] != '\0') {
                out_path = (m_current_dir / m_filename_buf).string();
                confirmed = true;
                m_is_open = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancel", ImVec2(82.0f, 0.0f))) {
                m_is_open = false;
                ImGui::CloseCurrentPopup();
            }

            ImGui::EndPopup();
        }
        return confirmed;
    }
} // namespace TWIST::Gui
