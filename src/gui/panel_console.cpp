#include "gui/panel_console.h"
#include "fmt/core.h"
#include "imgui.h"
#include <cmath>

namespace TWIST::Gui
{
    namespace
    {
        const char *job_kind_label(JobKind kind)
        {
            switch (kind) {
            case JobKind::build_model:
                return "Build Model";
            case JobKind::initialize_wave:
                return "Initialize Wave";
            case JobKind::import_wave:
                return "Import Wave";
            case JobKind::steady_continuation:
                return "Steady Continuation";
            case JobKind::hopf_continuation:
                return "Hopf Continuation";
            case JobKind::two_param_continuation:
                return "Two-Param Continuation";
            case JobKind::postprocess:
                return "Postprocess";
            case JobKind::simulate:
                return "Simulate";
            default:
                return "Idle";
            }
        }
    } // namespace

    void ConsolePanel::addLog(const std::string &text, bool is_error)
    {
        m_logs.push_back({ text, is_error });
        if (m_logs.size() > kMaxLogEntries) {
            m_logs.pop_front();
        }
        if (m_auto_scroll) {
            m_scroll_to_bottom = true;
        }
    }

    bool ConsolePanel::draw(JobState state, JobKind kind, const ProgressEvent &progress, double elapsed_seconds)
    {
        bool stop_requested = false;
        if (!ImGui::Begin("Progress & Console")) {
            ImGui::End();
            return false;
        }

        const bool is_running = (state == JobState::running || state == JobState::stopping);

        // Active job progress banner so the user always sees live activity
        if (is_running) {
            static const char kSpinner[] = { '|', '/', '-', '\\' };
            const int frame = ((int)(ImGui::GetTime() * 10.0)) & 3;

            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.28f, 0.90f, 0.60f, 1.0f));
            ImGui::Text("[%c] %s", kSpinner[frame], job_kind_label(kind));
            ImGui::PopStyleColor();
            ImGui::SameLine();

            if (progress.fraction >= 0.0) {
                const std::string overlay = progress.status_text.empty() ? fmt::format("{:.1f}%", 100.0 * progress.fraction) : progress.status_text;
                ImGui::ProgressBar((float)progress.fraction, ImVec2(-175.0f, 0.0f), overlay.c_str());
            }
            else {
                // Indeterminate animated progress bar
                const float pulse = 0.5f + 0.5f * (float)std::sin(ImGui::GetTime() * 3.5);
                const std::string overlay = progress.status_text.empty() ? "Working..." : progress.status_text;
                ImGui::ProgressBar(pulse, ImVec2(-175.0f, 0.0f), overlay.c_str());
            }

            ImGui::SameLine();
            ImGui::TextDisabled("%.1fs", elapsed_seconds);
            ImGui::SameLine();

            ImGui::BeginDisabled(state == JobState::stopping);
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.20f, 0.20f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.26f, 0.26f, 1.0f));
            if (ImGui::Button(state == JobState::stopping ? "Stopping..." : "Stop", ImVec2(-1.0f, 0.0f))) {
                stop_requested = true;
            }
            ImGui::PopStyleColor(2);
            ImGui::EndDisabled();
            ImGui::Separator();
        }
        else {
            const char *st_label = "Ready";
            ImVec4 st_col(0.65f, 0.70f, 0.75f, 1.0f);
            if (state == JobState::completed) {
                st_label = "Completed";
                st_col = ImVec4(0.32f, 0.85f, 0.48f, 1.0f);
            }
            else if (state == JobState::cancelled) {
                st_label = "Cancelled";
                st_col = ImVec4(0.95f, 0.75f, 0.22f, 1.0f);
            }
            else if (state == JobState::failed) {
                st_label = "Failed";
                st_col = ImVec4(0.95f, 0.30f, 0.30f, 1.0f);
            }
            ImGui::TextColored(st_col, "Status: %s", st_label);
            if (!progress.status_text.empty()) {
                ImGui::SameLine();
                ImGui::TextDisabled("| %s", progress.status_text.c_str());
            }
            ImGui::SameLine(ImGui::GetContentRegionAvail().x - 165.0f);
            ImGui::Checkbox("Auto-scroll", &m_auto_scroll);
            ImGui::SameLine();
            if (ImGui::SmallButton("Clear")) {
                m_logs.clear();
            }
            ImGui::Separator();
        }

        // Scrollable log body
        if (ImGui::BeginChild("##console_scroll", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar)) {
            for (const auto &entry : m_logs) {
                if (entry.is_error) {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.96f, 0.38f, 0.38f, 1.0f));
                    ImGui::TextUnformatted(entry.text.c_str());
                    ImGui::PopStyleColor();
                }
                else {
                    ImGui::TextUnformatted(entry.text.c_str());
                }
            }
            if (m_scroll_to_bottom) {
                ImGui::SetScrollHereY(1.0f);
                m_scroll_to_bottom = false;
            }
        }
        ImGui::EndChild();

        ImGui::End();
        return stop_requested;
    }
} // namespace TWIST::Gui
