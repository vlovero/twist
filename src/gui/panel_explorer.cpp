#include "gui/panel_explorer.h"
#include "fmt/core.h"
#include "imgui.h"
#include <algorithm>

namespace TWIST::Gui
{
    ExplorerActions ExplorerPanel::draw(ArchiveDocument &doc, SelectionState &sel, const SolutionCacheEntry *selected_sol, bool job_running)
    {
        ExplorerActions actions;

        if (!ImGui::Begin("Explorer & Inspector")) {
            ImGui::End();
            return actions;
        }

        if (ImGui::Button("Open Archive...")) {
            actions.request_open_archive = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reload All")) {
            actions.request_reload_all = true;
        }
        ImGui::Separator();

        // Archives & Branches tree
        const float tree_height = ImGui::GetContentRegionAvail().y * 0.52f;
        if (ImGui::BeginChild("##archive_tree", ImVec2(0.0f, tree_height), ImGuiChildFlags_Borders)) {
            if (doc.archives().empty()) {
                ImGui::TextDisabled("No HDF5 archives loaded.");
                ImGui::TextWrapped("Click 'Open Archive...' or run a continuation in the Compute panel.");
            }
            else {
                for (int ai = 0; ai < (int)doc.archives().size(); ai++) {
                    auto &arc = doc.archives()[ai];
                    ImGui::PushID(arc.id);

                    const bool open = ImGui::TreeNodeEx(arc.display_name.c_str(), ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_SpanAvailWidth);
                    if (ImGui::BeginPopupContextItem("arc_ctx")) {
                        if (ImGui::MenuItem("Reload")) {
                            actions.reload_archive_idx = ai;
                        }
                        if (ImGui::MenuItem("Close")) {
                            actions.close_archive_idx = ai;
                        }
                        ImGui::EndPopup();
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s\nModel: %s | Param: %s | Format: v%d", arc.filepath.c_str(), arc.info.model_name.c_str(), arc.info.continuation_parameter.c_str(), (int)arc.info.format);
                    }

                    if (open) {
                        for (int bi = 0; bi < (int)arc.branches.size(); bi++) {
                            auto &br = arc.branches[bi];
                            ImGui::PushID(bi);

                            ImGui::Checkbox("##vis", &br.visible);
                            ImGui::SameLine();

                            const bool is_sel = (sel.archive_index == ai && sel.branch_index == bi);
                            const std::string label = fmt::format("{} [{}] ({})", br.info.name, branch_type_name(br.info.type), br.info.nsolutions);
                            if (ImGui::Selectable(label.c_str(), is_sel)) {
                                sel.archive_index = ai;
                                sel.branch_index = bi;
                                if (br.info.nsolutions > 0) {
                                    sel.solution_index = std::clamp(sel.solution_index < 0 ? 0 : sel.solution_index, 0, (int)br.info.nsolutions - 1);
                                }
                                else {
                                    sel.solution_index = -1;
                                }
                            }
                            if (ImGui::BeginPopupContextItem("br_ctx")) {
                                ImGui::BeginDisabled(job_running);
                                if (ImGui::MenuItem("Delete Branch...")) {
                                    actions.delete_branch_archive_idx = ai;
                                    actions.delete_branch_idx = bi;
                                }
                                ImGui::EndDisabled();
                                ImGui::EndPopup();
                            }
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("Branch: %s\nType: %s\nSolutions: %zu\nStability: %s\nBifurcation markers: %zu", br.info.name.c_str(), branch_type_name(br.info.type), br.info.nsolutions, br.has_stability ? "computed" : "not computed", br.markers.size());
                            }
                            ImGui::PopID();
                        }
                        ImGui::TreePop();
                    }
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();

        ImGui::Spacing();
        ImGui::TextUnformatted("Selected Solution");
        ImGui::Separator();

        // Selected solution inspector & quick actions
        if (ImGui::BeginChild("##solution_inspector", ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders)) {
            if (!sel.hasSelection() || sel.archive_index >= (int)doc.archives().size()) {
                ImGui::TextDisabled("Click a point on the Dispersion plot or select a branch above.");
            }
            else {
                const auto &arc = doc.archives()[sel.archive_index];
                const auto &br = arc.branches[sel.branch_index];
                const int idx = sel.solution_index;

                if (ImGui::BeginTable("##sol_meta", 2, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
                    auto row = [](const char *k, const std::string &v) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::TextDisabled("%s", k);
                        ImGui::TableSetColumnIndex(1);
                        ImGui::TextUnformatted(v.c_str());
                    };
                    row("Model", arc.info.model_name);
                    row("Branch", fmt::format("{} ({})", br.info.name, branch_type_name(br.info.type)));
                    row("Index", fmt::format("{} / {}", idx, (int)br.info.nsolutions - 1));
                    if (idx < (int)br.parameter.size()) {
                        row(arc.info.continuation_parameter.empty() ? "Parameter" : arc.info.continuation_parameter.c_str(), fmt::format("{:.8g}", br.parameter[idx]));
                        row("Wave Speed (c)", fmt::format("{:.8g}", br.wave_speed[idx]));
                        row("Domain Length (L)", fmt::format("{:.8g}", br.domain_length[idx]));
                        row("L2 Norm", fmt::format("{:.6g}", br.norm_l2[idx]));
                        const SolutionTypes st = (SolutionTypes)br.solution_type[idx];
                        row("Type", solution_type_name(st));
                        if (br.n_unstable[idx] >= 0) {
                            row("Unstable Modes", fmt::format("{} ({})", br.n_unstable[idx], br.n_unstable[idx] == 0 ? "Stable" : "Unstable"));
                        }
                        if (br.info.type == BranchType::modulating) {
                            row("Period (T)", fmt::format("{:.8g}", br.period[idx]));
                            row("Amplitude (A)", fmt::format("{:.6e}", br.amplitude[idx]));
                        }
                        if (br.info.type == BranchType::bifurcation_2p) {
                            if (!br.info.bifurcation_type.empty()) {
                                row("Bifurcation", br.info.bifurcation_type);
                            }
                            if (idx < (int)br.parameter2.size()) {
                                row(br.info.parameter2_name.empty() ? "Parameter 2" : br.info.parameter2_name.c_str(), fmt::format("{:.8g}", br.parameter2[idx]));
                            }
                            if (br.info.bifurcation_type == "hopf" && idx < (int)br.omega.size()) {
                                row("Omega", fmt::format("{:.8g}", br.omega[idx]));
                            }
                        }
                    }
                    if (selected_sol && selected_sol->nnodes > 0) {
                        row("Mesh Nodes", fmt::format("{}", selected_sol->nnodes));
                    }
                    ImGui::EndTable();
                }

                // Quick XPPAUT-style workflow actions from the selected point
                ImGui::Spacing();
                ImGui::BeginDisabled(job_running);
                if (br.info.type == BranchType::bifurcation_2p) {
                    if (ImGui::Button("Resume Two-Param From Here", ImVec2(-1.0f, 0.0f))) {
                        actions.request_two_param_from_selection = true;
                    }
                    if (ImGui::Button("Simulate Solution", ImVec2(-1.0f, 0.0f))) {
                        actions.request_simulate_selection = true;
                    }
                }
                else if (br.info.type != BranchType::modulating) {
                    if (ImGui::Button("Continue From Here", ImVec2(-1.0f, 0.0f))) {
                        actions.request_continue_from_selection = true;
                    }
                    if (ImGui::Button("Simulate Solution", ImVec2(-1.0f, 0.0f))) {
                        actions.request_simulate_selection = true;
                    }
                    if (idx < (int)br.solution_type.size()) {
                        const SolutionTypes st = (SolutionTypes)br.solution_type[idx];
                        if (st == SolutionTypes::torusPoint) {
                            if (ImGui::Button("Branch Hopf From Here", ImVec2(-1.0f, 0.0f))) {
                                actions.request_hopf_from_selection = true;
                            }
                        }
                        if (st == SolutionTypes::saddleNode || st == SolutionTypes::torusPoint || st == SolutionTypes::branchPoint || st == SolutionTypes::periodDoubling) {
                            if (ImGui::Button("Two-Param From Here", ImVec2(-1.0f, 0.0f))) {
                                actions.request_two_param_from_selection = true;
                            }
                        }
                    }
                }
                else {
                    if (ImGui::Button("Resume Hopf From Here", ImVec2(-1.0f, 0.0f))) {
                        actions.request_hopf_from_selection = true;
                    }
                }
                if (ImGui::Button("Postprocess Branch", ImVec2(-1.0f, 0.0f))) {
                    actions.request_postprocess_branch = true;
                }
                ImGui::Spacing();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.62f, 0.18f, 0.18f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.78f, 0.24f, 0.24f, 1.0f));
                if (ImGui::Button("Delete Selected Solution...", ImVec2(-1.0f, 0.0f))) {
                    actions.request_delete_solution = true;
                }
                if (ImGui::Button("Delete Selected Branch...", ImVec2(-1.0f, 0.0f))) {
                    actions.delete_branch_archive_idx = sel.archive_index;
                    actions.delete_branch_idx = sel.branch_index;
                }
                ImGui::PopStyleColor(2);
                ImGui::EndDisabled();

                // Parameter vector disclosure
                if (selected_sol && !selected_sol->p.empty() && ImGui::CollapsingHeader("Parameter Vector (p)")) {
                    for (size_t k = 0; k < selected_sol->p.size(); k++) {
                        std::string pname;
                        if (k < arc.info.param_names.size() && !arc.info.param_names[k].empty()) {
                            pname = arc.info.param_names[k];
                        }
                        else if (k == 0) {
                            pname = "c";
                        }
                        else if (k == selected_sol->p.size() - 1) {
                            pname = "sps";
                        }
                        else {
                            pname = fmt::format("p[{}]", k);
                        }

                        if (pname == "c") {
                            pname = "c (wave speed)";
                        }
                        else if (pname == "sps") {
                            pname = "sps (period scale)";
                        }
                        ImGui::Text("  %-20s = %.8g", pname.c_str(), selected_sol->p[k]);
                    }
                }
            }
        }
        ImGui::EndChild();

        ImGui::End();
        return actions;
    }
} // namespace TWIST::Gui
