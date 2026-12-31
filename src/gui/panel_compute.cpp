#include "gui/panel_compute.h"
#include "cli/load.h"
#include "fmt/core.h"
#include "imgui.h"
#include "libloader.h"
#include "magic_enum.hpp"
#include "modulating/radau_dg.h"
#include <algorithm>
#include <cstring>
#include <filesystem>

namespace TWIST::Gui
{
    ComputePanel::ComputePanel()
    {
        // Auto-select fhn.json if available for immediate out-of-the-box ergonomics
        if (std::filesystem::exists("example_models/fhn.json")) {
            setModelSpec("example_models/fhn.json");
        }
    }

    void ComputePanel::refreshModelCompiledStatus()
    {
        if (!m_spec.valid || m_spec.name.empty()) {
            m_spec.is_compiled = false;
            return;
        }
        const std::string lib_path = fmt::format(".cache/models/lib/{}{}", m_spec.name, TWIST_LIB_EXT);
        m_spec.is_compiled = std::filesystem::exists(lib_path);
    }

    void ComputePanel::setModelSpec(const std::string &spec_path)
    {
        m_spec = ModelSpecPreview{};
        m_spec.spec_path = spec_path;
        snprintf(m_spec_buf, sizeof(m_spec_buf), "%s", spec_path.c_str());

        if (spec_path.empty() || !std::filesystem::exists(spec_path)) {
            m_spec.error = "File does not exist";
            return;
        }

        try {
            simdjson::dom::parser parser;
            simdjson::dom::element doc;
            verified_json_load(spec_path, doc, parser);
            m_spec.name = std::string(get_json_string(doc, "name"));
            m_spec.spatial_period = get_json_double(doc, "spatial_period");
            m_spec.param_names = entry_to_list<std::string>("params", doc, false);
            auto sys = entry_to_map("system", doc);
            for (const auto &[k, _] : sys) {
                m_spec.state_names.push_back(k);
            }
            auto psets = get_json_object(doc, "parameter_sets");
            for (auto [k, _] : psets.value()) {
                m_spec.parameter_sets.emplace_back(k);
            }
            m_spec.valid = true;
            refreshModelCompiledStatus();

            m_pset_idx = 0;
            if (!m_spec.parameter_sets.empty()) {
                m_init_req.parameter_set = m_spec.parameter_sets[0];
                m_cont_req.parameter_set = m_spec.parameter_sets[0];
                m_hopf_req.parameter_set = m_spec.parameter_sets[0];
            }
            // Default continuation parameter to "sps" (last entry in dropdown)
            m_cont_param_idx = (int)m_spec.param_names.size();
            m_cont_req.parameter = "sps";
        }
        catch (const std::exception &e) {
            m_spec.error = e.what();
        }
    }

    void ComputePanel::prefillContinuationFromSelection(const ArchiveDocument &doc, const SelectionState &sel)
    {
        if (!sel.hasSelection() || sel.archive_index >= (int)doc.archives().size()) {
            return;
        }
        const auto &arc = doc.archives()[sel.archive_index];
        const auto &br = arc.branches[sel.branch_index];
        if (!arc.info.spec_path.empty() && std::filesystem::exists(arc.info.spec_path)) {
            setModelSpec(arc.info.spec_path);
        }
        m_cont_req.use_from_data = true;
        m_cont_req.from_data_file = arc.filepath;
        m_cont_req.from_branch = br.info.name;
        m_cont_req.from_index = sel.solution_index;
        m_cont_req.standing_wave = (br.info.type == BranchType::standing);
        if (!arc.info.continuation_parameter.empty()) {
            m_cont_req.parameter = arc.info.continuation_parameter;
            if (m_cont_req.parameter == "sps") {
                m_cont_param_idx = (int)m_spec.param_names.size();
            }
            else {
                auto it = std::find(m_spec.param_names.begin(), m_spec.param_names.end(), m_cont_req.parameter);
                if (it != m_spec.param_names.end()) {
                    m_cont_param_idx = (int)(it - m_spec.param_names.begin());
                }
            }
        }
        if (sel.solution_index < (int)br.parameter.size()) {
            const double cur = br.parameter[sel.solution_index];
            const double span = std::max(0.5, std::abs(cur));
            m_cont_req.parmin = std::min(m_cont_req.parmin, cur - span);
            m_cont_req.parmax = std::max(m_cont_req.parmax, cur + span);
        }
        m_requested_tab = (int)ComputeTab::continuation;
    }

    void ComputePanel::prefillHopfFromSelection(const ArchiveDocument &doc, const SelectionState &sel)
    {
        if (!sel.hasSelection() || sel.archive_index >= (int)doc.archives().size()) {
            return;
        }
        const auto &arc = doc.archives()[sel.archive_index];
        const auto &br = arc.branches[sel.branch_index];
        if (!arc.info.spec_path.empty() && std::filesystem::exists(arc.info.spec_path)) {
            setModelSpec(arc.info.spec_path);
        }
        m_hopf_req.source_h5 = arc.filepath;
        m_hopf_req.source_branch = br.info.name;
        m_hopf_req.source_index = sel.solution_index;
        m_hopf_req.resume = (br.info.type == BranchType::modulating);
        m_hopf_req.parameter = arc.info.continuation_parameter;
        if (sel.solution_index < (int)br.parameter.size()) {
            const double cur = br.parameter[sel.solution_index];
            const double span = std::max(0.5, std::abs(cur));
            m_hopf_req.parmin = cur - span;
            m_hopf_req.parmax = cur + span;
        }
        m_requested_tab = (int)ComputeTab::hopf;
    }

    void ComputePanel::prefillTwoParamFromSelection(const ArchiveDocument &doc, const SelectionState &sel)
    {
        if (!sel.hasSelection() || sel.archive_index >= (int)doc.archives().size()) {
            return;
        }
        const auto &arc = doc.archives()[sel.archive_index];
        const auto &br = arc.branches[sel.branch_index];
        if (!arc.info.spec_path.empty() && std::filesystem::exists(arc.info.spec_path)) {
            setModelSpec(arc.info.spec_path);
        }

        m_two_param_req.source_h5 = arc.filepath;
        m_two_param_req.source_branch = br.info.name;
        m_two_param_req.source_index = sel.solution_index;
        m_two_param_req.resume = (br.info.type == BranchType::bifurcation_2p);
        m_two_param_req.parameter_set = arc.info.parameter_set.empty() ? "default" : arc.info.parameter_set;
        m_tp_branch_buf[0] = '\0';

        // Infer bifurcation type
        const char *bif_types[] = { "auto", "fold", "hopf", "pd", "bp" };
        m_two_param_req.bif_type = "auto";
        m_tp_bif_type_idx = 0;
        if (m_two_param_req.resume && !br.info.bifurcation_type.empty()) {
            for (int i = 1; i < 5; i++) {
                if (br.info.bifurcation_type == bif_types[i]) {
                    m_two_param_req.bif_type = bif_types[i];
                    m_tp_bif_type_idx = i;
                    break;
                }
            }
        }
        else if (sel.solution_index < (int)br.solution_type.size()) {
            const SolutionTypes st = (SolutionTypes)br.solution_type[sel.solution_index];
            if (st == SolutionTypes::saddleNode) {
                m_two_param_req.bif_type = "fold";
                m_tp_bif_type_idx = 1;
            }
            else if (st == SolutionTypes::torusPoint) {
                m_two_param_req.bif_type = "hopf";
                m_tp_bif_type_idx = 2;
            }
            else if (st == SolutionTypes::periodDoubling) {
                m_two_param_req.bif_type = "pd";
                m_tp_bif_type_idx = 3;
            }
            else if (st == SolutionTypes::branchPoint) {
                m_two_param_req.bif_type = "bp";
                m_tp_bif_type_idx = 4;
            }
        }

        // Parameter 1 & Parameter 2 defaults
        const std::string p1_name = !br.info.parameter1_name.empty() ? br.info.parameter1_name : arc.info.continuation_parameter;
        m_two_param_req.param1 = "";
        m_tp_param1_idx = 0; // (auto from HDF5)

        std::vector<std::string> all_params = m_spec.param_names;
        all_params.emplace_back("sps");
        if (m_two_param_req.resume && !br.info.parameter2_name.empty()) {
            m_two_param_req.param2 = br.info.parameter2_name;
            auto it = std::find(all_params.begin(), all_params.end(), m_two_param_req.param2);
            if (it != all_params.end()) {
                m_tp_param2_idx = (int)(it - all_params.begin());
            }
            m_two_param_req.bloch_gamma = br.info.bloch_gamma;
        }
        else if (!all_params.empty()) {
            // Pick first model parameter distinct from p1_name
            m_tp_param2_idx = 0;
            for (int i = 0; i < (int)all_params.size(); i++) {
                if (all_params[i] != p1_name) {
                    m_tp_param2_idx = i;
                    break;
                }
            }
            m_two_param_req.param2 = all_params[m_tp_param2_idx];
        }

        if (sel.solution_index < (int)br.parameter.size()) {
            const double cur1 = br.parameter[sel.solution_index];
            const double span1 = std::max(0.5, std::abs(cur1));
            m_two_param_req.p1min = cur1 - span1;
            m_two_param_req.p1max = cur1 + span1;
        }
        if (m_two_param_req.resume && sel.solution_index < (int)br.parameter2.size()) {
            const double cur2 = br.parameter2[sel.solution_index];
            const double span2 = std::max(0.5, std::abs(cur2));
            m_two_param_req.p2min = cur2 - span2;
            m_two_param_req.p2max = cur2 + span2;
        }
        m_requested_tab = (int)ComputeTab::two_param;
    }

    void ComputePanel::prefillPostprocessFromSelection(const ArchiveDocument &doc, const SelectionState &sel)
    {
        if (sel.archive_index >= 0 && sel.archive_index < (int)doc.archives().size()) {
            m_post_archive_idx = sel.archive_index;
            m_post_req.archive_path = doc.archives()[sel.archive_index].filepath;
            m_post_req.branch_names.clear();
            if (sel.branch_index >= 0 && sel.branch_index < (int)doc.archives()[sel.archive_index].branches.size()) {
                m_post_req.branch_names.push_back(doc.archives()[sel.archive_index].branches[sel.branch_index].info.name);
            }
        }
        m_requested_tab = (int)ComputeTab::postprocess;
    }

    void ComputePanel::prefillSimulateFromSelection(const ArchiveDocument &doc, const SelectionState &sel)
    {
        if (sel.archive_index >= 0 && sel.archive_index < (int)doc.archives().size()) {
            m_sim_archive_idx = sel.archive_index;
            m_sim_req.archive_path = doc.archives()[sel.archive_index].filepath;
            if (sel.branch_index >= 0 && sel.branch_index < (int)doc.archives()[sel.archive_index].branches.size()) {
                m_sim_branch_idx = sel.branch_index;
                m_sim_req.branch_name = doc.archives()[sel.archive_index].branches[sel.branch_index].info.name;
            }
            m_sim_req.solution_index = std::max(0, sel.solution_index);
        }
        m_requested_tab = (int)ComputeTab::simulate;
    }

    void ComputePanel::drawModelTab(ComputeBackend &backend, bool &request_browse_model)
    {
        ImGui::SetNextItemWidth(-95.0f);
        if (ImGui::InputText("##spec_path", m_spec_buf, sizeof(m_spec_buf), ImGuiInputTextFlags_EnterReturnsTrue)) {
            setModelSpec(m_spec_buf);
        }
        ImGui::SameLine();
        if (ImGui::Button("Browse...", ImVec2(-1.0f, 0.0f))) {
            request_browse_model = true;
        }

        if (!m_spec.valid) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "Model spec not loaded: %s", m_spec.error.c_str());
            return;
        }

        ImGui::Separator();
        ImGui::Text("Model: %s", m_spec.name.c_str());
        ImGui::SameLine();
        if (m_spec.is_compiled) {
            ImGui::TextColored(ImVec4(0.32f, 0.88f, 0.50f, 1.0f), "[Compiled]");
        }
        else {
            ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.22f, 1.0f), "[Needs Build]");
        }
        ImGui::TextDisabled("States: %zu | Parameters: %zu | L0 = %.4g", m_spec.state_names.size(), m_spec.param_names.size(), m_spec.spatial_period);

        ImGui::InputText("Compiler", m_compiler_buf, sizeof(m_compiler_buf));
        ImGui::Checkbox("Generate source only", &m_build_req.source_only);

        ImGui::BeginDisabled(backend.isRunning());
        if (ImGui::Button("Build Model", ImVec2(-1.0f, 0.0f))) {
            refreshModelCompiledStatus();
            m_build_req.spec_path = m_spec.spec_path;
            m_build_req.compiler = m_compiler_buf;
            if (!m_build_req.source_only && m_spec.is_compiled) {
                // Confirm overwrite in a modal popup instead of blocking on terminal stdin
                m_open_rebuild_modal = true;
            }
            else {
                m_build_req.overwrite = true;
                backend.submitBuild(m_build_req);
            }
        }
        ImGui::EndDisabled();

        if (m_open_rebuild_modal) {
            ImGui::OpenPopup("Confirm Rebuild Model");
            m_open_rebuild_modal = false;
        }

        const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("Confirm Rebuild Model", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("A compiled library for model '%s' already exists.", m_spec.name.c_str());
            ImGui::Text("Do you want to overwrite and recompile it?");
            ImGui::Spacing();
            ImGui::TextDisabled("Target: .cache/models/lib/%s%s", m_spec.name.c_str(), TWIST_LIB_EXT);

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();

            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.45f, 0.12f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.55f, 0.18f, 1.0f));
            if (ImGui::Button("Yes, Rebuild", ImVec2(120.0f, 0.0f))) {
                m_build_req.spec_path = m_spec.spec_path;
                m_build_req.compiler = m_compiler_buf;
                m_build_req.overwrite = true;
                backend.submitBuild(m_build_req);
                ImGui::CloseCurrentPopup();
            }
            ImGui::PopStyleColor(2);
            ImGui::EndPopup();
        }
    }

    void ComputePanel::drawInitializeTab(ComputeBackend &backend)
    {
        if (!m_spec.valid) {
            ImGui::TextDisabled("Select a model JSON spec in the Model tab first.");
            return;
        }

        if (!m_spec.parameter_sets.empty()) {
            m_pset_idx = std::clamp(m_pset_idx, 0, (int)m_spec.parameter_sets.size() - 1);
            if (ImGui::BeginCombo("Parameter Set", m_spec.parameter_sets[m_pset_idx].c_str())) {
                for (int i = 0; i < (int)m_spec.parameter_sets.size(); i++) {
                    if (ImGui::Selectable(m_spec.parameter_sets[i].c_str(), i == m_pset_idx)) {
                        m_pset_idx = i;
                        m_init_req.parameter_set = m_spec.parameter_sets[i];
                        m_cont_req.parameter_set = m_spec.parameter_sets[i];
                    }
                }
                ImGui::EndCombo();
            }
        }

        // Method dropdown
        const auto method_name = std::string(magic_enum::enum_name(m_init_req.method));
        if (ImGui::BeginCombo("Method", method_name.c_str())) {
            for (auto m : magic_enum::enum_values<PreprocessingMethods>()) {
                const auto lbl = std::string(magic_enum::enum_name(m));
                if (ImGui::Selectable(lbl.c_str(), m == m_init_req.method)) {
                    m_init_req.method = m;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::InputDouble("ODE Time (tf_ode)", &m_init_req.tf_ode, 10.0, 100.0, "%.3g");
        ImGui::InputDouble("PDE Time (tf_pde)", &m_init_req.tf_pde, 10.0, 100.0, "%.3g");
        ImGui::InputDouble("Stim Time", &m_init_req.stim_time, 1.0, 10.0, "%.3g");
        ImGui::InputDouble("Stim Duration", &m_init_req.stim_dur, 0.5, 2.0, "%.3g");
        ImGui::InputDouble("Stim Amplitude", &m_init_req.stim_amp, 0.1, 1.0, "%.3g");
        ImGui::InputInt("Spatial Points (Nx)", &m_init_req.nx);
        ImGui::Checkbox("Refine Rest State", &m_init_req.refine_rest_state);
        ImGui::SameLine();
        ImGui::Checkbox("Stop at ODE", &m_init_req.stop_at_ode);

        if (ImGui::CollapsingHeader("Advanced Init Options")) {
            ImGui::InputInt("Collocation Stages (ncol)", &m_init_req.ncol);
            ImGui::InputInt("Min Nodes", &m_init_req.min_nodes);
            ImGui::InputInt("Max Nodes", &m_init_req.max_nodes);
            ImGui::InputDouble("Global Tol (geps)", &m_init_req.geps, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Steady Tol", &m_init_req.steady_tol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Relative Tol (rtol)", &m_init_req.rtol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Absolute Tol (atol)", &m_init_req.atol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Max Time (0=auto)", &m_init_req.max_time, 0.0, 0.0, "%.4g");
            ImGui::InputInt("Max Steps", &m_init_req.max_steps);
            ImGui::InputDouble("Init Speed (0=auto)", &m_init_req.init_speed, 0.0, 0.0, "%.4g");
            ImGui::Checkbox("Disable Spatial AMR (no-adapt)", &m_init_req.no_adapt);
            ImGui::Checkbox("Center Wave", &m_init_req.center_wave);
            ImGui::InputInt("OpenMP Threads (0=auto)", &m_init_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning() || !m_spec.is_compiled);
        if (ImGui::Button("Initialize Wave", ImVec2(-1.0f, 0.0f))) {
            m_init_req.spec_path = m_spec.spec_path;
            backend.submitInitialize(m_init_req);
        }
        ImGui::EndDisabled();
        if (!m_spec.is_compiled) {
            ImGui::TextDisabled("Build the model first in the Model tab.");
        }
    }

    void ComputePanel::drawContinuationTab(ComputeBackend &backend, LiveBranchState &live)
    {
        if (!m_spec.valid) {
            ImGui::TextDisabled("Select a model JSON spec in the Model tab first.");
            return;
        }

        if (!m_spec.parameter_sets.empty()) {
            m_pset_idx = std::clamp(m_pset_idx, 0, (int)m_spec.parameter_sets.size() - 1);
            if (ImGui::BeginCombo("Parameter Set##cont", m_spec.parameter_sets[m_pset_idx].c_str())) {
                for (int i = 0; i < (int)m_spec.parameter_sets.size(); i++) {
                    if (ImGui::Selectable(m_spec.parameter_sets[i].c_str(), i == m_pset_idx)) {
                        m_pset_idx = i;
                        m_cont_req.parameter_set = m_spec.parameter_sets[i];
                    }
                }
                ImGui::EndCombo();
            }
        }

        // Continuation parameter dropdown (model params + sps [+ wave_number])
        std::vector<std::string> cont_params = m_spec.param_names;
        cont_params.emplace_back("sps");
#ifdef TEST_WAVE_NUMBER_PARAM
        cont_params.emplace_back("wave_number");
#endif
        m_cont_param_idx = std::clamp(m_cont_param_idx, 0, (int)cont_params.size() - 1);
        m_cont_req.parameter = cont_params[m_cont_param_idx];
        if (ImGui::BeginCombo("Parameter", cont_params[m_cont_param_idx].c_str())) {
            for (int i = 0; i < (int)cont_params.size(); i++) {
                if (ImGui::Selectable(cont_params[i].c_str(), i == m_cont_param_idx)) {
                    m_cont_param_idx = i;
                    m_cont_req.parameter = cont_params[i];
                }
            }
            ImGui::EndCombo();
        }

        ImGui::Checkbox("Start from selected HDF5 solution", &m_cont_req.use_from_data);
        if (m_cont_req.use_from_data) {
            ImGui::TextDisabled("  Source: %s [%s:%d]", std::filesystem::path(m_cont_req.from_data_file).filename().string().c_str(), m_cont_req.from_branch.c_str(), m_cont_req.from_index);
        }

        ImGui::Checkbox("Backward (-ds)", &m_cont_req.backward);
        ImGui::SameLine();
        ImGui::Checkbox("Standing Wave", &m_cont_req.standing_wave);
        ImGui::Checkbox("Allow Speed Sign Change", &m_cont_req.allow_speed_sign_change);

        ImGui::InputDouble("parmin", &m_cont_req.parmin, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("parmax", &m_cont_req.parmax, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("ds", &m_cont_req.ds, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmin", &m_cont_req.dsmin, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmax", &m_cont_req.dsmax, 0.0, 0.0, "%.3e");
        ImGui::InputText("Tag", m_cont_tag_buf, sizeof(m_cont_tag_buf));
        ImGui::InputText("Branch Name", m_cont_branch_buf, sizeof(m_cont_branch_buf));

        if (ImGui::CollapsingHeader("Advanced Solver Options##cont")) {
            ImGui::InputInt("Collocation Stages (ncol)", &m_cont_req.ncol);
            ImGui::InputDouble("Newton Tol (solve-tol)", &m_cont_req.solve_tol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Adapt Tol (solve-geps)", &m_cont_req.solve_geps, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Min Damping (solve-min-damp)", &m_cont_req.solve_min_damp, 0.0, 0.0, "%.2e");
            ImGui::InputInt("Max Newton Iters", &m_cont_req.solve_max_iter);
            ImGui::InputInt("Init Adapt Passes (nadapt)", &m_cont_req.solve_nadapt);
            ImGui::InputInt("Min Nodes##cont", &m_cont_req.solve_min_nodes);
            ImGui::InputInt("Max Nodes (-1=auto)##cont", &m_cont_req.solve_max_nodes);
            ImGui::Checkbox("Allow Mesh Adaptation", &m_cont_req.allow_mesh_adaptation);
            const auto ls_name = std::string(magic_enum::enum_name(m_cont_req.linear_solver));
            if (ImGui::BeginCombo("Linear Solver", ls_name.c_str())) {
                for (auto ls : magic_enum::enum_values<LinearSolver>()) {
                    const auto lbl = std::string(magic_enum::enum_name(ls));
                    if (ImGui::Selectable(lbl.c_str(), ls == m_cont_req.linear_solver)) {
                        m_cont_req.linear_solver = ls;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::InputText("Output Prefix##cont", m_cont_prefix_buf, sizeof(m_cont_prefix_buf));
            ImGui::InputInt("Repeat Wave (add-bumps)", &m_cont_req.add_bumps);
            m_cont_req.add_bumps = std::max(0, m_cont_req.add_bumps);
            ImGui::InputInt("OpenMP Threads (0=auto)##cont", &m_cont_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning() || !m_spec.is_compiled);
        if (ImGui::Button("Run Continuation", ImVec2(-1.0f, 0.0f))) {
            m_cont_req.spec_path = m_spec.spec_path;
            m_cont_req.tag = m_cont_tag_buf;
            m_cont_req.prefix = m_cont_prefix_buf;
            m_cont_req.branch_name = m_cont_branch_buf;
            live.clear();
            live.active = true;
            live.branch_type = m_cont_req.standing_wave ? BranchType::standing : BranchType::periodic;
            live.label = fmt::format("{} ({})", m_spec.name, m_cont_req.parameter);
            backend.submitContinuation(m_cont_req);
        }
        ImGui::EndDisabled();
    }

    void ComputePanel::drawHopfTab(ComputeBackend &backend, LiveBranchState &live)
    {
        if (!m_spec.valid) {
            ImGui::TextDisabled("Select a model JSON spec in the Model tab first.");
            return;
        }
        if (m_hopf_req.source_h5.empty()) {
            ImGui::TextWrapped("Select a Hopf bifurcation point (H) or modulating branch in the Explorer and click 'Branch Hopf From Here' / 'Resume Hopf From Here'.");
            return;
        }

        ImGui::Text("Source: %s", std::filesystem::path(m_hopf_req.source_h5).filename().string().c_str());
        ImGui::TextDisabled("Branch: %s | Index: %d | Mode: %s", m_hopf_req.source_branch.c_str(), m_hopf_req.source_index, m_hopf_req.resume ? "Resume" : "Branch Off Hopf");

        ImGui::InputDouble("parmin##hopf", &m_hopf_req.parmin, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("parmax##hopf", &m_hopf_req.parmax, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("ds##hopf", &m_hopf_req.ds, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmin##hopf", &m_hopf_req.dsmin, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmax##hopf", &m_hopf_req.dsmax, 0.0, 0.0, "%.3e");
        ImGui::InputInt("Max Steps##hopf", &m_hopf_req.max_steps);
        ImGui::InputTextWithHint("Branch Name##hopf", "(auto)", m_hopf_branch_buf, sizeof(m_hopf_branch_buf));

        if (ImGui::CollapsingHeader("Advanced Hopf Options")) {
            // Optional parameter override (index 0 = auto-infer)
            std::vector<std::string> hopf_params = { "(auto from HDF5)" };
            for (const auto &pn : m_spec.param_names) {
                hopf_params.push_back(pn);
            }
            hopf_params.emplace_back("sps");
            m_hopf_param_idx = std::clamp(m_hopf_param_idx, 0, (int)hopf_params.size() - 1);
            if (ImGui::BeginCombo("Parameter Override##hopf", hopf_params[m_hopf_param_idx].c_str())) {
                for (int i = 0; i < (int)hopf_params.size(); i++) {
                    if (ImGui::Selectable(hopf_params[i].c_str(), i == m_hopf_param_idx)) {
                        m_hopf_param_idx = i;
                        m_hopf_req.parameter = (i == 0) ? "" : hopf_params[i];
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::InputInt("Spatial Stages (ncol, 0=auto)", &m_hopf_req.ncol);
            ImGui::InputInt("Temporal Elements (nt)", &m_hopf_req.nt);
            ImGui::InputInt("Temporal Stages (ncol-time)", &m_hopf_req.ncol_time);
            m_hopf_req.ncol_time = std::clamp(m_hopf_req.ncol_time, 2, (int)Modulating::MAX_RADAU_STAGES);
            ImGui::InputDouble("Space-Time Tol (geps)", &m_hopf_req.geps, 0.0, 0.0, "%.2e");
            ImGui::Checkbox("Adaptive Space-Time Mesh", &m_hopf_req.allow_adapt);
            ImGui::InputInt("Min Spatial Nodes##hopf", &m_hopf_req.min_nodes);
            ImGui::InputInt("Max Spatial Nodes##hopf", &m_hopf_req.max_nodes);
            ImGui::InputInt("Min Temporal Elements (min-nt)", &m_hopf_req.min_nt);
            ImGui::InputInt("Max Temporal Elements (max-nt)", &m_hopf_req.max_nt);

            const auto pc_name = std::string(magic_enum::enum_name(m_hopf_req.precond));
            if (ImGui::BeginCombo("Preconditioner", pc_name.c_str())) {
                for (auto pc : magic_enum::enum_values<HopfPrecondOption>()) {
                    const auto lbl = std::string(magic_enum::enum_name(pc));
                    if (ImGui::Selectable(lbl.c_str(), pc == m_hopf_req.precond)) {
                        m_hopf_req.precond = pc;
                    }
                }
                ImGui::EndCombo();
            }
            const auto os_name = std::string(magic_enum::enum_name(m_hopf_req.outer_solver));
            if (ImGui::BeginCombo("Outer Krylov Solver", os_name.c_str())) {
                for (auto os : magic_enum::enum_values<Krylov::KrylovMethod>()) {
                    const auto lbl = std::string(magic_enum::enum_name(os));
                    if (ImGui::Selectable(lbl.c_str(), os == m_hopf_req.outer_solver)) {
                        m_hopf_req.outer_solver = os;
                    }
                }
                ImGui::EndCombo();
            }
            const auto lsv_name = std::string(magic_enum::enum_name(m_hopf_req.local_solver));
            if (ImGui::BeginCombo("Local Stage Solver", lsv_name.c_str())) {
                for (auto lsv : magic_enum::enum_values<HopfLocalSolverOption>()) {
                    const auto lbl = std::string(magic_enum::enum_name(lsv));
                    if (ImGui::Selectable(lbl.c_str(), lsv == m_hopf_req.local_solver)) {
                        m_hopf_req.local_solver = lsv;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::InputInt("GMRES Restart Dim", &m_hopf_req.gmres_dim);
            ImGui::InputInt("Shooting Windows (0=auto)", &m_hopf_req.windows);
            ImGui::InputInt("Direct Lag Refresh", &m_hopf_req.direct_lag);
            ImGui::InputInt("Krylov Recycle k", &m_hopf_req.recycle_k);
            ImGui::InputText("Tag##hopf", m_hopf_tag_buf, sizeof(m_hopf_tag_buf));
            ImGui::InputText("Output Prefix##hopf", m_hopf_prefix_buf, sizeof(m_hopf_prefix_buf));
            ImGui::InputInt("OpenMP Threads (0=auto)##hopf", &m_hopf_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning());
        if (ImGui::Button("Run Hopf Continuation", ImVec2(-1.0f, 0.0f))) {
            m_hopf_req.spec_path = m_spec.spec_path;
            m_hopf_req.tag = m_hopf_tag_buf;
            m_hopf_req.prefix = m_hopf_prefix_buf;
            m_hopf_req.branch_name = m_hopf_branch_buf;
            live.clear();
            live.active = true;
            live.branch_type = BranchType::modulating;
            live.label = fmt::format("Hopf {}", m_spec.name);
            backend.submitHopf(m_hopf_req);
        }
        ImGui::EndDisabled();
    }

    void ComputePanel::drawTwoParamTab(ComputeBackend &backend, LiveBranchState &live)
    {
        if (!m_spec.valid) {
            ImGui::TextDisabled("Select a model JSON spec in the Model tab first.");
            return;
        }
        if (m_two_param_req.source_h5.empty()) {
            ImGui::TextWrapped("Select a codimension-1 bifurcation point (SN, H, BP, PD) on a periodic branch—or a point on an existing two-parameter branch—in the Explorer and click 'Two-Param From Here' / 'Resume Two-Param From Here'.");
            return;
        }

        ImGui::Text("Source: %s", std::filesystem::path(m_two_param_req.source_h5).filename().string().c_str());
        ImGui::TextDisabled("Branch: %s | Index: %d | Mode: %s", m_two_param_req.source_branch.c_str(), m_two_param_req.source_index, m_two_param_req.resume ? "Resume 2P" : "Start 2P Curve");

        static const char *bif_types[] = { "auto", "fold", "hopf", "pd", "bp" };
        static const char *bif_labels[] = { "auto (infer from point)", "fold (LP / Saddle-Node)", "hopf (H / Torus)", "pd (Period-Doubling)", "bp (Branch Point)" };
        m_tp_bif_type_idx = std::clamp(m_tp_bif_type_idx, 0, 4);
        if (ImGui::BeginCombo("Bifurcation Type##2p", bif_labels[m_tp_bif_type_idx])) {
            for (int i = 0; i < 5; i++) {
                if (ImGui::Selectable(bif_labels[i], i == m_tp_bif_type_idx)) {
                    m_tp_bif_type_idx = i;
                    m_two_param_req.bif_type = bif_types[i];
                }
            }
            ImGui::EndCombo();
        }

        // Parameter 2 dropdown (all model params + sps)
        std::vector<std::string> all_params = m_spec.param_names;
        all_params.emplace_back("sps");
        if (!all_params.empty()) {
            m_tp_param2_idx = std::clamp(m_tp_param2_idx, 0, (int)all_params.size() - 1);
            if (m_two_param_req.param2.empty()) {
                m_two_param_req.param2 = all_params[m_tp_param2_idx];
            }
            if (ImGui::BeginCombo("Parameter 2##2p", all_params[m_tp_param2_idx].c_str())) {
                for (int i = 0; i < (int)all_params.size(); i++) {
                    if (ImGui::Selectable(all_params[i].c_str(), i == m_tp_param2_idx)) {
                        m_tp_param2_idx = i;
                        m_two_param_req.param2 = all_params[i];
                    }
                }
                ImGui::EndCombo();
            }
        }

        ImGui::InputDouble("p1min##2p", &m_two_param_req.p1min, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("p1max##2p", &m_two_param_req.p1max, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("p2min##2p", &m_two_param_req.p2min, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("p2max##2p", &m_two_param_req.p2max, 0.0, 0.0, "%.6g");
        ImGui::InputDouble("ds##2p", &m_two_param_req.ds, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmin##2p", &m_two_param_req.dsmin, 0.0, 0.0, "%.3e");
        ImGui::InputDouble("dsmax##2p", &m_two_param_req.dsmax, 0.0, 0.0, "%.3e");
        ImGui::InputInt("Max Steps##2p", &m_two_param_req.max_steps);
        m_two_param_req.max_steps = std::max(1, m_two_param_req.max_steps);

        ImGui::Checkbox("Forward##2p", &m_two_param_req.forward);
        ImGui::SameLine();
        ImGui::Checkbox("Backward##2p", &m_two_param_req.backward);
        ImGui::InputTextWithHint("Branch Name##2p", "(auto)", m_tp_branch_buf, sizeof(m_tp_branch_buf));

        if (ImGui::CollapsingHeader("Advanced Two-Param Options")) {
            // Optional Parameter 1 override (index 0 = auto from HDF5)
            std::vector<std::string> p1_params = { "(auto from HDF5)" };
            for (const auto &pn : all_params) {
                p1_params.push_back(pn);
            }
            m_tp_param1_idx = std::clamp(m_tp_param1_idx, 0, (int)p1_params.size() - 1);
            if (ImGui::BeginCombo("Parameter 1 Override##2p", p1_params[m_tp_param1_idx].c_str())) {
                for (int i = 0; i < (int)p1_params.size(); i++) {
                    if (ImGui::Selectable(p1_params[i].c_str(), i == m_tp_param1_idx)) {
                        m_tp_param1_idx = i;
                        m_two_param_req.param1 = (i == 0) ? "" : p1_params[i];
                    }
                }
                ImGui::EndCombo();
            }

            if (m_two_param_req.bif_type == "hopf" || m_two_param_req.bif_type == "auto") {
                ImGui::InputDouble("Bloch gamma (Hopf)", &m_two_param_req.bloch_gamma, 0.0, 0.0, "%.4g");
            }
            ImGui::InputDouble("Newton Tol##2p", &m_two_param_req.solve_tol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Mesh Error Tol (geps)##2p", &m_two_param_req.solve_geps, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Min Damping##2p", &m_two_param_req.min_damp, 0.0, 0.0, "%.2e");
            ImGui::InputInt("Max Newton Iters##2p", &m_two_param_req.max_iter);
            ImGui::InputInt("Min Nodes##2p", &m_two_param_req.min_nodes);
            ImGui::InputInt("Max Nodes##2p", &m_two_param_req.max_nodes);
            ImGui::Checkbox("Adaptive Spatial Mesh##2p", &m_two_param_req.allow_adapt);
            ImGui::Checkbox("Monitor Codim-2 Points##2p", &m_two_param_req.detect_codim2);
            ImGui::Checkbox("Allow Wave Speed Sign Change##2p", &m_two_param_req.allow_speed_sign_change);
            ImGui::InputText("Tag##2p", m_tp_tag_buf, sizeof(m_tp_tag_buf));
            ImGui::InputText("Output Prefix##2p", m_tp_prefix_buf, sizeof(m_tp_prefix_buf));
            ImGui::InputInt("OpenMP Threads (0=auto)##2p", &m_two_param_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning() || !m_spec.is_compiled);
        const char *btn_lbl = m_two_param_req.resume ? "Resume Two-Param Continuation" : "Run Two-Param Continuation";
        if (ImGui::Button(btn_lbl, ImVec2(-1.0f, 0.0f))) {
            m_two_param_req.spec_path = m_spec.spec_path;
            m_two_param_req.tag = m_tp_tag_buf;
            m_two_param_req.prefix = m_tp_prefix_buf;
            m_two_param_req.branch_name = m_tp_branch_buf;
            live.clear();
            live.active = true;
            live.branch_type = BranchType::bifurcation_2p;
            live.label = fmt::format("2P {} ({})", m_two_param_req.bif_type, m_two_param_req.param2);
            backend.submitTwoParam(m_two_param_req);
        }
        ImGui::EndDisabled();
    }

    void ComputePanel::drawPostprocessTab(ComputeBackend &backend, const ArchiveDocument &doc)
    {
        if (doc.archives().empty()) {
            ImGui::TextDisabled("Open a continuation HDF5 archive first.");
            return;
        }

        m_post_archive_idx = std::clamp(m_post_archive_idx, 0, (int)doc.archives().size() - 1);
        const auto &arc = doc.archives()[m_post_archive_idx];
        m_post_req.archive_path = arc.filepath;

        if (ImGui::BeginCombo("Archive##post", arc.display_name.c_str())) {
            for (int i = 0; i < (int)doc.archives().size(); i++) {
                if (ImGui::Selectable(doc.archives()[i].display_name.c_str(), i == m_post_archive_idx)) {
                    m_post_archive_idx = i;
                    m_post_req.archive_path = doc.archives()[i].filepath;
                    m_post_req.branch_names.clear();
                }
            }
            ImGui::EndCombo();
        }

        ImGui::Checkbox("Compute Spectra (steady/pulse)", &m_post_req.compute_spectrum);
        ImGui::Checkbox("Compute Floquet (modulating)", &m_post_req.compute_floquet);
        ImGui::Checkbox("Locate Bifurcations", &m_post_req.compute_bifurcations);

        if (m_post_req.compute_bifurcations) {
            ImGui::Indent();
            ImGui::Checkbox("Saddle-Node (SN)", &m_post_req.bif_saddle);
            ImGui::SameLine();
            ImGui::Checkbox("Hopf (H)", &m_post_req.bif_hopf);
            ImGui::Checkbox("Branch Point (BP)", &m_post_req.bif_branch);
            ImGui::SameLine();
            ImGui::Checkbox("Period-Doubling (PD)", &m_post_req.bif_pd);
            ImGui::Checkbox("Standing Wave (SW)", &m_post_req.bif_standing);
            ImGui::Unindent();
        }

        const auto strat_name = std::string(magic_enum::enum_name(m_post_req.strategy));
        if (ImGui::BeginCombo("Spectrum Strategy", strat_name.c_str())) {
            for (auto s : magic_enum::enum_values<SpectrumStrategy>()) {
                const auto lbl = std::string(magic_enum::enum_name(s));
                if (ImGui::Selectable(lbl.c_str(), s == m_post_req.strategy)) {
                    m_post_req.strategy = s;
                }
            }
            ImGui::EndCombo();
        }

        bool force_recompute = (m_post_req.policy == ExistingDataPolicy::force);
        if (ImGui::Checkbox("Force recompute existing spectra/Floquet", &force_recompute)) {
            m_post_req.policy = force_recompute ? ExistingDataPolicy::force : ExistingDataPolicy::skip_existing;
        }
        ImGui::Checkbox("Low-memory mode (sequential)", &m_post_req.less_memory);

        if (ImGui::CollapsingHeader("Advanced Postprocess Options")) {
            // Optional per-branch restriction
            if (arc.branches.size() > 1) {
                ImGui::TextDisabled("Target Branches (leave all unchecked for all):");
                for (const auto &br : arc.branches) {
                    auto it = std::find(m_post_req.branch_names.begin(), m_post_req.branch_names.end(), br.info.name);
                    bool checked = (it != m_post_req.branch_names.end());
                    if (ImGui::Checkbox(br.info.name.c_str(), &checked)) {
                        if (checked && it == m_post_req.branch_names.end()) {
                            m_post_req.branch_names.push_back(br.info.name);
                        }
                        else if (!checked && it != m_post_req.branch_names.end()) {
                            m_post_req.branch_names.erase(it);
                        }
                    }
                }
            }
            ImGui::InputInt("OpenMP Threads (0=auto)##post", &m_post_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning());
        if (ImGui::Button("Run Postprocess", ImVec2(-1.0f, 0.0f))) {
            backend.submitPostprocess(m_post_req);
        }
        ImGui::EndDisabled();
    }

    void ComputePanel::drawSimulateTab(ComputeBackend &backend, const ArchiveDocument &doc)
    {
        if (doc.archives().empty()) {
            ImGui::TextDisabled("Open a continuation HDF5 archive first.");
            return;
        }

        m_sim_archive_idx = std::clamp(m_sim_archive_idx, 0, (int)doc.archives().size() - 1);
        const auto &arc = doc.archives()[m_sim_archive_idx];
        m_sim_req.archive_path = arc.filepath;

        if (ImGui::BeginCombo("Archive##sim", arc.display_name.c_str())) {
            for (int i = 0; i < (int)doc.archives().size(); i++) {
                if (ImGui::Selectable(doc.archives()[i].display_name.c_str(), i == m_sim_archive_idx)) {
                    m_sim_archive_idx = i;
                    m_sim_branch_idx = 0;
                }
            }
            ImGui::EndCombo();
        }

        if (!arc.branches.empty()) {
            m_sim_branch_idx = std::clamp(m_sim_branch_idx, 0, (int)arc.branches.size() - 1);
            const auto &br = arc.branches[m_sim_branch_idx];
            m_sim_req.branch_name = br.info.name;
            if (ImGui::BeginCombo("Branch##sim", br.info.name.c_str())) {
                for (int i = 0; i < (int)arc.branches.size(); i++) {
                    if (ImGui::Selectable(arc.branches[i].info.name.c_str(), i == m_sim_branch_idx)) {
                        m_sim_branch_idx = i;
                        m_sim_req.branch_name = arc.branches[i].info.name;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::InputInt("Solution Index##sim", &m_sim_req.solution_index);
            m_sim_req.solution_index = std::clamp(m_sim_req.solution_index, 0, std::max(0, (int)br.info.nsolutions - 1));
        }

        const auto meth_name = std::string(magic_enum::enum_name(m_sim_req.method));
        if (ImGui::BeginCombo("Integrator##sim", meth_name.c_str())) {
            for (auto m : magic_enum::enum_values<SimulationMethods>()) {
                const auto lbl = std::string(magic_enum::enum_name(m));
                if (ImGui::Selectable(lbl.c_str(), m == m_sim_req.method)) {
                    m_sim_req.method = m;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::Checkbox("Override end time", &m_sim_req.override_time);
        if (m_sim_req.override_time) {
            ImGui::InputDouble("End Time (t_end)", &m_sim_req.time_end, 10.0, 50.0, "%.4g");
        }
        else {
            ImGui::InputDouble("Ring Loops (nloops)", &m_sim_req.nloops, 0.5, 1.0, "%.3g");
        }
        ImGui::InputInt("Spatial Samples (nspace)", &m_sim_req.nspace);
        ImGui::InputInt("Temporal Samples (nsample)", &m_sim_req.nsample);
        ImGui::InputDouble("Perturbation (vscale)", &m_sim_req.vscale, 0.01, 0.1, "%.3g");
        ImGui::InputText("Save HDF5 Path", m_sim_save_buf, sizeof(m_sim_save_buf));

        if (ImGui::CollapsingHeader("Advanced Simulation Options")) {
            ImGui::InputDouble("atol", &m_sim_req.atol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("rtol", &m_sim_req.rtol, 0.0, 0.0, "%.2e");
            ImGui::InputDouble("Spatial Tol (xeps)", &m_sim_req.xeps, 0.0, 0.0, "%.2e");
            ImGui::Checkbox("Adaptive Spatial Mesh", &m_sim_req.adaptive_mesh);
            ImGui::InputInt("OpenMP Threads (0=auto)##sim", &m_sim_req.nthreads);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(backend.isRunning());
        if (ImGui::Button("Run Simulation", ImVec2(-1.0f, 0.0f))) {
            m_sim_req.save_path = m_sim_save_buf;
            backend.submitSimulate(m_sim_req);
        }
        ImGui::EndDisabled();
    }

    bool ComputePanel::draw(ComputeBackend &backend, const ArchiveDocument &doc, const SelectionState &sel, LiveBranchState &live)
    {
        (void)sel;
        bool request_browse_model = false;

        if (!ImGui::Begin("Compute & Workflows")) {
            ImGui::End();
            return false;
        }

        if (ImGui::BeginTabBar("##compute_tabs")) {
            auto tab_flags = [&](ComputeTab t) -> ImGuiTabItemFlags { return (m_requested_tab == (int)t) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None; };

            if (ImGui::BeginTabItem("Model", nullptr, tab_flags(ComputeTab::model))) {
                drawModelTab(backend, request_browse_model);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Initialize", nullptr, tab_flags(ComputeTab::initialize))) {
                drawInitializeTab(backend);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Continuation", nullptr, tab_flags(ComputeTab::continuation))) {
                drawContinuationTab(backend, live);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Hopf", nullptr, tab_flags(ComputeTab::hopf))) {
                drawHopfTab(backend, live);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Two-Param", nullptr, tab_flags(ComputeTab::two_param))) {
                drawTwoParamTab(backend, live);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Postprocess", nullptr, tab_flags(ComputeTab::postprocess))) {
                drawPostprocessTab(backend, doc);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Simulate", nullptr, tab_flags(ComputeTab::simulate))) {
                drawSimulateTab(backend, doc);
                ImGui::EndTabItem();
            }
            m_requested_tab = -1;
            ImGui::EndTabBar();
        }

        ImGui::End();
        return request_browse_model;
    }
} // namespace TWIST::Gui
