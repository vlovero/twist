#include "gui/gui_app.h"
#include "cli/cli.h"
#include "fmt/core.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "imgui_internal.h"
#include "implot.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <filesystem>

namespace TWIST::Gui
{
    namespace
    {
        void glfw_error_callback(int error, const char *description)
        {
            fmt::println(stderr, "[GLFW Error {}]: {}", error, description ? description : "(unknown)");
        }
    } // namespace

    GuiApp::GuiApp() : m_backend(std::make_unique<LocalBackend>())
    {
    }

    GuiApp::~GuiApp()
    {
        m_backend.reset();
        if (m_window) {
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImPlot::DestroyContext();
            ImGui::DestroyContext();
            glfwDestroyWindow(m_window);
            glfwTerminate();
            m_window = nullptr;
        }
    }

    void GuiApp::applyTheme(ThemeMode mode)
    {
        m_theme = mode;
        if (mode == ThemeMode::dark) {
            ImGui::StyleColorsDark();
            ImPlot::StyleColorsDark();
            ImGuiStyle &style = ImGui::GetStyle();
            style.WindowRounding = 4.0f;
            style.FrameRounding = 3.0f;
            style.TabRounding = 3.0f;
            style.ScrollbarRounding = 4.0f;
            style.GrabRounding = 3.0f;
            style.WindowPadding = ImVec2(8.0f, 8.0f);
            style.FramePadding = ImVec2(6.0f, 4.0f);
            style.ItemSpacing = ImVec2(7.0f, 5.0f);
            ImVec4 *c = style.Colors;
            c[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.12f, 0.14f, 1.00f);
            c[ImGuiCol_Header] = ImVec4(0.22f, 0.36f, 0.56f, 0.70f);
            c[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.44f, 0.68f, 0.85f);
            c[ImGuiCol_Tab] = ImVec4(0.15f, 0.17f, 0.20f, 1.00f);
            c[ImGuiCol_TabHovered] = ImVec4(0.26f, 0.44f, 0.68f, 0.90f);
            c[ImGuiCol_TabSelected] = ImVec4(0.22f, 0.38f, 0.60f, 1.00f);
        }
        else {
            ImGui::StyleColorsLight();
            ImPlot::StyleColorsLight();
            ImGuiStyle &style = ImGui::GetStyle();
            style.WindowRounding = 4.0f;
            style.FrameRounding = 3.0f;
            style.TabRounding = 3.0f;
        }
    }

    bool GuiApp::init(const std::vector<std::string> &initial_files)
    {
        glfwSetErrorCallback(glfw_error_callback);
        if (!glfwInit()) {
            fmt::println(stderr, "Failed to initialize GLFW.");
            return false;
        }

#ifdef __APPLE__
        const char *glsl_version = "#version 150";
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#else
        const char *glsl_version = "#version 130";
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
#endif
        glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);

        m_window = glfwCreateWindow(1480, 920, "TWIST — Traveling Wave Investigation Software Tool", nullptr, nullptr);
        if (!m_window) {
            fmt::println(stderr, "Failed to create GLFW OpenGL window.");
            glfwTerminate();
            return false;
        }

        glfwMakeContextCurrent(m_window);
        glfwSwapInterval(1); // VSync

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImPlot::CreateContext();

        ImGuiIO &io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

        // Persist workspace layout in .cache/gui/imgui.ini
        std::error_code ec;
        std::filesystem::create_directories(".cache/gui", ec);
        m_ini_path = ".cache/gui/imgui.ini";
        io.IniFilename = m_ini_path.c_str();
        m_layout_initialized = std::filesystem::exists(m_ini_path, ec);

        // Apply HiDPI scaling cleanly
        float xscale = 1.0f;
        float yscale = 1.0f;
        glfwGetWindowContentScale(m_window, &xscale, &yscale);
        const float dpi_scale = std::max(1.0f, std::max(xscale, yscale));
        if (dpi_scale > 1.01f) {
            ImFontConfig cfg;
            cfg.SizePixels = 13.0f * dpi_scale;
            io.Fonts->AddFontDefault(&cfg);
            io.FontGlobalScale = 1.0f / dpi_scale;
        }

        applyTheme(ThemeMode::dark);

        ImGui_ImplGlfw_InitForOpenGL(m_window, true);
        ImGui_ImplOpenGL3_Init(glsl_version);

        m_console.addLog(fmt::format("TWIST GUI v{}.{}.{} ready.", TWIST_VERSION_MAJOR, TWIST_VERSION_MINOR, TWIST_VERSION_PATCH), false);
        for (const auto &path : initial_files) {
            openPathFromCliOrDialog(path);
        }
        return true;
    }

    void GuiApp::buildDefaultDockLayout(unsigned int dockspace_id)
    {
        ImGui::DockBuilderRemoveNode(dockspace_id);
        ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspace_id, ImGui::GetMainViewport()->WorkSize);

        ImGuiID dock_main = dockspace_id;
        ImGuiID dock_left = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Left, 0.24f, nullptr, &dock_main);
        ImGuiID dock_bottom = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Down, 0.20f, nullptr, &dock_main);
        ImGuiID dock_right = ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Right, 0.36f, nullptr, &dock_main);

        ImGuiID dock_left_bottom = ImGui::DockBuilderSplitNode(dock_left, ImGuiDir_Down, 0.50f, nullptr, &dock_left);
        ImGuiID dock_right_bottom = ImGui::DockBuilderSplitNode(dock_right, ImGuiDir_Down, 0.42f, nullptr, &dock_right);

        ImGui::DockBuilderDockWindow("Explorer & Inspector", dock_left);
        ImGui::DockBuilderDockWindow("Compute & Workflows", dock_left_bottom);
        ImGui::DockBuilderDockWindow("Dispersion / Bifurcation Diagram", dock_main);
        ImGui::DockBuilderDockWindow("Wave Profile & Kymograph", dock_right);
        ImGui::DockBuilderDockWindow("Spectrum & Floquet Plane", dock_right_bottom);
        ImGui::DockBuilderDockWindow("Progress & Console", dock_bottom);
        ImGui::DockBuilderFinish(dockspace_id);
    }

    void GuiApp::openPathFromCliOrDialog(const std::string &path)
    {
        if (path.empty()) {
            return;
        }
        const std::string ext = std::filesystem::path(path).extension().string();
        if (ext == ".json") {
            m_compute.setModelSpec(path);
            m_console.addLog(fmt::format("Loaded model spec '{}'", path), false);
            return;
        }

        std::string err;
        const int idx = m_doc.openArchive(path, &err);
        if (idx >= 0) {
            m_console.addLog(fmt::format("Opened archive '{}' ({} branch(es))", path, m_doc.archives()[idx].branches.size()), false);
            if (!m_doc.archives()[idx].branches.empty() && m_doc.archives()[idx].branches[0].info.nsolutions > 0) {
                m_selection.archive_index = idx;
                m_selection.branch_index = 0;
                m_selection.solution_index = 0;
            }
            m_dispersion.requestAutoFit();
        }
        else {
            // Try loading as a simulation HDF5 file
            SimulationData sim;
            std::string sim_err;
            if (ArchiveDocument::loadSimulationFile(path, sim, &sim_err)) {
                m_sim = std::move(sim);
                m_profile.selectSimulationTab();
                m_console.addLog(fmt::format("Opened simulation '{}'", path), false);
            }
            else {
                m_console.addLog(err.empty() ? sim_err : err, true);
            }
        }
    }

    void GuiApp::drawMenuBar()
    {
        if (!ImGui::BeginMainMenuBar()) {
            return;
        }
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Open HDF5 Archive...", "Ctrl/Cmd+O")) {
                m_file_browser.open(FileBrowserMode::open_archive, "Open HDF5 Archive", { ".h5", ".hdf5" }, ".cache/continuation_data");
            }
            if (ImGui::MenuItem("Open Model Spec (.json)...")) {
                m_file_browser.open(FileBrowserMode::open_model_spec, "Open Model Spec", { ".json" }, "example_models");
            }
            if (ImGui::MenuItem("Reload All Archives", "Ctrl/Cmd+R")) {
                for (int i = 0; i < (int)m_doc.archives().size(); i++) {
                    m_doc.reloadArchive(i);
                }
                validateSelection();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Quit", "Ctrl/Cmd+Q")) {
                glfwSetWindowShouldClose(m_window, GLFW_TRUE);
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("View")) {
            if (ImGui::MenuItem("Dark Theme", nullptr, m_theme == ThemeMode::dark)) {
                applyTheme(ThemeMode::dark);
            }
            if (ImGui::MenuItem("Light Theme", nullptr, m_theme == ThemeMode::light)) {
                applyTheme(ThemeMode::light);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Reset Workspace Layout")) {
                m_reset_layout = true;
            }
            if (ImGui::MenuItem("Fit Dispersion View")) {
                m_dispersion.requestAutoFit();
            }
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Help")) {
            if (ImGui::MenuItem("Keyboard Shortcuts")) {
                m_show_shortcuts_modal = true;
            }
            if (ImGui::MenuItem("About TWIST")) {
                m_show_about_modal = true;
            }
            ImGui::EndMenu();
        }
        ImGui::EndMainMenuBar();
    }

    void GuiApp::handleShortcuts()
    {
        const ImGuiIO &io = ImGui::GetIO();
        if (io.WantTextInput) {
            return;
        }

        const bool mod = io.KeyCtrl || io.KeySuper;
        if (mod && ImGui::IsKeyPressed(ImGuiKey_O, false)) {
            m_file_browser.open(FileBrowserMode::open_archive, "Open HDF5 Archive", { ".h5", ".hdf5" }, ".cache/continuation_data");
        }
        if (mod && ImGui::IsKeyPressed(ImGuiKey_R, false)) {
            for (int i = 0; i < (int)m_doc.archives().size(); i++) {
                m_doc.reloadArchive(i);
            }
            validateSelection();
        }
        if (mod && ImGui::IsKeyPressed(ImGuiKey_Q, false)) {
            glfwSetWindowShouldClose(m_window, GLFW_TRUE);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && m_backend->isRunning()) {
            m_backend->requestCancel();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) {
            m_profile.togglePlayback();
        }

        // Step through solutions along selected branch (XPPAUT-like keyboard navigation)
        if (m_selection.hasSelection() && m_selection.archive_index < (int)m_doc.archives().size()) {
            const auto &arc = m_doc.archives()[m_selection.archive_index];
            if (m_selection.branch_index < (int)arc.branches.size()) {
                const int max_idx = std::max(0, (int)arc.branches[m_selection.branch_index].info.nsolutions - 1);
                const int step = io.KeyShift ? 10 : 1;
                if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true)) {
                    m_selection.solution_index = std::max(0, m_selection.solution_index - step);
                }
                if (ImGui::IsKeyPressed(ImGuiKey_RightArrow, true)) {
                    m_selection.solution_index = std::min(max_idx, m_selection.solution_index + step);
                }
            }
        }
    }

    void GuiApp::validateSelection()
    {
        if (!m_selection.hasSelection()) {
            return;
        }
        if (m_selection.archive_index < 0 || m_selection.archive_index >= (int)m_doc.archives().size()) {
            m_selection.clear();
            return;
        }
        const auto &arc = m_doc.archives()[m_selection.archive_index];
        if (m_selection.branch_index < 0 || m_selection.branch_index >= (int)arc.branches.size()) {
            m_selection.clear();
            return;
        }
        const int nsol = (int)arc.branches[m_selection.branch_index].info.nsolutions;
        if (nsol <= 0) {
            m_selection.clear();
            return;
        }
        m_selection.solution_index = std::clamp(m_selection.solution_index, 0, nsol - 1);
    }

    void GuiApp::drawConfirmDeleteModal()
    {
        if (m_open_delete_modal) {
            ImGui::OpenPopup("Confirm Delete");
            m_open_delete_modal = false;
        }

        const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("Confirm Delete", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            if (m_pending_delete.kind == DeleteTargetKind::solution) {
                ImGui::Text("Are you sure you want to permanently delete solution #%d", m_pending_delete.solution_index);
                ImGui::Text("from branch '%s' in '%s'?", m_pending_delete.branch_name.c_str(), m_pending_delete.archive_name.c_str());
                ImGui::Spacing();
                ImGui::TextDisabled("Remaining solutions will be renumbered and the HDF5 file updated on disk.");
            }
            else if (m_pending_delete.kind == DeleteTargetKind::branch) {
                ImGui::Text("Are you sure you want to permanently delete branch '%s'", m_pending_delete.branch_name.c_str());
                ImGui::Text("(%zu solutions) from '%s'?", m_pending_delete.branch_nsolutions, m_pending_delete.archive_name.c_str());
                ImGui::Spacing();
                ImGui::TextDisabled("This modifies the HDF5 file on disk and cannot be undone.");
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                m_pending_delete = PendingDelete{};
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();

            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.18f, 0.18f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.24f, 0.24f, 1.0f));
            if (ImGui::Button("Yes, Delete", ImVec2(120.0f, 0.0f))) {
                std::string err;
                if (m_pending_delete.kind == DeleteTargetKind::solution) {
                    if (m_doc.deleteSolution(m_pending_delete.archive_index, m_pending_delete.branch_index, m_pending_delete.solution_index, &err)) {
                        m_console.addLog(fmt::format("Deleted solution #{} from {}:{}", m_pending_delete.solution_index, m_pending_delete.archive_name, m_pending_delete.branch_name), false);
                        validateSelection();
                    }
                    else {
                        m_console.addLog(err, true);
                    }
                }
                else if (m_pending_delete.kind == DeleteTargetKind::branch) {
                    if (m_doc.deleteBranch(m_pending_delete.archive_index, m_pending_delete.branch_index, &err)) {
                        m_console.addLog(fmt::format("Deleted branch '{}' from {}", m_pending_delete.branch_name, m_pending_delete.archive_name), false);
                        if (m_selection.archive_index == m_pending_delete.archive_index) {
                            if (m_selection.branch_index == m_pending_delete.branch_index) {
                                m_selection.clear();
                            }
                            else if (m_selection.branch_index > m_pending_delete.branch_index) {
                                m_selection.branch_index--;
                            }
                        }
                        validateSelection();
                    }
                    else {
                        m_console.addLog(err, true);
                    }
                }
                m_pending_delete = PendingDelete{};
                ImGui::CloseCurrentPopup();
            }
            ImGui::PopStyleColor(2);

            ImGui::EndPopup();
        }
    }

    void GuiApp::pumpBackendEvents()
    {
        // Drain console logs
        std::vector<LogEntry> logs;
        m_backend->drainLogs(logs);
        for (const auto &l : logs) {
            m_console.addLog(l.text, l.is_error);
        }

        // Drain live continuation / Hopf steps into LiveBranchState for real-time plotting
        std::vector<LiveStepEvent> steps;
        m_backend->drainLiveSteps(steps);
        for (auto &ev : steps) {
            m_live.active = true;
            m_live.branch_type = ev.branch_type;
            m_live.parameter.push_back(ev.parameter);
            m_live.wave_speed.push_back(ev.wave_speed);
            m_live.domain_length.push_back(ev.domain_length);
            m_live.norm_l2.push_back(ev.norm_l2);
            m_live.period.push_back(ev.period);
            m_live.amplitude.push_back(ev.amplitude);
            m_live.parameter2.push_back(ev.parameter2);
            m_live.omega.push_back(ev.omega);
            if (ev.branch_type == BranchType::bifurcation_2p && m_live.parameter.size() == 1 && m_dispersion.yAxis() != DispersionYAxis::parameter2 && m_dispersion.yAxis() != DispersionYAxis::omega) {
                m_dispersion.setYAxis(DispersionYAxis::parameter2);
            }
            if (!ev.x.empty() && !ev.u.empty() && ev.node > 0) {
                m_live.latest_x = std::move(ev.x);
                m_live.latest_u = std::move(ev.u);
                m_live.latest_node = ev.node;
            }
        }

        // Handle completed job
        JobResult res;
        if (m_backend->takeCompletedResult(res)) {
            if (res.kind == JobKind::build_model) {
                m_compute.refreshModelCompiledStatus();
            }
            if (res.kind == JobKind::steady_continuation || res.kind == JobKind::hopf_continuation || res.kind == JobKind::two_param_continuation) {
                m_live.clear();
            }
            if (res.kind == JobKind::two_param_continuation && res.final_state == JobState::completed) {
                m_dispersion.setYAxis(DispersionYAxis::parameter2);
            }
            if (!res.output_archive_path.empty() && std::filesystem::exists(res.output_archive_path)) {
                std::string err;
                const int ai = m_doc.openArchive(res.output_archive_path, &err);
                if (ai >= 0) {
                    const auto &arc = m_doc.archives()[ai];
                    int bi = 0;
                    if (!res.output_branch_name.empty()) {
                        for (int k = 0; k < (int)arc.branches.size(); k++) {
                            if (arc.branches[k].info.name == res.output_branch_name) {
                                bi = k;
                                break;
                            }
                        }
                    }
                    if (bi < (int)arc.branches.size() && arc.branches[bi].info.nsolutions > 0) {
                        m_selection.archive_index = ai;
                        m_selection.branch_index = bi;
                        m_selection.solution_index = std::min(std::max(0, m_selection.solution_index), (int)arc.branches[bi].info.nsolutions - 1);
                    }
                    m_dispersion.requestAutoFit();
                }
                else if (!err.empty()) {
                    m_console.addLog(err, true);
                }
            }
            if (res.simulation.has_value() && res.simulation->valid) {
                m_sim = std::move(*res.simulation);
                m_profile.selectSimulationTab();
            }
        }

        // Periodically detect externally modified HDF5 files when no in-process job is writing
        const double now = glfwGetTime();
        if (!m_backend->isRunning() && (now - m_last_watch_time) > 1.5) {
            m_last_watch_time = now;
            if (m_doc.reloadModifiedArchives(true)) {
                m_console.addLog("Reloaded externally modified HDF5 archive(s).", false);
            }
        }
    }

    int GuiApp::run()
    {
        double prev_time = glfwGetTime();
        while (!glfwWindowShouldClose(m_window)) {
            // Throttle idle frames so CPU/GPU stay near 0% when nothing is animating or computing
            if (m_backend->isRunning() || m_profile.isPlaying()) {
                glfwPollEvents();
            }
            else {
                glfwWaitEventsTimeout(0.05);
            }

            const double now = glfwGetTime();
            const float dt = (float)std::max(0.0, now - prev_time);
            prev_time = now;

            pumpBackendEvents();

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            drawMenuBar();
            handleShortcuts();

            // Full-viewport dockspace
            const ImGuiID dockspace_id = ImGui::DockSpaceOverViewport(0, ImGui::GetMainViewport(), ImGuiDockNodeFlags_PassthruCentralNode);
            if (!m_layout_initialized || m_reset_layout) {
                buildDefaultDockLayout(dockspace_id);
                m_layout_initialized = true;
                m_reset_layout = false;
            }

            validateSelection();

            // Load currently selected solution from bounded LRU cache (skip if worker holds H5 mutex)
            const SolutionCacheEntry *selected_sol = nullptr;
            if (m_selection.hasSelection() && !m_backend->isRunning()) {
                selected_sol = m_doc.loadSolution(m_selection.archive_index, m_selection.branch_index, m_selection.solution_index);
            }

            // Draw Explorer first; defer any archive reload/close until after it finishes using selected_sol
            const SelectionState sel_before_explorer = m_selection;
            const ExplorerActions exp_act = m_explorer.draw(m_doc, m_selection, selected_sol, m_backend->isRunning());
            bool doc_mutated = false;
            if (exp_act.request_open_archive) {
                m_file_browser.open(FileBrowserMode::open_archive, "Open HDF5 Archive", { ".h5", ".hdf5" }, ".cache/continuation_data");
            }
            if (exp_act.request_reload_all) {
                for (int i = 0; i < (int)m_doc.archives().size(); i++) {
                    m_doc.reloadArchive(i);
                }
                doc_mutated = true;
            }
            if (exp_act.reload_archive_idx >= 0) {
                m_doc.reloadArchive(exp_act.reload_archive_idx);
                doc_mutated = true;
            }
            if (exp_act.close_archive_idx >= 0) {
                if (m_selection.archive_index == exp_act.close_archive_idx) {
                    m_selection.clear();
                }
                else if (m_selection.archive_index > exp_act.close_archive_idx) {
                    m_selection.archive_index--;
                }
                m_doc.closeArchive(exp_act.close_archive_idx);
                doc_mutated = true;
            }
            if (doc_mutated) {
                // Closing or reloading invalidates pointers into ArchiveDocument::m_cache
                selected_sol = nullptr;
                validateSelection();
            }
            if (exp_act.request_continue_from_selection) {
                m_compute.prefillContinuationFromSelection(m_doc, m_selection);
            }
            if (exp_act.request_hopf_from_selection) {
                m_compute.prefillHopfFromSelection(m_doc, m_selection);
            }
            if (exp_act.request_two_param_from_selection) {
                m_compute.prefillTwoParamFromSelection(m_doc, m_selection);
            }
            if (exp_act.request_simulate_selection) {
                m_compute.prefillSimulateFromSelection(m_doc, m_selection);
            }
            if (exp_act.request_postprocess_branch) {
                m_compute.prefillPostprocessFromSelection(m_doc, m_selection);
            }
            if (exp_act.request_delete_solution && m_selection.hasSelection() && m_selection.archive_index < (int)m_doc.archives().size()) {
                const auto &arc = m_doc.archives()[m_selection.archive_index];
                if (m_selection.branch_index < (int)arc.branches.size()) {
                    m_pending_delete = PendingDelete{};
                    m_pending_delete.kind = DeleteTargetKind::solution;
                    m_pending_delete.archive_index = m_selection.archive_index;
                    m_pending_delete.branch_index = m_selection.branch_index;
                    m_pending_delete.solution_index = m_selection.solution_index;
                    m_pending_delete.archive_name = arc.display_name;
                    m_pending_delete.branch_name = arc.branches[m_selection.branch_index].info.name;
                    m_pending_delete.branch_nsolutions = arc.branches[m_selection.branch_index].info.nsolutions;
                    m_open_delete_modal = true;
                }
            }
            if (exp_act.delete_branch_archive_idx >= 0 && exp_act.delete_branch_archive_idx < (int)m_doc.archives().size()) {
                const auto &arc = m_doc.archives()[exp_act.delete_branch_archive_idx];
                if (exp_act.delete_branch_idx >= 0 && exp_act.delete_branch_idx < (int)arc.branches.size()) {
                    m_pending_delete = PendingDelete{};
                    m_pending_delete.kind = DeleteTargetKind::branch;
                    m_pending_delete.archive_index = exp_act.delete_branch_archive_idx;
                    m_pending_delete.branch_index = exp_act.delete_branch_idx;
                    m_pending_delete.archive_name = arc.display_name;
                    m_pending_delete.branch_name = arc.branches[exp_act.delete_branch_idx].info.name;
                    m_pending_delete.branch_nsolutions = arc.branches[exp_act.delete_branch_idx].info.nsolutions;
                    m_open_delete_modal = true;
                }
            }

            const SelectionState sel_before_dispersion = m_selection;
            m_dispersion.draw(m_doc, m_live, m_selection, !m_backend->isRunning());

            const bool selection_changed = (m_selection.archive_index != sel_before_explorer.archive_index || m_selection.branch_index != sel_before_explorer.branch_index || m_selection.solution_index != sel_before_explorer.solution_index || m_selection.archive_index != sel_before_dispersion.archive_index || m_selection.branch_index != sel_before_dispersion.branch_index || m_selection.solution_index != sel_before_dispersion.solution_index);
            if (doc_mutated || selection_changed) {
                validateSelection();
                selected_sol = (m_selection.hasSelection() && !m_backend->isRunning()) ? m_doc.loadSolution(m_selection.archive_index, m_selection.branch_index, m_selection.solution_index) : nullptr;
            }

            m_profile.draw(m_doc, m_selection, selected_sol, m_live, m_sim, dt);
            if (m_spectrum.draw(selected_sol, m_backend->isRunning())) {
                m_compute.prefillPostprocessFromSelection(m_doc, m_selection);
            }
            if (m_compute.draw(*m_backend, m_doc, m_selection, m_live)) {
                m_file_browser.open(FileBrowserMode::open_model_spec, "Open Model Spec", { ".json" }, "example_models");
            }
            if (m_console.draw(m_backend->state(), m_backend->activeKind(), m_backend->latestProgress(), m_backend->elapsedSeconds())) {
                m_backend->requestCancel();
            }

            // Modal file browser
            std::string chosen_path;
            if (m_file_browser.draw(chosen_path)) {
                if (m_file_browser.mode() == FileBrowserMode::open_model_spec) {
                    m_compute.setModelSpec(chosen_path);
                    m_console.addLog(fmt::format("Selected model spec '{}'", chosen_path), false);
                }
                else {
                    openPathFromCliOrDialog(chosen_path);
                }
            }

            // Confirmation modal for destructive HDF5 deletions (runs after all panels finish using selected_sol)
            drawConfirmDeleteModal();

            // Help modals
            if (m_show_shortcuts_modal) {
                ImGui::OpenPopup("Keyboard Shortcuts");
                m_show_shortcuts_modal = false;
            }
            if (ImGui::BeginPopupModal("Keyboard Shortcuts", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::TextUnformatted("Left / Right        Step along selected branch");
                ImGui::TextUnformatted("Shift+Left / Right  Jump 10 solutions along branch");
                ImGui::TextUnformatted("Space               Play / Pause kymograph or simulation");
                ImGui::TextUnformatted("Ctrl/Cmd + O        Open HDF5 archive");
                ImGui::TextUnformatted("Ctrl/Cmd + R        Reload all open archives");
                ImGui::TextUnformatted("Escape              Stop active computation");
                ImGui::Spacing();
                if (ImGui::Button("Close", ImVec2(120.0f, 0.0f))) {
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }

            if (m_show_about_modal) {
                ImGui::OpenPopup("About TWIST");
                m_show_about_modal = false;
            }
            if (ImGui::BeginPopupModal("About TWIST", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
                ImGui::Text("TWIST v%d.%d.%d", TWIST_VERSION_MAJOR, TWIST_VERSION_MINOR, TWIST_VERSION_PATCH);
                ImGui::TextUnformatted("Traveling Wave Investigation Software Tool");
                ImGui::TextDisabled("Native C++ GUI built with Dear ImGui + ImPlot + GLFW");
                ImGui::Spacing();
                if (ImGui::Button("Close", ImVec2(120.0f, 0.0f))) {
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }

            ImGui::Render();
            int display_w = 0;
            int display_h = 0;
            glfwGetFramebufferSize(m_window, &display_w, &display_h);
            glViewport(0, 0, display_w, display_h);
            if (m_theme == ThemeMode::dark) {
                glClearColor(0.09f, 0.10f, 0.12f, 1.0f);
            }
            else {
                glClearColor(0.92f, 0.93f, 0.95f, 1.0f);
            }
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(m_window);
        }

        return 0;
    }
} // namespace TWIST::Gui
