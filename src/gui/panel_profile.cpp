#include "gui/panel_profile.h"
#include "fmt/core.h"
#include "imgui.h"
#include "implot.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace TWIST::Gui
{
    namespace
    {
        const char *profile_x_axis_label(ProfileXAxis mode)
        {
            switch (mode) {
            case ProfileXAxis::normalized_0_1:
                return "Normalized [0, 1]";
            case ProfileXAxis::physical_0_L:
                return "Physical [0, L]";
            case ProfileXAxis::centered_half_L:
                return "Centered [-L/2, L/2]";
            }
            return "Physical [0, L]";
        }

        std::string state_label_for(const ArchiveInfo *info, int idx)
        {
            if (info && idx >= 0 && idx < (int)info->state_names.size() && !info->state_names[idx].empty()) {
                return info->state_names[idx];
            }
            return fmt::format("u[{}]", idx);
        }
    } // namespace

    void ProfilePanel::drawSteadyProfile(const ArchiveInfo *info, const SolutionCacheEntry *sol, const LiveBranchState &live)
    {
        // Toolbar
        ImGui::SetNextItemWidth(155.0f);
        if (ImGui::BeginCombo("X-Axis", profile_x_axis_label(m_x_mode))) {
            const ProfileXAxis modes[] = { ProfileXAxis::normalized_0_1, ProfileXAxis::physical_0_L, ProfileXAxis::centered_half_L };
            for (auto m : modes) {
                if (ImGui::Selectable(profile_x_axis_label(m), m == m_x_mode)) {
                    m_x_mode = m;
                    m_fit_profile_next = true;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Transforms", &m_apply_transforms)) {
            m_fit_profile_next = true;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Fit##prof")) {
            m_fit_profile_next = true;
        }
        if (live.active && !live.latest_x.empty()) {
            ImGui::SameLine();
            ImGui::Checkbox("Live Preview", &m_show_live_preview);
        }

        const bool use_live = live.active && m_show_live_preview && !live.latest_x.empty() && live.latest_node > 0;
        const size_t node = use_live ? live.latest_node : (sol ? sol->node : 0);

        if (node == 0) {
            ImGui::TextDisabled("Select a solution or run continuation to view wave profiles.");
            return;
        }

        if (m_state_visible.size() != node) {
            m_state_visible.assign(node, false);
            m_state_visible[0] = true;
        }

        // State variable toggles (wrapped neatly)
        for (size_t d = 0; d < node; d++) {
            if (d > 0) {
                ImGui::SameLine();
            }
            bool vis = m_state_visible[d];
            const std::string lbl = state_label_for(use_live ? nullptr : info, (int)d);
            if (ImGui::Checkbox(lbl.c_str(), &vis)) {
                m_state_visible[d] = vis;
            }
        }

        const char *x_lbl = (m_x_mode == ProfileXAxis::normalized_0_1) ? "xi" : "x";
        if (ImPlot::BeginPlot("##wave_profile_plot", ImVec2(-1.0f, -1.0f))) {
            const ImPlotAxisFlags prof_flags = m_fit_profile_next ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
            ImPlot::SetupAxes(x_lbl, "State", prof_flags, prof_flags);
            m_fit_profile_next = false;

            if (use_live) {
                const size_t npts = live.latest_x.size();
                const double L = (live.domain_length.empty() || live.domain_length.back() <= 0.0) ? 1.0 : live.domain_length.back();
                m_tmp_x.resize(npts);
                m_tmp_y.resize(npts);
                for (size_t i = 0; i < npts; i++) {
                    const double xv = live.latest_x[i];
                    if (m_x_mode == ProfileXAxis::normalized_0_1) {
                        m_tmp_x[i] = xv / L;
                    }
                    else if (m_x_mode == ProfileXAxis::centered_half_L) {
                        m_tmp_x[i] = xv - 0.5 * L;
                    }
                    else {
                        m_tmp_x[i] = xv;
                    }
                }
                for (size_t d = 0; d < node; d++) {
                    if (!m_state_visible[d]) {
                        continue;
                    }
                    for (size_t i = 0; i < npts; i++) {
                        m_tmp_y[i] = live.latest_u[i * node + d];
                    }
                    const std::string lbl = fmt::format("Live u[{}]", d);
                    ImPlot::SetNextLineStyle(IMPLOT_AUTO_COL, 2.2f);
                    ImPlot::PlotLine(lbl.c_str(), m_tmp_x.data(), m_tmp_y.data(), (int)npts);
                }
            }
            else if (sol && info) {
                for (size_t d = 0; d < node; d++) {
                    if (!m_state_visible[d]) {
                        continue;
                    }
                    ArchiveDocument::extractProfileSeries(*sol, *info, (int)d, m_x_mode, m_apply_transforms, m_tmp_x, m_tmp_y);
                    if (!m_tmp_x.empty()) {
                        const std::string lbl = state_label_for(info, (int)d);
                        ImPlot::SetNextLineStyle(IMPLOT_AUTO_COL, 2.2f);
                        ImPlot::PlotLine(lbl.c_str(), m_tmp_x.data(), m_tmp_y.data(), (int)m_tmp_x.size());
                    }
                }
            }

            ImPlot::EndPlot();
        }
    }

    void ProfilePanel::drawModulatingKymograph(const ArchiveInfo *info, const SolutionCacheEntry &sol, float dt_seconds)
    {
        if (!sol.has_kymograph || sol.kymo_nt == 0 || sol.kymo_nx == 0 || sol.node == 0) {
            ImGui::TextDisabled("No kymograph data stored for this modulating wave.");
            return;
        }

        m_kymo_state = std::clamp(m_kymo_state, 0, (int)sol.node - 1);
        m_kymo_time_idx = std::clamp(m_kymo_time_idx, 0, (int)sol.kymo_nt - 1);

        if (m_playing && sol.kymo_nt > 1) {
            m_playback_accum += dt_seconds * m_playback_fps;
            const int adv = (int)m_playback_accum;
            if (adv > 0) {
                m_playback_accum -= (float)adv;
                m_kymo_time_idx = (m_kymo_time_idx + adv) % (int)sol.kymo_nt;
            }
        }

        ImGui::SetNextItemWidth(130.0f);
        if (ImGui::BeginCombo("Variable##kymo", state_label_for(info, m_kymo_state).c_str())) {
            for (int d = 0; d < (int)sol.node; d++) {
                if (ImGui::Selectable(state_label_for(info, d).c_str(), d == m_kymo_state)) {
                    m_kymo_state = d;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton(m_playing ? "Pause" : "Play")) {
            m_playing = !m_playing;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderInt("Time Slice", &m_kymo_time_idx, 0, (int)sol.kymo_nt - 1);
        ImGui::SameLine();
        if (ImGui::SmallButton("Fit##kymo")) {
            m_fit_kymo_next = true;
        }

        // Extract 2D heatmap buffer: rows = time (top=T, bottom=0 for PlotHeatmap), cols = space
        const size_t nt = sol.kymo_nt;
        const size_t nx = sol.kymo_nx;
        m_heatmap_buf.resize(nt * nx);
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for (size_t it = 0; it < nt; it++) {
            const size_t dst_row = nt - 1 - it; // ImPlot PlotHeatmap row 0 is at top (y_max)
            for (size_t ix = 0; ix < nx; ix++) {
                const double val = sol.kymo_u[(it * nx + ix) * sol.node + (size_t)m_kymo_state];
                m_heatmap_buf[dst_row * nx + ix] = val;
                vmin = std::min(vmin, val);
                vmax = std::max(vmax, val);
            }
        }
        if (!(vmax > vmin)) {
            vmax = vmin + 1.0;
        }

        const float total_h = ImGui::GetContentRegionAvail().y;
        const float kymo_h = std::max(120.0f, total_h * 0.58f);

        ImPlot::PushColormap(ImPlotColormap_Viridis);
        if (ImPlot::BeginPlot("##mod_kymo", ImVec2(-1.0f, kymo_h))) {
            const ImPlotAxisFlags k_flags = m_fit_kymo_next ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
            ImPlot::SetupAxes("x", "t", k_flags, k_flags);
            const double x0 = sol.kymo_x.empty() ? 0.0 : sol.kymo_x.front();
            const double x1 = sol.kymo_x.empty() ? 1.0 : sol.kymo_x.back();
            const double t0 = sol.kymo_t.empty() ? 0.0 : sol.kymo_t.front();
            const double t1 = sol.kymo_t.empty() ? 1.0 : sol.kymo_t.back();
            ImPlot::PlotHeatmap("##kymo_hm", m_heatmap_buf.data(), (int)nt, (int)nx, vmin, vmax, nullptr, ImPlotPoint(x0, t0), ImPlotPoint(x1, t1));
            const double t_sel = sol.kymo_t[m_kymo_time_idx];
            ImPlot::SetNextLineStyle(ImVec4(1.0f, 1.0f, 1.0f, 0.85f), 1.5f);
            ImPlot::PlotInfLines("##t_cursor", &t_sel, 1, ImPlotInfLinesFlags_Horizontal);
            ImPlot::EndPlot();
        }
        ImPlot::PopColormap();

        // Spatial slice at selected time
        m_tmp_y.resize(nx);
        for (size_t ix = 0; ix < nx; ix++) {
            m_tmp_y[ix] = sol.kymo_u[((size_t)m_kymo_time_idx * nx + ix) * sol.node + (size_t)m_kymo_state];
        }
        if (ImPlot::BeginPlot("##mod_slice", ImVec2(-1.0f, -1.0f))) {
            const ImPlotAxisFlags k_flags = m_fit_kymo_next ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
            ImPlot::SetupAxes("x", state_label_for(info, m_kymo_state).c_str(), k_flags, k_flags);
            m_fit_kymo_next = false;
            ImPlot::PlotLine(fmt::format("t = {:.4f}", sol.kymo_t[m_kymo_time_idx]).c_str(), sol.kymo_x.data(), m_tmp_y.data(), (int)nx);
            ImPlot::EndPlot();
        }
    }

    void ProfilePanel::drawSimulationView(const SimulationData &sim, float dt_seconds)
    {
        if (!sim.valid) {
            ImGui::TextDisabled("No simulation loaded. Run 'Simulate' from the Explorer or Compute panel.");
            return;
        }

        m_sim_state = std::clamp(m_sim_state, 0, (int)sim.n_ode - 1);
        m_sim_time_idx = std::clamp(m_sim_time_idx, 0, (int)sim.nt - 1);

        if (m_playing && sim.nt > 1) {
            m_playback_accum += dt_seconds * m_playback_fps;
            const int adv = (int)m_playback_accum;
            if (adv > 0) {
                m_playback_accum -= (float)adv;
                m_sim_time_idx = (m_sim_time_idx + adv) % (int)sim.nt;
            }
        }

        auto sim_var_name = [&](int d) -> std::string {
            if (d >= 0 && d < (int)sim.state_names.size() && !sim.state_names[d].empty()) {
                return sim.state_names[d];
            }
            return fmt::format("u[{}]", d);
        };

        ImGui::SetNextItemWidth(120.0f);
        if (ImGui::BeginCombo("Variable##sim", sim_var_name(m_sim_state).c_str())) {
            for (int d = 0; d < (int)sim.n_ode; d++) {
                if (ImGui::Selectable(sim_var_name(d).c_str(), d == m_sim_state)) {
                    m_sim_state = d;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton(m_playing ? "Pause##sim" : "Play##sim")) {
            m_playing = !m_playing;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(140.0f);
        ImGui::SliderInt("Frame##sim", &m_sim_time_idx, 0, (int)sim.nt - 1);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(90.0f);
        ImGui::SliderFloat("FPS", &m_playback_fps, 5.0f, 60.0f, "%.0f");
        ImGui::SameLine();
        if (ImGui::SmallButton("Fit##sim")) {
            m_fit_sim_next = true;
        }

        // Downsample heatmap display cleanly if simulation grid is very large (keeps 60 FPS)
        const size_t stride_t = std::max<size_t>(1, sim.nt / 256);
        const size_t stride_x = std::max<size_t>(1, sim.nx / 256);
        const size_t h_nt = (sim.nt + stride_t - 1) / stride_t;
        const size_t h_nx = (sim.nx + stride_x - 1) / stride_x;

        m_heatmap_buf.resize(h_nt * h_nx);
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for (size_t jt = 0; jt < h_nt; jt++) {
            const size_t it = std::min(sim.nt - 1, jt * stride_t);
            const size_t dst_row = h_nt - 1 - jt;
            for (size_t jx = 0; jx < h_nx; jx++) {
                const size_t ix = std::min(sim.nx - 1, jx * stride_x);
                const double val = sim.y[(it * sim.nx + ix) * sim.n_ode + (size_t)m_sim_state];
                m_heatmap_buf[dst_row * h_nx + jx] = val;
                vmin = std::min(vmin, val);
                vmax = std::max(vmax, val);
            }
        }
        if (!(vmax > vmin)) {
            vmax = vmin + 1.0;
        }

        const float total_h = ImGui::GetContentRegionAvail().y;
        const float kymo_h = std::max(120.0f, total_h * 0.56f);

        ImPlot::PushColormap(ImPlotColormap_Viridis);
        if (ImPlot::BeginPlot("##sim_kymo", ImVec2(-1.0f, kymo_h))) {
            const ImPlotAxisFlags s_flags = m_fit_sim_next ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
            ImPlot::SetupAxes("x", "t", s_flags, s_flags);
            ImPlot::PlotHeatmap("##sim_hm", m_heatmap_buf.data(), (int)h_nt, (int)h_nx, vmin, vmax, nullptr, ImPlotPoint(sim.x.front(), sim.t.front()), ImPlotPoint(sim.x.back(), sim.t.back()));
            const double t_sel = sim.t[m_sim_time_idx];
            ImPlot::SetNextLineStyle(ImVec4(1.0f, 1.0f, 1.0f, 0.85f), 1.5f);
            ImPlot::PlotInfLines("##sim_t_cursor", &t_sel, 1, ImPlotInfLinesFlags_Horizontal);
            ImPlot::EndPlot();
        }
        ImPlot::PopColormap();

        // Spatial frame slice
        m_tmp_y.resize(sim.nx);
        for (size_t ix = 0; ix < sim.nx; ix++) {
            m_tmp_y[ix] = sim.y[((size_t)m_sim_time_idx * sim.nx + ix) * sim.n_ode + (size_t)m_sim_state];
        }
        if (ImPlot::BeginPlot("##sim_slice", ImVec2(-1.0f, -1.0f))) {
            const ImPlotAxisFlags s_flags = m_fit_sim_next ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
            ImPlot::SetupAxes("x", sim_var_name(m_sim_state).c_str(), s_flags, s_flags);
            m_fit_sim_next = false;
            ImPlot::PlotLine(fmt::format("t = {:.4f}", sim.t[m_sim_time_idx]).c_str(), sim.x.data(), m_tmp_y.data(), (int)sim.nx);
            ImPlot::EndPlot();
        }
    }

    void ProfilePanel::draw(const ArchiveDocument &doc, const SelectionState &sel, const SolutionCacheEntry *sol, const LiveBranchState &live, const SimulationData &sim, float dt_seconds)
    {
        if (!ImGui::Begin("Wave Profile & Kymograph")) {
            ImGui::End();
            return;
        }

        const ArchiveInfo *info = nullptr;
        if (sel.hasSelection() && sel.archive_index < (int)doc.archives().size()) {
            info = &doc.archives()[sel.archive_index].info;
        }

        if (ImGui::BeginTabBar("##profile_tabs")) {
            if (ImGui::BeginTabItem("Profile")) {
                drawSteadyProfile(info, sol, live);
                ImGui::EndTabItem();
            }
            if (sol && sol->branch_type == BranchType::modulating) {
                if (ImGui::BeginTabItem("Modulating Kymograph")) {
                    drawModulatingKymograph(info, *sol, dt_seconds);
                    ImGui::EndTabItem();
                }
            }
            ImGuiTabItemFlags sim_flags = m_select_sim_tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            if (ImGui::BeginTabItem("Simulation", nullptr, sim_flags)) {
                m_select_sim_tab = false;
                drawSimulationView(sim, dt_seconds);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::End();
    }
} // namespace TWIST::Gui
