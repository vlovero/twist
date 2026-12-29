#include "gui/panel_profile.h"
#include "fmt/core.h"
#include "imgui.h"
#include "implot.h"
#include <GLFW/glfw3.h>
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

        const char *kymo_colormap_label(KymoColormap cm)
        {
            switch (cm) {
            case KymoColormap::viridis:
                return "Viridis";
            case KymoColormap::plasma:
                return "Plasma";
            case KymoColormap::hot:
                return "Hot";
            case KymoColormap::jet:
                return "Jet";
            }
            return "Viridis";
        }

        ImPlotColormap to_implot_colormap(KymoColormap cm)
        {
            switch (cm) {
            case KymoColormap::viridis:
                return ImPlotColormap_Viridis;
            case KymoColormap::plasma:
                return ImPlotColormap_Plasma;
            case KymoColormap::hot:
                return ImPlotColormap_Hot;
            case KymoColormap::jet:
                return ImPlotColormap_Jet;
            }
            return ImPlotColormap_Viridis;
        }

        std::string state_label_for(const ArchiveInfo *info, int idx)
        {
            if (info && idx >= 0 && idx < (int)info->state_names.size() && !info->state_names[idx].empty()) {
                return info->state_names[idx];
            }
            return fmt::format("u[{}]", idx);
        }

        void lookup_state_transform(const ArchiveInfo *info, int state_idx, double &shift, double &scale)
        {
            shift = 0.0;
            scale = 1.0;
            if (!info) {
                return;
            }
            for (const auto &tr : info->transforms) {
                if (tr.state_index == state_idx) {
                    shift = tr.shift;
                    scale = tr.scale;
                    return;
                }
            }
        }
    } // namespace

    ProfilePanel::ProfilePanel()
    {
        m_kymo_img_view.configure(false, false);
        m_sim_img_view.configure(false, false);
    }

    ProfilePanel::~ProfilePanel()
    {
        if (m_mod_tex != 0) {
            glDeleteTextures(1, &m_mod_tex);
            m_mod_tex = 0;
        }
        if (m_sim_tex != 0) {
            glDeleteTextures(1, &m_sim_tex);
            m_sim_tex = 0;
        }
    }

    void ProfilePanel::uploadKymoTexture(unsigned int &tex_id, const double *field, size_t nt, size_t nx, size_t stride_comp, size_t comp_idx, double shift, double scale, bool apply_xform, double &out_vmin, double &out_vmax)
    {
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        const size_t total = nt * nx;
        for (size_t idx = 0; idx < total; idx++) {
            double val = field[idx * stride_comp + comp_idx];
            if (apply_xform) {
                val = val * scale - shift;
            }
            if (std::isfinite(val)) {
                vmin = std::min(vmin, val);
                vmax = std::max(vmax, val);
            }
        }
        if (!std::isfinite(vmin) || !std::isfinite(vmax)) {
            vmin = 0.0;
            vmax = 1.0;
        }
        else if (!(vmax > vmin)) {
            vmax = vmin + 1.0;
        }
        out_vmin = vmin;
        out_vmax = vmax;

        const ImPlotColormap cmap = to_implot_colormap(m_colormap);
        const double inv_span = 1.0 / (vmax - vmin);
        m_rgba_buf.resize(total * 4);
        for (size_t idx = 0; idx < total; idx++) {
            double val = field[idx * stride_comp + comp_idx];
            if (apply_xform) {
                val = val * scale - shift;
            }
            const float t = (float)std::clamp((val - vmin) * inv_span, 0.0, 1.0);
            const ImVec4 col = ImPlot::SampleColormap(t, cmap);
            m_rgba_buf[idx * 4 + 0] = (uint8_t)std::clamp((int)(col.x * 255.0f + 0.5f), 0, 255);
            m_rgba_buf[idx * 4 + 1] = (uint8_t)std::clamp((int)(col.y * 255.0f + 0.5f), 0, 255);
            m_rgba_buf[idx * 4 + 2] = (uint8_t)std::clamp((int)(col.z * 255.0f + 0.5f), 0, 255);
            m_rgba_buf[idx * 4 + 3] = 255;
        }

        if (tex_id == 0) {
            glGenTextures(1, &tex_id);
        }
        glBindTexture(GL_TEXTURE_2D, tex_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)nx, (GLsizei)nt, 0, GL_RGBA, GL_UNSIGNED_BYTE, m_rgba_buf.data());
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    int ProfilePanel::selectStateIndex(int raw_index, size_t node_count, size_t sim_node_count)
    {
        int resolved = 0;
        if (node_count > 0) {
            const int n = (int)node_count;
            resolved = ((raw_index % n) + n) % n;
            m_state_visible.assign(node_count, false);
            m_state_visible[(size_t)resolved] = true;
            m_kymo_state = resolved;
            m_fit_profile_next = true;
            m_fit_kymo_slice_next = true;
        }
        if (sim_node_count > 0) {
            const int sn = (int)sim_node_count;
            const int sres = ((raw_index % sn) + sn) % sn;
            m_sim_state = sres;
            m_fit_sim_slice_next = true;
            if (node_count == 0) {
                resolved = sres;
            }
        }
        return resolved;
    }

    void ProfilePanel::resetViews()
    {
        m_kymo_tau = 0.5;
        m_profile_view.resetAll();
        m_kymo_img_view.resetAll();
        m_kymo_slice_view.resetAll();
        m_sim_img_view.resetAll();
        m_sim_slice_view.resetAll();
        m_fit_profile_next = true;
        m_fit_kymo_slice_next = true;
        m_fit_sim_slice_next = true;
    }

    void ProfilePanel::drawSteadyProfile(const ArchiveDocument &doc, const ArchiveInfo *info, const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, const LiveBranchState &live, bool is_window_focused, PlotShortcutFrameState &frame_state)
    {
        ImGui::SetNextItemWidth(155.0f);
        if (ImGui::BeginCombo("X-Axis", profile_x_axis_label(m_x_mode))) {
            const ProfileXAxis modes[] = { ProfileXAxis::normalized_0_1, ProfileXAxis::physical_0_L, ProfileXAxis::centered_half_L };
            for (auto m : modes) {
                if (ImGui::Selectable(profile_x_axis_label(m), m == m_x_mode)) {
                    m_x_mode = m;
                    m_fit_profile_next = true;
                    m_fit_kymo_slice_next = true;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Transforms", &m_apply_transforms)) {
            m_fit_profile_next = true;
            m_fit_kymo_slice_next = true;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Fit##prof")) {
            m_fit_profile_next = true;
            m_profile_view.requestHome();
        }
        m_profile_view.drawModeBadge();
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
        m_profile_view.beginInputMap();
        if (ImPlot::BeginPlot("##wave_profile_plot", ImVec2(-1.0f, -1.0f))) {
            m_profile_view.setupAxes(x_lbl, "State", m_fit_profile_next);
            m_fit_profile_next = false;
            m_profile_view.drawMinorGrid();

            // Plot Tab-pinned steady solution overlays underneath the active selection
            for (size_t pi = 0; pi < pinned_sols.size() && pi < pinned_sels.size(); pi++) {
                const SolutionCacheEntry *psol = pinned_sols[pi];
                const SelectionState &psel = pinned_sels[pi];
                if (!psol || psol->branch_type == BranchType::modulating || psel.archive_index < 0 || psel.archive_index >= (int)doc.archives().size()) {
                    continue;
                }
                const ArchiveInfo &pinfo = doc.archives()[psel.archive_index].info;
                const ImVec4 pcol = pinned_solution_color((int)pi);
                for (size_t d = 0; d < node && d < psol->node; d++) {
                    if (!m_state_visible[d]) {
                        continue;
                    }
                    ArchiveDocument::extractProfileSeries(*psol, pinfo, (int)d, m_x_mode, m_apply_transforms, m_tmp_x, m_tmp_y);
                    if (!m_tmp_x.empty()) {
                        const std::string lbl = fmt::format("{} (#{})", state_label_for(&pinfo, (int)d), psel.solution_index);
                        ImPlot::SetNextLineStyle(pcol, 1.9f);
                        ImPlot::PlotLine(lbl.c_str(), m_tmp_x.data(), m_tmp_y.data(), (int)m_tmp_x.size());
                    }
                }
            }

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

            m_profile_view.afterPlotItems(is_window_focused, frame_state);
            ImPlot::EndPlot();
        }
        m_profile_view.endInputMap();
    }

    void ProfilePanel::drawModulatingKymograph(const ArchiveInfo *info, const SolutionCacheEntry &sol, float dt_seconds, bool is_window_focused, PlotShortcutFrameState &frame_state)
    {
        const bool has_exact = sol.spacetime.valid;
        const bool has_fallback = sol.has_kymograph && sol.kymo_nt > 0 && sol.kymo_nx > 0;
        if ((!has_exact && !has_fallback) || sol.node == 0) {
            ImGui::TextDisabled("No kymograph data stored for this modulating wave.");
            return;
        }

        // High-resolution kymograph dimensions matching _visualize.py
        constexpr size_t kReconNt = 256;
        constexpr size_t kReconNx = 384;

        m_kymo_state = std::clamp(m_kymo_state, 0, (int)sol.node - 1);
        m_kymo_tau = std::clamp(m_kymo_tau, 0.0, 1.0);

        if (m_playing) {
            // Advance smoothly through one modulation period at m_playback_fps / 96 periods per second
            m_kymo_tau += (double)dt_seconds * ((double)m_playback_fps / 96.0);
            if (m_kymo_tau >= 1.0) {
                m_kymo_tau = std::fmod(m_kymo_tau, 1.0);
            }
        }

        // Toolbar
        ImGui::SetNextItemWidth(105.0f);
        if (ImGui::BeginCombo("Var##kymo", state_label_for(info, m_kymo_state).c_str())) {
            for (int d = 0; d < (int)sol.node; d++) {
                if (ImGui::Selectable(state_label_for(info, d).c_str(), d == m_kymo_state)) {
                    m_kymo_state = d;
                    m_fit_kymo_slice_next = true;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(92.0f);
        if (ImGui::BeginCombo("Cmap##kymo", kymo_colormap_label(m_colormap))) {
            const KymoColormap all_cm[] = { KymoColormap::viridis, KymoColormap::plasma, KymoColormap::hot, KymoColormap::jet };
            for (auto cm : all_cm) {
                if (ImGui::Selectable(kymo_colormap_label(cm), cm == m_colormap)) {
                    m_colormap = cm;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton(m_playing ? "Pause" : "Play")) {
            m_playing = !m_playing;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1.0f);
        float tau_f = (float)m_kymo_tau;
        if (ImGui::SliderFloat("##kymo_tau", &tau_f, 0.0f, 1.0f, "tau = %.3f")) {
            m_kymo_tau = std::clamp((double)tau_f, 0.0, 1.0);
        }

        double shift = 0.0;
        double scale = 1.0;
        lookup_state_transform(info, m_kymo_state, shift, scale);

        // Reconstruct and upload kymograph texture only when solution, component, colormap, or transform changes
        const std::string key = fmt::format("{}:{}:{}:{}:{}:{}:{}", sol.archive_id, sol.branch_index, sol.solution_index, m_kymo_state, (int)m_colormap, m_apply_transforms ? 1 : 0, has_exact ? 1 : 0);
        if (m_mod_tex == 0 || m_mod_tex_key != key) {
            if (has_exact && ArchiveDocument::reconstructModulatingKymograph(sol, m_kymo_state, kReconNt, kReconNx, m_mod_kymo_buf)) {
                uploadKymoTexture(m_mod_tex, m_mod_kymo_buf.data(), kReconNt, kReconNx, 1, 0, shift, scale, m_apply_transforms, m_mod_vmin, m_mod_vmax);
            }
            else if (has_fallback) {
                uploadKymoTexture(m_mod_tex, sol.kymo_u.data(), sol.kymo_nt, sol.kymo_nx, sol.node, (size_t)m_kymo_state, shift, scale, m_apply_transforms, m_mod_vmin, m_mod_vmax);
            }
            m_mod_tex_key = key;
            m_mod_slice_key.clear();
            m_fit_kymo_slice_next = true;
        }

        const double L = (sol.domain_length > 0.0) ? sol.domain_length : 1.0;
        double x0 = 0.0;
        double x1 = L;
        const char *x_lbl = "x";
        switch (m_x_mode) {
        case ProfileXAxis::normalized_0_1:
            x0 = 0.0;
            x1 = 1.0;
            x_lbl = "xi";
            break;
        case ProfileXAxis::physical_0_L:
            x0 = 0.0;
            x1 = L;
            break;
        case ProfileXAxis::centered_half_L:
            x0 = -0.5 * L;
            x1 = 0.5 * L;
            break;
        }
        const double t0 = 0.0;
        const double t1 = (sol.period > 0.0) ? sol.period : 1.0;

        const float total_h = ImGui::GetContentRegionAvail().y;
        const float kymo_h = std::max(140.0f, total_h * 0.58f);
        const float scale_w = 68.0f;
        const float plot_w = std::max(100.0f, ImGui::GetContentRegionAvail().x - scale_w - ImGui::GetStyle().ItemSpacing.x);

        // Disable scroll zooming on kymographs; lock exact domain [x0, x1] x [t0, t1]
        ImPlotInputMap &imap = ImPlot::GetInputMap();
        const float saved_zoom = imap.ZoomRate;
        imap.ZoomRate = 0.0f;

        if (ImPlot::BeginPlot("##mod_kymo", ImVec2(plot_w, kymo_h), ImPlotFlags_NoLegend | ImPlotFlags_NoBoxSelect)) {
            ImPlot::SetupAxes(x_lbl, "t", ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
            ImPlot::SetupAxesLimits(x0, x1, t0, t1, ImGuiCond_Always);
            // uv0=(0,1), uv1=(1,0) maps row 0 (t=0) to bottom (origin="lower" like matplotlib)
            ImPlot::PlotImage("##kymo_img", (ImTextureID)(intptr_t)m_mod_tex, ImPlotPoint(x0, t0), ImPlotPoint(x1, t1), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));

            const double t_sel = m_kymo_tau * t1;
            ImPlot::SetNextLineStyle(ImVec4(1.0f, 1.0f, 1.0f, 0.92f), 1.8f);
            ImPlot::PlotInfLines("##t_cursor", &t_sel, 1, ImPlotInfLinesFlags_Horizontal);

            // Allow clicking/dragging vertically on the kymograph to scrub the time slice continuously
            if (ImPlot::IsPlotHovered() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                const double my = ImPlot::GetPlotMousePos().y;
                m_kymo_tau = std::clamp((my - t0) / (t1 - t0), 0.0, 1.0);
            }
            m_kymo_img_view.afterPlotItems(false, frame_state);
            ImPlot::EndPlot();
        }
        imap.ZoomRate = saved_zoom;

        ImGui::SameLine();
        ImPlot::ColormapScale("##kymo_scale", m_mod_vmin, m_mod_vmax, ImVec2(scale_w, kymo_h), "%g", ImPlotColormapScaleFlags_None, to_implot_colormap(m_colormap));

        // Exact spatial profile slice on native adaptive GL mesh underneath kymograph (cached when idle)
        const std::string slice_key = fmt::format("{}:{}:{}:{}:{}:{}:{:.6f}", sol.archive_id, sol.branch_index, sol.solution_index, m_kymo_state, (int)m_x_mode, m_apply_transforms ? 1 : 0, m_kymo_tau);
        if (m_mod_slice_key != slice_key) {
            ArchiveDocument::sampleModulatingProfileExact(sol, m_kymo_state, m_kymo_tau, m_x_mode, shift, scale, m_apply_transforms, m_mod_slice_x, m_mod_slice_y);
            m_mod_slice_key = slice_key;
        }

        m_kymo_slice_view.beginInputMap();
        if (ImPlot::BeginPlot("##mod_slice", ImVec2(-1.0f, -1.0f))) {
            m_kymo_slice_view.setupAxes(x_lbl, state_label_for(info, m_kymo_state).c_str(), m_fit_kymo_slice_next);
            if (m_fit_kymo_slice_next) {
                const double pad = 0.05 * (m_mod_vmax - m_mod_vmin);
                ImPlot::SetupAxesLimits(x0, x1, m_mod_vmin - pad, m_mod_vmax + pad, ImGuiCond_Always);
                m_fit_kymo_slice_next = false;
            }
            m_kymo_slice_view.drawMinorGrid();
            if (!m_mod_slice_x.empty()) {
                ImPlot::SetNextLineStyle(ImVec4(0.28f, 0.64f, 0.96f, 1.0f), 2.2f);
                const double t_sel = m_kymo_tau * t1;
                const std::string lbl = fmt::format("t = {:.4f} (tau = {:.3f})###kymo_slice", t_sel, m_kymo_tau);
                ImPlot::PlotLine(lbl.c_str(), m_mod_slice_x.data(), m_mod_slice_y.data(), (int)m_mod_slice_x.size());
            }
            m_kymo_slice_view.afterPlotItems(is_window_focused, frame_state);
            ImPlot::EndPlot();
        }
        m_kymo_slice_view.endInputMap();
    }

    void ProfilePanel::drawSimulationView(const SimulationData &sim, float dt_seconds, bool is_window_focused, PlotShortcutFrameState &frame_state)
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

        ImGui::SetNextItemWidth(95.0f);
        if (ImGui::BeginCombo("Var##sim", sim_var_name(m_sim_state).c_str())) {
            for (int d = 0; d < (int)sim.n_ode; d++) {
                if (ImGui::Selectable(sim_var_name(d).c_str(), d == m_sim_state)) {
                    m_sim_state = d;
                    m_fit_sim_slice_next = true;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(88.0f);
        if (ImGui::BeginCombo("Cmap##sim", kymo_colormap_label(m_colormap))) {
            const KymoColormap all_cm[] = { KymoColormap::viridis, KymoColormap::plasma, KymoColormap::hot, KymoColormap::jet };
            for (auto cm : all_cm) {
                if (ImGui::Selectable(kymo_colormap_label(cm), cm == m_colormap)) {
                    m_colormap = cm;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton(m_playing ? "Pause##sim" : "Play##sim")) {
            m_playing = !m_playing;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(110.0f);
        ImGui::SliderInt("##sim_frame", &m_sim_time_idx, 0, (int)sim.nt - 1, "Frame %d");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::SliderFloat("##sim_fps", &m_playback_fps, 5.0f, 60.0f, "%.0f FPS");

        const std::string key = fmt::format("{}:{}:{}:{}:{}", sim.label, sim.nt, sim.nx, m_sim_state, (int)m_colormap);
        if (m_sim_tex == 0 || m_sim_tex_key != key) {
            uploadKymoTexture(m_sim_tex, sim.y.data(), sim.nt, sim.nx, sim.n_ode, (size_t)m_sim_state, 0.0, 1.0, false, m_sim_vmin, m_sim_vmax);
            m_sim_tex_key = key;
            m_fit_sim_slice_next = true;
        }

        const double x0 = sim.x.front();
        const double x1 = sim.x.back();
        const double t0 = sim.t.front();
        const double t1 = (sim.t.back() > t0) ? sim.t.back() : (t0 + 1.0);

        const float total_h = ImGui::GetContentRegionAvail().y;
        const float kymo_h = std::max(140.0f, total_h * 0.56f);
        const float scale_w = 68.0f;
        const float plot_w = std::max(100.0f, ImGui::GetContentRegionAvail().x - scale_w - ImGui::GetStyle().ItemSpacing.x);

        // Disable scroll zooming on simulation kymograph
        ImPlotInputMap &imap = ImPlot::GetInputMap();
        const float saved_zoom = imap.ZoomRate;
        imap.ZoomRate = 0.0f;

        if (ImPlot::BeginPlot("##sim_kymo", ImVec2(plot_w, kymo_h), ImPlotFlags_NoLegend | ImPlotFlags_NoBoxSelect)) {
            ImPlot::SetupAxes("x", "t", ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
            ImPlot::SetupAxesLimits(x0, x1, t0, t1, ImGuiCond_Always);
            ImPlot::PlotImage("##sim_img", (ImTextureID)(intptr_t)m_sim_tex, ImPlotPoint(x0, t0), ImPlotPoint(x1, t1), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 0.0f));

            const double t_sel = sim.t[m_sim_time_idx];
            ImPlot::SetNextLineStyle(ImVec4(1.0f, 1.0f, 1.0f, 0.92f), 1.8f);
            ImPlot::PlotInfLines("##sim_t_cursor", &t_sel, 1, ImPlotInfLinesFlags_Horizontal);

            if (ImPlot::IsPlotHovered() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                const double my = ImPlot::GetPlotMousePos().y;
                const double frac = std::clamp((my - t0) / (t1 - t0), 0.0, 1.0);
                m_sim_time_idx = std::clamp((int)std::round(frac * (double)(sim.nt - 1)), 0, (int)sim.nt - 1);
            }
            m_sim_img_view.afterPlotItems(false, frame_state);
            ImPlot::EndPlot();
        }
        imap.ZoomRate = saved_zoom;

        ImGui::SameLine();
        ImPlot::ColormapScale("##sim_scale", m_sim_vmin, m_sim_vmax, ImVec2(scale_w, kymo_h), "%g", ImPlotColormapScaleFlags_None, to_implot_colormap(m_colormap));

        // Spatial frame slice underneath simulation kymograph — consistent fixed color across all frames
        m_tmp_y.resize(sim.nx);
        for (size_t ix = 0; ix < sim.nx; ix++) {
            m_tmp_y[ix] = sim.y[((size_t)m_sim_time_idx * sim.nx + ix) * sim.n_ode + (size_t)m_sim_state];
        }
        m_sim_slice_view.beginInputMap();
        if (ImPlot::BeginPlot("##sim_slice", ImVec2(-1.0f, -1.0f))) {
            m_sim_slice_view.setupAxes("x", sim_var_name(m_sim_state).c_str(), m_fit_sim_slice_next);
            if (m_fit_sim_slice_next) {
                const double pad = 0.05 * (m_sim_vmax - m_sim_vmin);
                ImPlot::SetupAxesLimits(x0, x1, m_sim_vmin - pad, m_sim_vmax + pad, ImGuiCond_Always);
                m_fit_sim_slice_next = false;
            }
            m_sim_slice_view.drawMinorGrid();
            ImPlot::SetNextLineStyle(ImVec4(0.28f, 0.64f, 0.96f, 1.0f), 2.2f);
            const std::string lbl = fmt::format("t = {:.4f}###sim_slice", sim.t[m_sim_time_idx]);
            ImPlot::PlotLine(lbl.c_str(), sim.x.data(), m_tmp_y.data(), (int)sim.nx);
            m_sim_slice_view.afterPlotItems(is_window_focused, frame_state);
            ImPlot::EndPlot();
        }
        m_sim_slice_view.endInputMap();
    }

    void ProfilePanel::draw(const ArchiveDocument &doc, const SelectionState &sel, const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, const LiveBranchState &live, const SimulationData &sim, float dt_seconds, PlotShortcutFrameState &frame_state)
    {
        if (!ImGui::Begin("Wave Profile & Kymograph")) {
            ImGui::End();
            return;
        }
        const bool win_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

        const ArchiveInfo *info = nullptr;
        if (sel.hasSelection() && sel.archive_index < (int)doc.archives().size()) {
            info = &doc.archives()[sel.archive_index].info;
        }

        if (ImGui::BeginTabBar("##profile_tabs")) {
            if (ImGui::BeginTabItem("Profile")) {
                drawSteadyProfile(doc, info, sol, pinned_sols, pinned_sels, live, win_focused, frame_state);
                ImGui::EndTabItem();
            }
            if (sol && sol->branch_type == BranchType::modulating) {
                if (ImGui::BeginTabItem("Kymograph")) {
                    drawModulatingKymograph(info, *sol, dt_seconds, win_focused, frame_state);
                    ImGui::EndTabItem();
                }
            }
            ImGuiTabItemFlags sim_flags = m_select_sim_tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            if (ImGui::BeginTabItem("Simulation", nullptr, sim_flags)) {
                m_select_sim_tab = false;
                drawSimulationView(sim, dt_seconds, win_focused, frame_state);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::End();
    }
} // namespace TWIST::Gui
