#include "gui/panel_dispersion.h"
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
        ImVec4 branch_palette_color(int idx)
        {
            static const ImVec4 kPalette[] = {
                ImVec4(0.26f, 0.59f, 0.98f, 1.0f),
                ImVec4(0.95f, 0.61f, 0.16f, 1.0f),
                ImVec4(0.30f, 0.78f, 0.48f, 1.0f),
                ImVec4(0.78f, 0.44f, 0.92f, 1.0f),
                ImVec4(0.92f, 0.36f, 0.56f, 1.0f),
                ImVec4(0.24f, 0.78f, 0.84f, 1.0f),
            };
            const int n = (int)(sizeof(kPalette) / sizeof(kPalette[0]));
            return kPalette[((idx % n) + n) % n];
        }

        double marker_y_value(const BifurcationMarker &m, DispersionYAxis axis)
        {
            switch (axis) {
            case DispersionYAxis::wave_speed:
                return m.wave_speed;
            case DispersionYAxis::l2_norm:
                return m.norm_l2;
            case DispersionYAxis::amplitude:
                return m.amplitude;
            case DispersionYAxis::period:
                return m.period;
            case DispersionYAxis::domain_length:
                return m.domain_length;
            case DispersionYAxis::parameter2:
                return m.parameter2;
            case DispersionYAxis::omega:
                return m.omega;
            }
            return m.wave_speed;
        }

        ImPlotMarker marker_shape_for_type(SolutionTypes st)
        {
            switch (st) {
            case SolutionTypes::saddleNode:
                return ImPlotMarker_Square;
            case SolutionTypes::torusPoint:
                return ImPlotMarker_Diamond;
            case SolutionTypes::branchPoint:
                return ImPlotMarker_Up;
            case SolutionTypes::periodDoubling:
                return ImPlotMarker_Down;
            case SolutionTypes::neimarkSacker:
                return ImPlotMarker_Asterisk;
            case SolutionTypes::standingWave:
                return ImPlotMarker_Cross;
            case SolutionTypes::foldPeriodic:
                return ImPlotMarker_Plus;
            default:
                return ImPlotMarker_Circle;
            }
        }

        ImVec4 marker_color_for_type(SolutionTypes st)
        {
            switch (st) {
            case SolutionTypes::saddleNode:
                return ImVec4(0.98f, 0.75f, 0.15f, 1.0f);
            case SolutionTypes::torusPoint:
                return ImVec4(0.96f, 0.28f, 0.28f, 1.0f);
            case SolutionTypes::branchPoint:
                return ImVec4(0.32f, 0.85f, 0.45f, 1.0f);
            case SolutionTypes::periodDoubling:
                return ImVec4(0.84f, 0.42f, 0.96f, 1.0f);
            case SolutionTypes::neimarkSacker:
                return ImVec4(0.20f, 0.85f, 0.90f, 1.0f);
            case SolutionTypes::standingWave:
                return ImVec4(0.98f, 0.50f, 0.20f, 1.0f);
            default:
                return ImVec4(0.95f, 0.95f, 0.95f, 1.0f);
            }
        }
    } // namespace

    void DispersionPanel::draw(ArchiveDocument &doc, const LiveBranchState &live, SelectionState &sel, const std::vector<SelectionState> &pinned, PlotShortcutFrameState &frame_state, bool allow_h5_reads)
    {
        if (!ImGui::Begin("Dispersion / Bifurcation Diagram")) {
            ImGui::End();
            return;
        }
        const bool win_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

        // Top toolbar
        ImGui::SetNextItemWidth(190.0f);
        if (ImGui::BeginCombo("Y-Axis", dispersion_y_axis_label(m_y_axis))) {
            const DispersionYAxis all_axes[] = { DispersionYAxis::wave_speed, DispersionYAxis::l2_norm, DispersionYAxis::amplitude, DispersionYAxis::period, DispersionYAxis::domain_length, DispersionYAxis::parameter2, DispersionYAxis::omega };
            for (auto ax : all_axes) {
                const bool is_sel = (ax == m_y_axis);
                if (ImGui::Selectable(dispersion_y_axis_label(ax), is_sel)) {
                    m_y_axis = ax;
                    m_fit_next_frame = true;
                }
                if (is_sel) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::Checkbox("Stability", &m_show_stability);
        ImGui::SameLine();
        ImGui::Checkbox("Bifurcations", &m_show_bifurcations);
        if (m_y_axis == DispersionYAxis::wave_speed) {
            ImGui::SameLine();
            if (ImGui::Checkbox("Speed Extrema", &m_speed_extrema)) {
                m_fit_next_frame = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Plot min and max instantaneous wave speed envelopes for modulating branches (--speed-extrema)");
            }
        }
        ImGui::SameLine();
        ImGui::Checkbox("Live Auto-Fit", &m_live_autofit);
        ImGui::SameLine();
        if (ImGui::Button("Fit View")) {
            m_fit_next_frame = true;
            m_view.requestHome();
        }
        m_view.drawModeBadge();
        if (!pinned.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.95f, 0.56f, 0.16f, 1.0f), "[%zu Pinned]", pinned.size());
        }
        if (live.active && !live.parameter.empty()) {
            ImGui::SameLine();
            if (ImGui::Button("Fit Live")) {
                m_fit_live_next_frame = true;
            }
            ImGui::SameLine();
            if (live.branch_type == BranchType::modulating && !live.amplitude.empty()) {
                ImGui::TextColored(ImVec4(0.18f, 0.92f, 0.62f, 1.0f), "Live: %zu pts | p=%.5g | c=%.5g | A=%.2e | T=%.4g", live.parameter.size(), live.parameter.back(), live.wave_speed.back(), live.amplitude.back(), live.period.back());
            }
            else if (live.branch_type == BranchType::bifurcation_2p && !live.parameter2.empty()) {
                if (!live.omega.empty() && live.omega.back() > 0.0) {
                    ImGui::TextColored(ImVec4(0.18f, 0.92f, 0.62f, 1.0f), "Live 2P: %zu pts | p1=%.5g | p2=%.5g | w=%.5g", live.parameter.size(), live.parameter.back(), live.parameter2.back(), live.omega.back());
                }
                else {
                    ImGui::TextColored(ImVec4(0.18f, 0.92f, 0.62f, 1.0f), "Live 2P: %zu pts | p1=%.5g | p2=%.5g | c=%.5g", live.parameter.size(), live.parameter.back(), live.parameter2.back(), live.wave_speed.back());
                }
            }
            else {
                ImGui::TextColored(ImVec4(0.18f, 0.92f, 0.62f, 1.0f), "Live: %zu pts | p=%.5g | c=%.5g", live.parameter.size(), live.parameter.back(), live.wave_speed.back());
            }
        }

        // Determine X-axis label from active archive
        std::string x_label = "Continuation Parameter";
        if (sel.archive_index >= 0 && sel.archive_index < (int)doc.archives().size()) {
            const auto &pname = doc.archives()[sel.archive_index].info.continuation_parameter;
            if (!pname.empty()) {
                x_label = pname;
            }
        }
        else if (!doc.archives().empty() && !doc.archives()[0].info.continuation_parameter.empty()) {
            x_label = doc.archives()[0].info.continuation_parameter;
        }

        const float scrubber_h = ImGui::GetFrameHeightWithSpacing() + 4.0f;
        const ImVec2 plot_size(-1.0f, std::max(180.0f, ImGui::GetContentRegionAvail().y - scrubber_h));

        const size_t cur_live_count = live.active ? live.parameter.size() : 0;
        const bool new_live_points = live.active && (cur_live_count > m_last_live_count);
        if (!live.active) {
            m_last_live_count = 0;
        }
        else {
            m_last_live_count = cur_live_count;
        }

        // Only trigger one-shot AutoFit on explicit Fit View, or on the exact frame new live points arrive (never locking user pan/zoom)
        const bool should_autofit_all = m_fit_next_frame || (new_live_points && m_live_autofit);

        m_view.beginInputMap();
        if (ImPlot::BeginPlot("##dispersion_plot", plot_size)) {
            m_view.setupAxes(x_label.c_str(), dispersion_y_axis_label(m_y_axis), should_autofit_all);
            m_fit_next_frame = false;
            m_view.drawMinorGrid();

            // One-shot zoom onto just the live streaming branch (especially helpful for emerging Hopf branches)
            if (m_fit_live_next_frame && live.active && !live.parameter.empty()) {
                const auto &lxs = live.parameter;
                const auto &lys = live.ySeries(m_y_axis);
                if (lys.size() == lxs.size()) {
                    double xmin = lxs[0], xmax = lxs[0], ymin = lys[0], ymax = lys[0];
                    for (size_t i = 1; i < lxs.size(); i++) {
                        xmin = std::min(xmin, lxs[i]);
                        xmax = std::max(xmax, lxs[i]);
                        ymin = std::min(ymin, lys[i]);
                        ymax = std::max(ymax, lys[i]);
                    }
                    const double dx = std::max(1e-4 * (1.0 + std::abs(xmin)), 0.15 * (xmax - xmin));
                    const double dy = std::max(1e-4 * (1.0 + std::abs(ymin)), 0.15 * (ymax - ymin));
                    ImPlot::SetupAxisLimits(ImAxis_X1, xmin - dx, xmax + dx, ImGuiCond_Always);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, ymin - dy, ymax + dy, ImGuiCond_Always);
                }
                m_fit_live_next_frame = false;
            }

            // If the user manually pans or zooms the plot, immediately yield control by turning off Live Auto-Fit
            if (ImPlot::IsPlotHovered()) {
                if (ImGui::IsMouseDragging(ImGuiMouseButton_Left) || ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
                    m_live_autofit = false;
                }
            }

            // Lazily compute speed extrema for visible modulating branches when enabled
            if (m_speed_extrema && m_y_axis == DispersionYAxis::wave_speed && allow_h5_reads) {
                for (int ai = 0; ai < (int)doc.archives().size(); ai++) {
                    for (int bi = 0; bi < (int)doc.archives()[ai].branches.size(); bi++) {
                        const auto &br = doc.archives()[ai].branches[bi];
                        if (br.visible && br.info.type == BranchType::modulating && !br.has_speed_extrema) {
                            doc.ensureSpeedExtrema(ai, bi);
                        }
                    }
                }
            }

            // Plot all visible archive branches
            for (int ai = 0; ai < (int)doc.archives().size(); ai++) {
                const auto &arc = doc.archives()[ai];
                for (int bi = 0; bi < (int)arc.branches.size(); bi++) {
                    const auto &br = arc.branches[bi];
                    if (!br.visible || br.parameter.empty()) {
                        continue;
                    }
                    const auto &xs = br.parameter;
                    const bool use_extrema = m_speed_extrema && (m_y_axis == DispersionYAxis::wave_speed) && (br.info.type == BranchType::modulating) && br.has_speed_extrema && (br.wave_speed_min.size() == xs.size()) && (br.wave_speed_max.size() == xs.size());
                    const auto &ys = use_extrema ? br.wave_speed_min : br.ySeries(m_y_axis);
                    if (ys.size() != xs.size()) {
                        continue;
                    }

                    const std::string legend_base = fmt::format("{}:{}", arc.display_name, br.info.name);
                    const ImVec4 base_col = branch_palette_color(br.color_index);

                    auto plot_curve_series = [&](const std::vector<double> &y_data, const std::string &id_prefix, bool show_legend) {
                        if (m_show_stability && br.has_stability && !br.segments.empty()) {
                            bool labeled = !show_legend;
                            for (size_t si = 0; si < br.segments.size(); si++) {
                                const auto &seg = br.segments[si];
                                const int count = seg.end_idx - seg.start_idx + 1;
                                if (count <= 0) {
                                    continue;
                                }
                                ImVec4 col = base_col;
                                float weight = 2.4f;
                                if (seg.stability == 1) {
                                    col = ImVec4(0.90f, 0.24f, 0.24f, 1.0f);
                                    weight = 3.0f;
                                }
                                else if (seg.stability == 2) {
                                    col = ImVec4(0.55f, 0.58f, 0.65f, 0.85f);
                                    weight = 1.6f;
                                }
                                ImPlot::SetNextLineStyle(col, weight);
                                const std::string seg_label = labeled ? fmt::format("##{}_{}", id_prefix, si) : legend_base;
                                ImPlot::PlotLine(seg_label.c_str(), &xs[seg.start_idx], &y_data[seg.start_idx], count);
                                labeled = true;
                            }
                        }
                        else {
                            ImPlot::SetNextLineStyle(base_col, 2.4f);
                            const std::string lbl = show_legend ? legend_base : fmt::format("##{}", id_prefix);
                            ImPlot::PlotLine(lbl.c_str(), xs.data(), y_data.data(), (int)xs.size());
                        }
                    };

                    plot_curve_series(ys, legend_base, true);
                    if (use_extrema) {
                        plot_curve_series(br.wave_speed_max, fmt::format("{}_upper", legend_base), false);
                    }

                    // Plot bifurcation markers
                    if (m_show_bifurcations && !br.markers.empty()) {
                        for (const auto &m : br.markers) {
                            const double mx = m.parameter;
                            const double my = use_extrema ? br.wave_speed_min[m.solution_index] : marker_y_value(m, m_y_axis);
                            ImPlot::SetNextMarkerStyle(marker_shape_for_type(m.type), 6.5f, marker_color_for_type(m.type), 1.5f);
                            const std::string mlabel = fmt::format("##bif_{}_{}_{}", ai, bi, m.solution_index);
                            ImPlot::PlotScatter(mlabel.c_str(), &mx, &my, 1);
                            const char *abbr = bifurcation_short_label(m.type);
                            if (abbr[0] != '\0') {
                                ImPlot::Annotation(mx, my, marker_color_for_type(m.type), ImVec2(6.0f, -10.0f), false, "%s", abbr);
                            }
                            if (use_extrema) {
                                const double my_hi = br.wave_speed_max[m.solution_index];
                                ImPlot::SetNextMarkerStyle(marker_shape_for_type(m.type), 6.5f, marker_color_for_type(m.type), 1.5f);
                                const std::string mlabel_hi = fmt::format("##bif_hi_{}_{}_{}", ai, bi, m.solution_index);
                                ImPlot::PlotScatter(mlabel_hi.c_str(), &mx, &my_hi, 1);
                            }
                        }
                    }
                }
            }

            // Plot live streaming continuation curve if active
            if (live.active && !live.parameter.empty()) {
                const auto &lxs = live.parameter;
                const auto &lys = live.ySeries(m_y_axis);
                if (lys.size() == lxs.size()) {
                    const std::string llabel = live.label.empty() ? "Live Continuation" : fmt::format("Live: {}", live.label);
                    ImPlot::SetNextLineStyle(ImVec4(0.18f, 0.92f, 0.62f, 1.0f), 2.8f);
                    if (lxs.size() <= 60) {
                        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 4.0f, ImVec4(0.18f, 0.92f, 0.62f, 1.0f));
                    }
                    ImPlot::PlotLine(llabel.c_str(), lxs.data(), lys.data(), (int)lxs.size());

                    // Highlight leading edge
                    const double head_x = lxs.back();
                    const double head_y = lys.back();
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 7.5f, ImVec4(1.0f, 0.92f, 0.25f, 1.0f), 2.0f);
                    ImPlot::PlotScatter("##live_head", &head_x, &head_y, 1);
                }
            }

            // Highlight Tab-pinned solutions with distinct cycle colors
            for (int pi = 0; pi < (int)pinned.size(); pi++) {
                const auto &ps = pinned[pi];
                if (!ps.hasSelection() || ps.archive_index >= (int)doc.archives().size()) {
                    continue;
                }
                const auto &arc = doc.archives()[ps.archive_index];
                if (ps.branch_index >= (int)arc.branches.size()) {
                    continue;
                }
                const auto &br = arc.branches[ps.branch_index];
                const bool use_extrema = m_speed_extrema && (m_y_axis == DispersionYAxis::wave_speed) && (br.info.type == BranchType::modulating) && br.has_speed_extrema && (ps.solution_index < (int)br.wave_speed_min.size()) && (ps.solution_index < (int)br.wave_speed_max.size());
                const auto &ys = use_extrema ? br.wave_speed_min : br.ySeries(m_y_axis);
                if (ps.solution_index < (int)br.parameter.size() && ps.solution_index < (int)ys.size()) {
                    const double px = br.parameter[ps.solution_index];
                    const double py = ys[ps.solution_index];
                    const ImVec4 pcol = pinned_solution_color(pi);
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 6.5f, pcol, 2.0f);
                    const std::string plbl = fmt::format("##pinned_pt_{}", pi);
                    ImPlot::PlotScatter(plbl.c_str(), &px, &py, 1);
                    if (use_extrema) {
                        const double py_hi = br.wave_speed_max[ps.solution_index];
                        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 6.5f, pcol, 2.0f);
                        const std::string plbl_hi = fmt::format("##pinned_pt_hi_{}", pi);
                        ImPlot::PlotScatter(plbl_hi.c_str(), &px, &py_hi, 1);
                    }
                }
            }

            // Highlight currently selected solution
            if (sel.hasSelection() && sel.archive_index < (int)doc.archives().size()) {
                const auto &arc = doc.archives()[sel.archive_index];
                if (sel.branch_index < (int)arc.branches.size()) {
                    const auto &br = arc.branches[sel.branch_index];
                    const bool use_extrema = m_speed_extrema && (m_y_axis == DispersionYAxis::wave_speed) && (br.info.type == BranchType::modulating) && br.has_speed_extrema && (sel.solution_index < (int)br.wave_speed_min.size()) && (sel.solution_index < (int)br.wave_speed_max.size());
                    const auto &ys = use_extrema ? br.wave_speed_min : br.ySeries(m_y_axis);
                    if (sel.solution_index < (int)br.parameter.size() && sel.solution_index < (int)ys.size()) {
                        const double sx = br.parameter[sel.solution_index];
                        const double sy = ys[sel.solution_index];
                        ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 7.0f, ImVec4(1.0f, 0.88f, 0.15f, 1.0f), 2.2f);
                        ImPlot::PlotScatter("##selected_pt", &sx, &sy, 1);
                        if (use_extrema) {
                            const double sy_hi = br.wave_speed_max[sel.solution_index];
                            ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 7.0f, ImVec4(1.0f, 0.88f, 0.15f, 1.0f), 2.2f);
                            ImPlot::PlotScatter("##selected_pt_hi", &sx, &sy_hi, 1);
                        }
                    }
                }
            }

            // Click-to-select nearest point on any visible branch (disabled while Zoom-to-Rect mode is active)
            if (!m_view.isZoomRectMode() && ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                const ImVec2 mouse_px = ImGui::GetMousePos();
                double best_dist_sq = 18.0 * 18.0; // 18px picking radius
                SelectionState best_sel;

                auto consider_point = [&](int ai, int bi, int k, double px_val, double py_val) {
                    const ImVec2 pt_px = ImPlot::PlotToPixels(px_val, py_val);
                    const double dx = (double)(pt_px.x - mouse_px.x);
                    const double dy = (double)(pt_px.y - mouse_px.y);
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < best_dist_sq) {
                        best_dist_sq = d2;
                        best_sel.archive_index = ai;
                        best_sel.branch_index = bi;
                        best_sel.solution_index = k;
                    }
                };

                for (int ai = 0; ai < (int)doc.archives().size(); ai++) {
                    const auto &arc = doc.archives()[ai];
                    for (int bi = 0; bi < (int)arc.branches.size(); bi++) {
                        const auto &br = arc.branches[bi];
                        if (!br.visible) {
                            continue;
                        }
                        const bool use_extrema = m_speed_extrema && (m_y_axis == DispersionYAxis::wave_speed) && (br.info.type == BranchType::modulating) && br.has_speed_extrema && (br.wave_speed_min.size() == br.parameter.size()) && (br.wave_speed_max.size() == br.parameter.size());
                        const auto &ys = use_extrema ? br.wave_speed_min : br.ySeries(m_y_axis);
                        const int n = (int)std::min(br.parameter.size(), ys.size());
                        for (int k = 0; k < n; k++) {
                            consider_point(ai, bi, k, br.parameter[k], ys[k]);
                            if (use_extrema) {
                                consider_point(ai, bi, k, br.parameter[k], br.wave_speed_max[k]);
                            }
                        }
                    }
                }

                if (best_sel.hasSelection()) {
                    sel = best_sel;
                }
            }

            m_view.afterPlotItems(win_focused, frame_state);
            ImPlot::EndPlot();
        }
        m_view.endInputMap();

        // Bottom solution index scrubber
        if (sel.hasSelection() && sel.archive_index < (int)doc.archives().size()) {
            const auto &arc = doc.archives()[sel.archive_index];
            if (sel.branch_index < (int)arc.branches.size()) {
                const auto &br = arc.branches[sel.branch_index];
                const int max_idx = std::max(0, (int)br.info.nsolutions - 1);
                if (ImGui::SmallButton("<")) {
                    sel.solution_index = std::max(0, sel.solution_index - 1);
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(-60.0f);
                ImGui::SliderInt("##sol_scrub", &sel.solution_index, 0, max_idx, "Solution %d");
                ImGui::SameLine();
                if (ImGui::SmallButton(">")) {
                    sel.solution_index = std::min(max_idx, sel.solution_index + 1);
                }
            }
        }
        else {
            ImGui::TextDisabled("Tip: Click any point on the dispersion diagram or use Left/Right arrows to inspect solutions.");
        }

        ImGui::End();
    }
} // namespace TWIST::Gui
