#include "gui/panel_spectrum.h"
#include "fmt/core.h"
#include "imgui.h"
#include "implot.h"
#include <cmath>

namespace TWIST::Gui
{
    SpectrumPanel::SpectrumPanel()
    {
        constexpr int kCirclePts = 201;
        m_circle_x.resize(kCirclePts);
        m_circle_y.resize(kCirclePts);
        for (int i = 0; i < kCirclePts; i++) {
            const double th = (2.0 * M_PI * (double)i) / (double)(kCirclePts - 1);
            m_circle_x[i] = std::cos(th);
            m_circle_y[i] = std::sin(th);
        }
    }

    void SpectrumPanel::resetViews()
    {
        m_floquet_view.resetAll();
        m_spectrum_view.resetAll();
        m_fit_next = true;
    }

    bool SpectrumPanel::draw(const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, bool job_running, PlotShortcutFrameState &frame_state)
    {
        bool request_compute = false;
        if (!ImGui::Begin("Spectrum & Floquet Plane")) {
            ImGui::End();
            return false;
        }
        const bool win_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

        if (!sol) {
            ImGui::TextDisabled("Select a solution to inspect its spectrum or Floquet multipliers.");
            ImGui::End();
            return false;
        }

        if (sol->branch_type == BranchType::modulating) {
            if (!sol->has_floquet) {
                ImGui::TextDisabled("Floquet multipliers have not been computed for this solution.");
                ImGui::BeginDisabled(job_running);
                if (ImGui::Button("Compute Floquet Multipliers (Postprocess)")) {
                    request_compute = true;
                }
                ImGui::EndDisabled();
                ImGui::End();
                return request_compute;
            }

            if (ImGui::SmallButton("Fit Unit Circle")) {
                m_zoom_origin_next = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Fit All")) {
                m_fit_next = true;
                m_floquet_view.requestHome();
            }
            m_floquet_view.drawModeBadge();

            m_stable_re.clear();
            m_stable_im.clear();
            m_unstable_re.clear();
            m_unstable_im.clear();
            for (size_t i = 0; i < sol->mu_real.size(); i++) {
                const double re = sol->mu_real[i];
                const double im = sol->mu_imag[i];
                if (re * re + im * im > (1.0 + 1e-4) * (1.0 + 1e-4)) {
                    m_unstable_re.push_back(re);
                    m_unstable_im.push_back(im);
                }
                else {
                    m_stable_re.push_back(re);
                    m_stable_im.push_back(im);
                }
            }

            m_floquet_view.beginInputMap();
            if (ImPlot::BeginPlot("##floquet_plot", ImVec2(-1.0f, -1.0f), ImPlotFlags_Equal)) {
                m_floquet_view.setupAxes("Re(mu)", "Im(mu)", m_fit_next);
                if (m_zoom_origin_next) {
                    ImPlot::SetupAxisLimits(ImAxis_X1, -1.5, 1.5, ImGuiCond_Always);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, -1.5, 1.5, ImGuiCond_Always);
                }
                m_zoom_origin_next = false;
                m_fit_next = false;
                m_floquet_view.drawMinorGrid();

                ImPlot::SetNextLineStyle(ImVec4(0.6f, 0.65f, 0.72f, 0.7f), 1.4f);
                ImPlot::PlotLine("|mu| = 1", m_circle_x.data(), m_circle_y.data(), (int)m_circle_x.size());

                // Plot Tab-pinned Floquet overlays
                for (size_t pi = 0; pi < pinned_sols.size() && pi < pinned_sels.size(); pi++) {
                    const SolutionCacheEntry *psol = pinned_sols[pi];
                    if (!psol || psol->branch_type != BranchType::modulating || !psol->has_floquet || psol->mu_real.empty()) {
                        continue;
                    }
                    const ImVec4 pcol = pinned_solution_color((int)pi);
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Diamond, 5.0f, pcol);
                    const std::string lbl = fmt::format("Sol #{}", pinned_sels[pi].solution_index);
                    ImPlot::PlotScatter(lbl.c_str(), psol->mu_real.data(), psol->mu_imag.data(), (int)psol->mu_real.size());
                }

                if (!m_stable_re.empty()) {
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 4.5f, ImVec4(0.28f, 0.64f, 0.96f, 1.0f));
                    ImPlot::PlotScatter("Stable", m_stable_re.data(), m_stable_im.data(), (int)m_stable_re.size());
                }
                if (!m_unstable_re.empty()) {
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 5.5f, ImVec4(0.95f, 0.25f, 0.25f, 1.0f));
                    ImPlot::PlotScatter("Unstable", m_unstable_re.data(), m_unstable_im.data(), (int)m_unstable_re.size());
                }
                m_floquet_view.afterPlotItems(win_focused, frame_state);
                ImPlot::EndPlot();
            }
            m_floquet_view.endInputMap();
        }
        else {
            if (!sol->has_spectrum) {
                ImGui::TextDisabled("Spectrum has not been computed for this solution.");
                ImGui::BeginDisabled(job_running);
                if (ImGui::Button("Compute Spectrum (Postprocess)")) {
                    request_compute = true;
                }
                ImGui::EndDisabled();
                ImGui::End();
                return request_compute;
            }

            if (ImGui::SmallButton("Zoom Near 0")) {
                m_zoom_origin_next = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Fit All")) {
                m_fit_next = true;
                m_spectrum_view.requestHome();
            }
            m_spectrum_view.drawModeBadge();
            ImGui::SameLine();
            ImGui::TextDisabled("(%zu eigenvalues)", sol->lambda_real.size());

            m_stable_re.clear();
            m_stable_im.clear();
            m_unstable_re.clear();
            m_unstable_im.clear();
            for (size_t i = 0; i < sol->lambda_real.size(); i++) {
                const double re = sol->lambda_real[i];
                const double im = sol->lambda_imag[i];
                if (re > 1e-6) {
                    m_unstable_re.push_back(re);
                    m_unstable_im.push_back(im);
                }
                else {
                    m_stable_re.push_back(re);
                    m_stable_im.push_back(im);
                }
            }

            m_spectrum_view.beginInputMap();
            if (ImPlot::BeginPlot("##spectrum_plot", ImVec2(-1.0f, -1.0f))) {
                m_spectrum_view.setupAxes("Re(lambda)", "Im(lambda)", m_fit_next);
                if (m_zoom_origin_next) {
                    ImPlot::SetupAxisLimits(ImAxis_X1, -1.0, 0.5, ImGuiCond_Always);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, -2.0, 2.0, ImGuiCond_Always);
                }
                m_zoom_origin_next = false;
                m_fit_next = false;
                m_spectrum_view.drawMinorGrid();

                const double zero = 0.0;
                ImPlot::SetNextLineStyle(ImVec4(0.75f, 0.75f, 0.75f, 0.6f), 1.3f);
                ImPlot::PlotInfLines("##re_zero", &zero, 1);

                // Plot Tab-pinned spectrum overlays
                for (size_t pi = 0; pi < pinned_sols.size() && pi < pinned_sels.size(); pi++) {
                    const SolutionCacheEntry *psol = pinned_sols[pi];
                    if (!psol || psol->branch_type == BranchType::modulating || !psol->has_spectrum || psol->lambda_real.empty()) {
                        continue;
                    }
                    const ImVec4 pcol = pinned_solution_color((int)pi);
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Diamond, 4.5f, pcol);
                    const std::string lbl = fmt::format("Sol #{}", pinned_sels[pi].solution_index);
                    ImPlot::PlotScatter(lbl.c_str(), psol->lambda_real.data(), psol->lambda_imag.data(), (int)psol->lambda_real.size());
                }

                if (!m_stable_re.empty()) {
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 4.0f, ImVec4(0.28f, 0.64f, 0.96f, 1.0f));
                    ImPlot::PlotScatter("Stable", m_stable_re.data(), m_stable_im.data(), (int)m_stable_re.size());
                }
                if (!m_unstable_re.empty()) {
                    ImPlot::SetNextMarkerStyle(ImPlotMarker_Circle, 5.5f, ImVec4(0.95f, 0.25f, 0.25f, 1.0f));
                    ImPlot::PlotScatter("Unstable", m_unstable_re.data(), m_unstable_im.data(), (int)m_unstable_re.size());
                }
                m_spectrum_view.afterPlotItems(win_focused, frame_state);
                ImPlot::EndPlot();
            }
            m_spectrum_view.endInputMap();
        }

        ImGui::End();
        return request_compute;
    }
} // namespace TWIST::Gui
