#pragma once

#include "gui/gui_types.h"
#include "gui/plot_shortcuts.h"
#include <vector>

namespace TWIST::Gui
{
    /// @brief Right-bottom dock panel displaying complex spectra (steady/pulse) or Floquet multipliers (modulating).
    class SpectrumPanel
    {
    public:
        SpectrumPanel();

        /// @brief Render the Spectrum / Floquet panel. Returns true if the user clicked "Compute Spectrum / Floquet".
        bool draw(const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, bool job_running, PlotShortcutFrameState &frame_state);

        /// @brief Reset spectrum and Floquet plot views, grid, and scale settings.
        void resetViews();

    private:
        PlotViewController m_floquet_view;
        PlotViewController m_spectrum_view;
        bool m_zoom_origin_next = false;
        bool m_fit_next = false;
        std::vector<double> m_circle_x;
        std::vector<double> m_circle_y;
        std::vector<double> m_stable_re;
        std::vector<double> m_stable_im;
        std::vector<double> m_unstable_re;
        std::vector<double> m_unstable_im;
    };
} // namespace TWIST::Gui
