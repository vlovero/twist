#pragma once

#include "gui/archive_document.h"
#include "gui/gui_types.h"

namespace TWIST::Gui
{
    /// @brief Center-dock interactive ImPlot bifurcation / dispersion diagram with live streaming overlay.
    class DispersionPanel
    {
    public:
        DispersionPanel() = default;

        /// @brief Render the dispersion/bifurcation plot panel, updating @p sel on click or scrubber drag.
        void draw(ArchiveDocument &doc, const LiveBranchState &live, SelectionState &sel, bool allow_h5_reads = true);

        DispersionYAxis yAxis() const
        {
            return m_y_axis;
        }
        void setYAxis(DispersionYAxis axis)
        {
            m_y_axis = axis;
            m_fit_next_frame = true;
        }
        void requestAutoFit()
        {
            m_fit_next_frame = true;
        }

    private:
        DispersionYAxis m_y_axis = DispersionYAxis::wave_speed;
        bool m_show_stability = true;
        bool m_show_bifurcations = true;
        bool m_speed_extrema = false;
        bool m_live_autofit = false;
        bool m_fit_next_frame = false;
        bool m_fit_live_next_frame = false;
        size_t m_last_live_count = 0;
    };
} // namespace TWIST::Gui
