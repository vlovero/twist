#pragma once

#include "gui/archive_document.h"
#include "gui/gui_types.h"
#include <vector>

namespace TWIST::Gui
{
    /// @brief Right-top dock panel rendering wave profiles, modulating-wave kymographs, and simulation playback.
    class ProfilePanel
    {
    public:
        ProfilePanel() = default;

        /// @brief Render the Profile / Kymograph / Simulation panel.
        void draw(const ArchiveDocument &doc, const SelectionState &sel, const SolutionCacheEntry *sol, const LiveBranchState &live, const SimulationData &sim, float dt_seconds);

        /// @brief Toggle play/pause for kymograph or simulation animation.
        void togglePlayback()
        {
            m_playing = !m_playing;
        }
        bool isPlaying() const
        {
            return m_playing;
        }
        void selectSimulationTab()
        {
            m_select_sim_tab = true;
        }

    private:
        void drawSteadyProfile(const ArchiveInfo *info, const SolutionCacheEntry *sol, const LiveBranchState &live);
        void drawModulatingKymograph(const ArchiveInfo *info, const SolutionCacheEntry &sol, float dt_seconds);
        void drawSimulationView(const SimulationData &sim, float dt_seconds);

        ProfileXAxis m_x_mode = ProfileXAxis::physical_0_L;
        bool m_apply_transforms = false;
        bool m_show_live_preview = true;
        std::vector<bool> m_state_visible;
        int m_kymo_state = 0;
        int m_kymo_time_idx = 0;
        int m_sim_state = 0;
        int m_sim_time_idx = 0;
        bool m_playing = false;
        float m_playback_fps = 24.0f;
        float m_playback_accum = 0.0f;
        bool m_select_sim_tab = false;
        bool m_fit_profile_next = true;
        bool m_fit_kymo_next = true;
        bool m_fit_sim_next = true;

        // Reusable flat buffers to avoid per-frame heap churn
        std::vector<double> m_tmp_x;
        std::vector<double> m_tmp_y;
        std::vector<double> m_heatmap_buf;
    };
} // namespace TWIST::Gui
