#pragma once

#include "gui/archive_document.h"
#include "gui/gui_types.h"
#include "gui/plot_shortcuts.h"
#include <cstdint>
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Colormap presets for kymograph visualization.
    enum class KymoColormap : int
    {
        viridis = 0,
        plasma,
        hot,
        jet
    };

    /// @brief Right-top dock panel rendering wave profiles, modulating-wave kymographs, and simulation playback.
    class ProfilePanel
    {
    public:
        ProfilePanel();
        ~ProfilePanel();

        /// @brief Render the Profile / Kymograph / Simulation panel.
        void draw(const ArchiveDocument &doc, const SelectionState &sel, const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, const LiveBranchState &live, const SimulationData &sim, float dt_seconds, PlotShortcutFrameState &frame_state);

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

        /// @brief Select a single state variable index (modulo node count), mirroring _visualize.py Shift+<digits>+Shift.
        int selectStateIndex(int raw_index, size_t node_count, size_t sim_node_count = 0);

        /// @brief Reset profile/kymograph/simulation views and modulating time slice tau = 0.5 (Escape).
        void resetViews();

    private:
        void drawSteadyProfile(const ArchiveDocument &doc, const ArchiveInfo *info, const SolutionCacheEntry *sol, const std::vector<const SolutionCacheEntry *> &pinned_sols, const std::vector<SelectionState> &pinned_sels, const LiveBranchState &live, bool is_window_focused, PlotShortcutFrameState &frame_state);
        void drawModulatingKymograph(const ArchiveInfo *info, const SolutionCacheEntry &sol, float dt_seconds, bool is_window_focused, PlotShortcutFrameState &frame_state);
        void drawSimulationView(const SimulationData &sim, float dt_seconds, bool is_window_focused, PlotShortcutFrameState &frame_state);

        /// @brief Upload a smooth RGBA8 OpenGL texture (GL_LINEAR) for a 2D kymograph field.
        void uploadKymoTexture(unsigned int &tex_id, const double *field, size_t nt, size_t nx, size_t stride_comp, size_t comp_idx, double shift, double scale, bool apply_xform, double &out_vmin, double &out_vmax);

        PlotViewController m_profile_view;
        PlotViewController m_kymo_img_view;
        PlotViewController m_kymo_slice_view;
        PlotViewController m_sim_img_view;
        PlotViewController m_sim_slice_view;

        ProfileXAxis m_x_mode = ProfileXAxis::physical_0_L;
        KymoColormap m_colormap = KymoColormap::viridis;
        bool m_apply_transforms = false;
        bool m_show_live_preview = true;
        std::vector<bool> m_state_visible;
        int m_kymo_state = 0;
        double m_kymo_tau = 0.5;
        int m_sim_state = 0;
        int m_sim_time_idx = 0;
        bool m_playing = false;
        float m_playback_fps = 24.0f;
        float m_playback_accum = 0.0f;
        bool m_select_sim_tab = false;
        bool m_fit_profile_next = true;
        bool m_fit_kymo_slice_next = true;
        bool m_fit_sim_slice_next = true;

        // Cached OpenGL textures for smooth bilinear kymograph rendering
        unsigned int m_mod_tex = 0;
        std::string m_mod_tex_key;
        double m_mod_vmin = 0.0;
        double m_mod_vmax = 1.0;

        // Cached exact spatial profile slice for modulating waves (avoids recomputation on idle frames)
        std::string m_mod_slice_key;
        std::vector<double> m_mod_slice_x;
        std::vector<double> m_mod_slice_y;

        unsigned int m_sim_tex = 0;
        std::string m_sim_tex_key;
        double m_sim_vmin = 0.0;
        double m_sim_vmax = 1.0;

        // Reusable flat buffers to avoid per-frame heap churn
        std::vector<double> m_mod_kymo_buf;
        std::vector<double> m_tmp_x;
        std::vector<double> m_tmp_y;
        std::vector<uint8_t> m_rgba_buf;
    };
} // namespace TWIST::Gui
