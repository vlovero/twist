#pragma once

#include "gui/archive_document.h"
#include "gui/compute_backend.h"
#include "gui/file_browser.h"
#include "gui/gui_types.h"
#include "gui/panel_compute.h"
#include "gui/panel_console.h"
#include "gui/panel_dispersion.h"
#include "gui/panel_explorer.h"
#include "gui/panel_profile.h"
#include "gui/panel_spectrum.h"
#include "gui/plot_shortcuts.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct GLFWwindow;

namespace TWIST::Gui
{
    /// @brief Top-level native C++ ImGui + ImPlot application orchestrating all panels and backend jobs.
    class GuiApp
    {
    public:
        GuiApp();
        ~GuiApp();

        /// @brief Initialize GLFW, OpenGL 3.2 Core, Dear ImGui (docking), and ImPlot.
        bool init(const std::vector<std::string> &initial_files);

        /// @brief Run the main render/event loop until the user closes the window.
        int run();

    private:
        void applyTheme(ThemeMode mode);
        void buildDefaultDockLayout(unsigned int dockspace_id);
        void drawMenuBar();
        void handleShortcuts(const SolutionCacheEntry *selected_sol);
        void toggleFullscreen();
        void pinCurrentSolution(const SolutionCacheEntry *selected_sol);
        void clearPinnedSolutions();
        void logSelectedSolutionInfo(const SolutionCacheEntry *selected_sol);
        void capturePlotRegionToPendingBuffer(const PlotCaptureRegion &region);
        void pumpBackendEvents();
        void validateSelection();
        void drawConfirmDeleteModal();
        void openPathFromCliOrDialog(const std::string &path);

        /// @brief Kind of destructive HDF5 deletion awaiting user confirmation.
        enum class DeleteTargetKind : int
        {
            none = 0,
            solution,
            branch
        };

        /// @brief Pending deletion target shown in the "Are you sure?" modal dialog.
        struct PendingDelete
        {
            DeleteTargetKind kind = DeleteTargetKind::none;
            int archive_index = -1;
            int branch_index = -1;
            int solution_index = -1;
            std::string archive_name;
            std::string branch_name;
            size_t branch_nsolutions = 0;
        };

        GLFWwindow *m_window = nullptr;
        std::string m_ini_path;
        ThemeMode m_theme = ThemeMode::dark;
        bool m_reset_layout = false;
        bool m_layout_initialized = false;
        bool m_show_shortcuts_modal = false;
        bool m_show_about_modal = false;
        bool m_open_delete_modal = false;
        PendingDelete m_pending_delete;
        double m_last_watch_time = 0.0;

#ifndef __APPLE__
        // Fullscreen window restore state ('f' / Ctrl+F) on non-macOS platforms
        bool m_is_fullscreen = false;
        int m_windowed_x = 100;
        int m_windowed_y = 100;
        int m_windowed_w = 1480;
        int m_windowed_h = 920;
#endif

        // _visualize.py Shift+<digits>+Shift state-variable selector
        bool m_shift_activated = false;
        std::string m_digits_entered;

        // Tab-pinned solution overlays (copied to avoid LRU pointer invalidation)
        std::vector<SelectionState> m_pinned_solutions;
        std::vector<SolutionCacheEntry> m_pinned_cache;

        // Per-frame plot shortcut state and pending PNG capture buffer ('s' / Ctrl+S)
        PlotShortcutFrameState m_plot_frame;
        std::vector<uint8_t> m_pending_capture_rgba;
        int m_pending_capture_w = 0;
        int m_pending_capture_h = 0;

        ArchiveDocument m_doc;
        SelectionState m_selection;
        LiveBranchState m_live;
        SimulationData m_sim;
        std::unique_ptr<ComputeBackend> m_backend;

        FileBrowser m_file_browser;
        ExplorerPanel m_explorer;
        DispersionPanel m_dispersion;
        ProfilePanel m_profile;
        SpectrumPanel m_spectrum;
        ComputePanel m_compute;
        ConsolePanel m_console;
    };
} // namespace TWIST::Gui
