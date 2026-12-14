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
        void handleShortcuts();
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
