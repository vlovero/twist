#pragma once

#include "gui/archive_document.h"
#include "gui/gui_types.h"
#include <functional>

namespace TWIST::Gui
{
    /// @brief Action requests emitted by the Explorer panel to the main app / Compute panel.
    struct ExplorerActions
    {
        bool request_open_archive = false;
        bool request_reload_all = false;
        bool request_continue_from_selection = false;
        bool request_hopf_from_selection = false;
        bool request_two_param_from_selection = false;
        bool request_simulate_selection = false;
        bool request_postprocess_branch = false;
        bool request_delete_solution = false;
        int delete_branch_archive_idx = -1;
        int delete_branch_idx = -1;
        int reload_archive_idx = -1;
        int close_archive_idx = -1;
    };

    /// @brief Left-dock Explorer & Inspector panel showing open archives, branches, and selected solution metadata.
    class ExplorerPanel
    {
    public:
        ExplorerPanel() = default;

        /// @brief Render the Explorer panel and return any user-triggered actions.
        ExplorerActions draw(ArchiveDocument &doc, SelectionState &sel, const SolutionCacheEntry *selected_sol, bool job_running);
    };
} // namespace TWIST::Gui
