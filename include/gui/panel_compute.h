#pragma once

#include "gui/archive_document.h"
#include "gui/compute_backend.h"
#include "gui/gui_types.h"
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Parsed summary of a model JSON spec for populating GUI dropdowns and status badges.
    struct ModelSpecPreview
    {
        bool valid = false;
        std::string spec_path;
        std::string name;
        std::string error;
        double spatial_period = 0.0;
        std::vector<std::string> state_names;
        std::vector<std::string> param_names;
        std::vector<std::string> parameter_sets;
        bool is_compiled = false;
    };

    /// @brief Tab selection for ComputePanel.
    enum class ComputeTab : int
    {
        model = 0,
        initialize,
        continuation,
        hopf,
        two_param,
        postprocess,
        simulate
    };

    /// @brief Organized tabbed workflow panel for Build, Initialize, Continuation, Hopf, Postprocess, and Simulate.
    class ComputePanel
    {
    public:
        ComputePanel();

        /// @brief Load and parse a model JSON spec to populate dropdowns across tabs.
        void setModelSpec(const std::string &spec_path);

        /// @brief Pre-populate Continuation tab from the currently selected solution and switch to it.
        void prefillContinuationFromSelection(const ArchiveDocument &doc, const SelectionState &sel);

        /// @brief Pre-populate Hopf tab from the currently selected solution and switch to it.
        void prefillHopfFromSelection(const ArchiveDocument &doc, const SelectionState &sel);

        /// @brief Pre-populate Two-Param tab from the currently selected solution and switch to it.
        void prefillTwoParamFromSelection(const ArchiveDocument &doc, const SelectionState &sel);

        /// @brief Pre-populate Postprocess tab from the currently selected archive/branch and switch to it.
        void prefillPostprocessFromSelection(const ArchiveDocument &doc, const SelectionState &sel);

        /// @brief Pre-populate Simulate tab from the currently selected solution and switch to it.
        void prefillSimulateFromSelection(const ArchiveDocument &doc, const SelectionState &sel);

        /// @brief Refresh compiled library status badge for the currently loaded model spec.
        void refreshModelCompiledStatus();

        /// @brief Render the Compute panel. Returns true if the user requested opening the model file browser.
        bool draw(ComputeBackend &backend, const ArchiveDocument &doc, const SelectionState &sel, LiveBranchState &live);

    private:
        void drawModelTab(ComputeBackend &backend, bool &request_browse_model);
        void drawInitializeTab(ComputeBackend &backend);
        void drawContinuationTab(ComputeBackend &backend, LiveBranchState &live);
        void drawHopfTab(ComputeBackend &backend, LiveBranchState &live);
        void drawTwoParamTab(ComputeBackend &backend, LiveBranchState &live);
        void drawPostprocessTab(ComputeBackend &backend, const ArchiveDocument &doc);
        void drawSimulateTab(ComputeBackend &backend, const ArchiveDocument &doc);

        ModelSpecPreview m_spec;
        int m_requested_tab = -1;
        bool m_open_rebuild_modal = false;

        // Per-tab persistent form state
        BuildRequest m_build_req;
        InitializeRequest m_init_req;
        ContinuationRequest m_cont_req;
        HopfRequest m_hopf_req;
        TwoParamRequest m_two_param_req;
        PostprocessRequest m_post_req;
        SimulateRequest m_sim_req;

        char m_spec_buf[512] = { 0 };
        char m_compiler_buf[64] = "g++";
        char m_cont_tag_buf[128] = "gui";
        char m_cont_prefix_buf[256] = ".cache/continuation_data";
        char m_cont_branch_buf[128] = "branch_0";
        char m_hopf_tag_buf[128] = "gui";
        char m_hopf_prefix_buf[256] = ".cache/continuation_data";
        char m_hopf_branch_buf[128] = { 0 };
        char m_tp_tag_buf[128] = "gui";
        char m_tp_prefix_buf[256] = ".cache/continuation_data";
        char m_tp_branch_buf[128] = { 0 };
        char m_sim_save_buf[256] = ".cache/sim_res.h5";
        int m_pset_idx = 0;
        int m_cont_param_idx = 0;
        int m_hopf_param_idx = 0;
        int m_tp_bif_type_idx = 0;
        int m_tp_param1_idx = 0;
        int m_tp_param2_idx = 0;
        int m_post_archive_idx = 0;
        int m_sim_archive_idx = 0;
        int m_sim_branch_idx = 0;
    };
} // namespace TWIST::Gui
