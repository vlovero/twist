#pragma once

#include "H5Cpp.h"
#include "shared.h"
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace TWIST
{
    /// @brief Coordinate transform applied to a single state variable in a model JSON spec.
    struct StateTransform
    {
        int state_index = 0;
        double shift = 0.0;
        double scale = 1.0;
    };

    /// @brief Self-describing model metadata embedded in HDF5 v2 continuation archives.
    struct ModelMetadata
    {
        std::string name;
        std::string parameter_set;
        std::string continuation_parameter;
        std::string spec_path;
        std::vector<std::string> ode_state_names;
        std::vector<std::string> state_names;
        std::vector<int> ode_state_indices;
        std::vector<std::string> param_names;
        std::vector<StateTransform> transforms;
    };

    /// @brief Metadata describing a single branch inside a v1 or v2 continuation archive.
    struct BranchInfo
    {
        std::string name;                 ///< Branch name (e.g. "branch_0", "from_42", or "(root)" for v1 root)
        std::string group_path;           ///< HDF5 path to branch root (e.g. "branches/branch_0", "hopf_branches/from_42", or "")
        std::string solutions_group_path; ///< HDF5 path containing numeric solution groups "0", "1", ...
        BranchType type = BranchType::periodic;
        ArchiveFormat format = ArchiveFormat::multi_branch_v2;
        size_t nsolutions = 0;
        size_t nstages = 0;
        size_t ncol_time = 0;
        int pmask[2] = { 0, 1 };
        int pulse_pmask[3] = { 0, -1, -1 };
        int sps_idx = -1;
        bool standing_wave = false;
        bool free_length = false;
        double eps0_target = 0.0;
        double eps1_target = 0.0;
        std::string boundary_type;
        std::string parent_branch;
        int parent_index = -1;
        std::string directory;
        std::string cmdline;

        // Two-parameter bifurcation metadata (BranchType::bifurcation_2p)
        std::string bifurcation_type;
        std::string parameter1_name;
        std::string parameter2_name;
        int parameter1_idx = -1;
        int parameter2_idx = -1;
        double bloch_gamma = 0.0;
        std::string source_file;
    };

    /// @brief A single CLI provenance entry recorded in `/meta_data/history/`.
    struct HistoryEntry
    {
        std::string cmdline;
        std::string directory;
        std::string timestamp;
    };

    /// @brief File-level model and provenance metadata read from a v1 or v2 continuation archive.
    struct ArchiveInfo
    {
        ArchiveFormat format = ArchiveFormat::legacy_v1;
        FileType file_type = FileType::continuation;
        std::string model_name;
        std::string parameter_set;
        std::string continuation_parameter;
        std::string spec_path;
        std::string directory;
        std::string cmdline;
        size_t node = 0;
        size_t n_ode = 0;
        size_t np = 0;
        int continuation_param_idx = 1;
        double base_spatial_period = 0.0; ///< Full unscaled spatial period L0
        diffusion_t diffusion;
        std::vector<std::string> state_names;
        std::vector<std::string> ode_state_names;
        std::vector<int> ode_state_indices;
        std::vector<std::string> param_names;
        std::vector<StateTransform> transforms;
        std::vector<HistoryEntry> history;
    };

    /// @brief Per-step scalar summary record appended to a v2 branch's `/summary/` datasets.
    struct BranchSummaryStep
    {
        double parameter = 0.0;
        double wave_speed = 0.0;
        double domain_length = 0.0;
        double norm_l2 = 0.0;
        int solution_type = 0;
        int n_unstable = -1;
        const double *p = nullptr;
        // Pulse-specific
        double eps0 = 0.0;
        double eps1 = 0.0;
        // Modulating-specific
        double period = 0.0;
        double amplitude = 0.0;
        size_t nt = 0;
        // Two-parameter bifurcation specific
        double parameter2 = 0.0;
        double omega = 0.0;
        double g_abs = 0.0;
    };

    /// @brief Convert a BranchType enum to its canonical UTF-8 string name.
    const char *branch_type_name(BranchType type);

    /// @brief Parse a canonical UTF-8 branch type string into a BranchType enum.
    BranchType branch_type_from_name(std::string_view name);

    /// @brief Convert a SolutionTypes enum to its canonical UTF-8 string name.
    const char *solution_type_name(SolutionTypes stype);

    /// @brief Return the self-describing legend string mapping SolutionTypes integers to names.
    std::string solution_type_legend();

    /// @brief Load self-describing ModelMetadata from a model JSON specification file.
    ModelMetadata load_model_metadata_from_spec(const std::string &spec_path, const std::string &parameter_set, const std::string &continuation_parameter, const diffusion_t &diffusion, size_t np);

    /// @brief Fill any missing fields of ModelMetadata with clean fallback names (for unit tests without a JSON spec).
    ModelMetadata complete_model_metadata(const ModelMetadata &meta, const std::string &name, const std::string &parameter_set, const std::string &continuation_parameter, size_t node, size_t np, const diffusion_t &diffusion);

    /// @brief Detect whether an HDF5 file uses the legacy v1 layout or the v2 multi-branch layout.
    ArchiveFormat detect_archive_format(const H5::H5File &file);

    /// @brief Read file-level model and provenance metadata from either a v1 or v2 HDF5 archive.
    ArchiveInfo read_archive_info(const H5::H5File &file);

    /// @brief List all solution branches stored in a v1 or v2 HDF5 archive.
    ///
    /// For v2 files, lists every subgroup under `/branches/`.
    /// For v1 files, includes the root solutions (if any, named `"(root)"`) followed by any `/hopf_branches/*`.
    std::vector<BranchInfo> list_branches(const H5::H5File &file);

    /// @brief Resolve a branch by optional name; auto-selects when unambiguous, or throws with available branches.
    BranchInfo resolve_branch(const H5::H5File &file, const std::optional<std::string> &requested = std::nullopt);

    /// @brief Parse CLI `--from-data` arguments (`<file> [index]`, `<file> <branch> [index]`, or `<file> <branch>:<index>`).
    void resolve_branch_and_index(const H5::H5File &file, const std::vector<std::string> &args, bool index_optional, int default_index, BranchInfo &out_branch, int &out_index);

    /// @brief Open the HDF5 group directly containing numeric solution subgroups (`0`, `1`, ...).
    H5::Group open_solutions_group(const H5::H5File &file, const BranchInfo &br);

    /// @brief Open the HDF5 group representing the branch root (`branches/<name>`, `hopf_branches/<name>`, or `/`).
    H5::Group open_branch_group(const H5::H5File &file, const BranchInfo &br);

    /// @brief Return the current UTC timestamp formatted as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
    std::string current_utc_timestamp();

    /// @brief Append a command provenance record to `/meta_data/history/` of a v2 HDF5 archive.
    ///
    /// Empty arguments default to the current invocation's command line, working directory, and UTC timestamp.
    /// Safe no-op on legacy v1 archives.
    void append_v2_history(H5::H5File &file, const std::string &cmdline = "", const std::string &directory = "", const std::string &timestamp = "");

    /// @brief Convenience overload opening @p filepath read-write and appending a v2 command history entry.
    void append_v2_history(const std::string &filepath, const std::string &cmdline = "", const std::string &directory = "", const std::string &timestamp = "");

    /// @brief Write root attributes, `/meta_data`, `/model`, and empty `/branches` for a new v2 HDF5 archive.
    void init_v2_file_header(H5::H5File &file, const ModelMetadata &meta, FileType file_type, size_t node, size_t np, const diffusion_t &diffusion, double full_L0, int cont_param_idx);

    /// @brief Create a new v2 branch group `/branches/<branch_name>` with attributes, `/discretization`, extendable `/summary`, and `/solutions`.
    H5::Group init_v2_branch_group(H5::H5File &file, const std::string &branch_name, BranchType btype, size_t nstages, const double *P, const int *pmask, size_t np, const std::string &parent_branch = "", int parent_index = -1, size_t ncol_time = 0, bool standing_wave = false, bool free_length = false, const int *pulse_pmask = nullptr, int sps_idx = -1, double eps0_target = 0.0, double eps1_target = 0.0, const std::string &boundary_type = "");

    /// @brief Append one solution step to a v2 branch's extendable `/summary/` datasets and update its `nsolutions` attribute.
    void append_v2_branch_summary(H5::Group &branch_grp, BranchType btype, const BranchSummaryStep &step, size_t np);

    /// @brief Rebuild a v2 branch's `/summary/` datasets and `nsolutions` attribute directly from `/solutions/*`.
    void rebuild_branch_summary(H5::Group &branch_grp, int cont_param_idx, size_t np);

    /// @brief Verify that two archives share the same model and continuation parameter (throws descriptive std::runtime_error on mismatch).
    void verify_model_and_param_compatibility(const ArchiveInfo &dst, const ArchiveInfo &src, bool warn_param_set = true);

    /// @brief Allocate a unique branch name inside a v2 archive, avoiding collisions with existing `/branches/*`.
    std::string allocate_unique_branch_name(const H5::H5File &file, const std::string &preferred, BranchType btype);

    /// @brief Atomically upgrade a legacy v1 HDF5 archive to the v2 multi-branch format in place.
    void upgrade_v1_to_v2(const std::string &filepath, bool quiet = false);

    /// @brief Copy or convert a branch from a v1 or v2 source archive into `/branches/<dst_branch_name>` of a v2 destination archive.
    void copy_branch_to_v2(const H5::H5File &src_file, const BranchInfo &src_br, H5::H5File &dst_file, const std::string &dst_branch_name);

    /// @brief Filter finite generalized eigenvalues, shift the smallest magnitude eigenvalue to 0, and count unstable modes.
    void compute_filtered_shifted_spectrum(const double *alphar, const double *alphai, const double *beta, size_t n, std::vector<double> &lambda_real, std::vector<double> &lambda_imag, int &n_unstable, double &min_abs_lambda);

    /// @brief Reconstruct the physical spatial collocation grid x in [0, L] from normalized subinterval nodes t[0..nnodes-1].
    void reconstruct_collocation_grid(const double *t, size_t nnodes, size_t nstages, double L, std::vector<double> &x_out);

    /// @brief Increment `parent_index` on any v2 branch whose parent is @p parent_branch and whose `parent_index >= inserted_index`.
    void update_child_parent_indices(H5::H5File &file, const std::string &parent_branch, int inserted_index);

    /// @brief Try to locate a JSON model spec path from legacy v1 `meta_data/cmdline` + `meta_data/directory`.
    std::string find_spec_file_from_v1_meta(const H5::Group &meta_group);
} // namespace TWIST
