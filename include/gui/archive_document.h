#pragma once

#include "gui/gui_types.h"
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Represents one opened HDF5 continuation archive with cached branch summaries.
    struct OpenArchive
    {
        int id = 0;
        std::string filepath;
        std::string display_name;
        ArchiveInfo info;
        std::vector<BranchPlotData> branches;
        std::filesystem::file_time_type last_write_time{};
        uintmax_t last_file_size = 0;
    };

    /// @brief Global mutex serializing all HDF5 library calls across GUI and worker threads.
    ///
    /// HDF5 built by build.py is not compiled with thread-safety enabled, so all H5Cpp access
    /// from the GUI process must acquire this mutex (except when no other HDF5 calls run).
    std::mutex &h5_global_mutex();

    /// @brief Manages open HDF5 archives, fast branch summary loading, and bounded LRU solution caching.
    class ArchiveDocument
    {
    public:
        ArchiveDocument() = default;

        /// @brief Open (or reload if already open) an HDF5 continuation archive. Returns archive index or -1 on error.
        int openArchive(const std::string &filepath, std::string *err_out = nullptr);

        /// @brief Reload an already-open archive from disk, preserving branch visibility flags where possible.
        bool reloadArchive(int archive_index, std::string *err_out = nullptr);

        /// @brief Close an open archive and evict its entries from the solution cache.
        void closeArchive(int archive_index);

        /// @brief Permanently delete a branch from an open HDF5 archive on disk and reload the archive.
        bool deleteBranch(int archive_index, int branch_index, std::string *err_out = nullptr);

        /// @brief Permanently delete a single solution from a branch on disk, renumber remaining solutions, rebuild summary, and reload.
        bool deleteSolution(int archive_index, int branch_index, int solution_index, std::string *err_out = nullptr);

        /// @brief Check all open archives for external file modifications and reload changed ones (non-blocking if busy).
        bool reloadModifiedArchives(bool skip_if_h5_busy = true);

        /// @brief Load (or fetch from LRU cache) full profile/spectrum/Floquet/kymograph data for a single solution.
        const SolutionCacheEntry *loadSolution(int archive_index, int branch_index, int solution_index, std::string *err_out = nullptr);

        /// @brief Invalidate all cached solutions belonging to a specific archive id.
        void invalidateArchiveCache(int archive_id);

        /// @brief Lazily compute and cache min/max instantaneous wave speeds (--speed-extrema) for a modulating branch.
        bool ensureSpeedExtrema(int archive_index, int branch_index, std::string *err_out = nullptr);

        /// @brief Load a simulation HDF5 file (`x`, `t`, `Y`) into a SimulationData struct.
        static bool loadSimulationFile(const std::string &filepath, SimulationData &out, std::string *err_out = nullptr);

        /// @brief Compute transformed or raw x-coordinates and single-component y-values for a loaded solution.
        static void extractProfileSeries(const SolutionCacheEntry &sol, const ArchiveInfo &info, int state_idx, ProfileXAxis x_mode, bool apply_transforms, std::vector<double> &x_out, std::vector<double> &y_out);

        /// @brief Reconstruct a uniform high-resolution (nt_kymo x nx_kymo) kymograph for one state component
        ///        from serialized Radau IIA / Gauss-Legendre space-time elements.
        static bool reconstructModulatingKymograph(const SolutionCacheEntry &sol, int state_idx, size_t nt_kymo, size_t nx_kymo, std::vector<double> &kymo_out);

        /// @brief Evaluate the exact Radau IIA temporal profile at tau in [0, 1] on the element's native adaptive
        ///        Gauss-Legendre spatial mesh (falling back to linear kymograph interpolation if elements are absent).
        static bool sampleModulatingProfileExact(const SolutionCacheEntry &sol, int state_idx, double tau_val, ProfileXAxis x_mode, double shift, double scale, bool apply_transforms, std::vector<double> &x_out, std::vector<double> &y_out);

        /// @brief Build contiguous stability segments and bifurcation markers for a BranchPlotData.
        static void rebuildBranchDerivedData(BranchPlotData &br);

        const std::vector<OpenArchive> &archives() const
        {
            return m_archives;
        }
        std::vector<OpenArchive> &archives()
        {
            return m_archives;
        }

        /// @brief Find archive index by canonicalized path, or -1 if not open.
        int findArchiveByPath(const std::string &filepath) const;

    private:
        static constexpr size_t kMaxCacheEntries = 32;

        bool readArchiveLocked(const std::string &filepath, OpenArchive &out, std::string *err_out);
        bool readBranchSummaryLocked(const H5::H5File &file, const ArchiveInfo &ainfo, const BranchInfo &binfo, BranchPlotData &out);
        bool readSolutionEntryLocked(const OpenArchive &arc, const BranchPlotData &br, int sol_idx, SolutionCacheEntry &out, std::string *err_out);

        std::vector<OpenArchive> m_archives;
        std::deque<SolutionCacheEntry> m_cache;
        int m_next_archive_id = 1;
        int m_next_color_index = 0;
    };
} // namespace TWIST::Gui
