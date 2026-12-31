#pragma once

#include "H5Cpp.h"
#include "cli/load.h"
#include "collocator.h"
#include "fmt/format.h"
#include "h5_archive.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

/// @brief Compile-time string literal wrapper for passing model names as template parameters.
template <size_t N>
struct StringLiteral
{
    constexpr StringLiteral(const char (&str)[N])
    {
        std::copy_n(str, N, value);
    }

    char value[N];
};

/// @brief Extract the last @p nparam constraint rows from a CSC Jacobian into a dense row-major buffer.
/// @param V Output buffer (reallocated to A.nrows * nparam doubles). Caller owns and must free(V).
/// @param A Sparse CSC Jacobian matrix.
/// @param nparam Number of trailing parameter/phase constraint rows to extract.
inline void make_V(double *&V, const TWIST::Sparse::RealCSCMatrix &A, const ptrdiff_t nparam)
{
    int64_t i, j, k, l, start, stop;
    // allocate V
    V = (double *)realloc(V, (size_t)A.nrows * (size_t)nparam * sizeof(double));
    // zero out V
    memset(V, 0, (size_t)A.nrows * (size_t)nparam * sizeof(double));
    // extract last nparam rows from CSC matrix
    for (i = 0; i < A.ncols; i++) {
        start = A.Ap[i];
        stop = A.Ap[i + 1];
        for (j = stop - nparam; j < stop; j++) {
            if (j < start) {
                continue;
            }
            k = A.Ai[j];
            if (k < (A.nrows - nparam)) {
                continue;
            }
            l = k - A.nrows + nparam;
            V[i * nparam + l] = A.Ax[j];
        }
    }
}

/// @brief Select a periodic branch from an open v1 or v2 HDF5 continuation archive.
/// @param file Open HDF5 continuation archive.
/// @param out_branch Output branch metadata if a usable periodic branch is found.
/// @return True if a branch with at least one solution was found; false otherwise.
inline bool select_periodic_branch(const H5::H5File &file, TWIST::BranchInfo &out_branch)
{
    const std::vector<TWIST::BranchInfo> branches = TWIST::list_branches(file);
    if (branches.empty()) {
        return false;
    }

    // Prefer the primary periodic branch ("branch_0" in v2 or "(root)" in v1).
    for (const auto &br : branches) {
        if (br.type == TWIST::BranchType::periodic && br.nsolutions > 0 && (br.name == "branch_0" || br.name == "(root)")) {
            out_branch = br;
            return true;
        }
    }

    // Fall back to the first periodic branch with at least one solution.
    for (const auto &br : branches) {
        if (br.type == TWIST::BranchType::periodic && br.nsolutions > 0) {
            out_branch = br;
            return true;
        }
    }

    return false;
}

/// @brief Locate a continuation HDF5 archive for @p model_name under `.cache/continuation_data/`.
///
/// Search order:
/// 1. `.cache/continuation_data/<model_name>-default-sps-latest.h5`
/// 2. Any `.cache/continuation_data/<model_name>-default-sps-*.h5` containing a periodic branch
/// 3. Any `.cache/continuation_data/<model_name>-default-*.h5` containing a periodic branch
///
/// @param model_name Model name prefix (e.g. "fhn", "tp06", "br_lca").
/// @return Path to the matching HDF5 archive, or an empty string if none is found.
inline std::string find_continuation_archive(const std::string &model_name)
{
    namespace fs = std::filesystem;
    const fs::path cache_dir(".cache/continuation_data");
    if (!fs::exists(cache_dir) || !fs::is_directory(cache_dir)) {
        return "";
    }

    auto has_usable_branch = [](const fs::path &p) -> bool {
        try {
            H5::H5File file(p.string(), H5F_ACC_RDONLY);
            TWIST::BranchInfo br;
            return select_periodic_branch(file, br);
        }
        catch (...) {
            return false;
        }
    };

    const fs::path preferred = cache_dir / fmt::format("{}-default-sps-latest.h5", model_name);
    if (fs::exists(preferred) && has_usable_branch(preferred)) {
        return preferred.string();
    }

    const std::string sps_prefix = fmt::format("{}-default-sps-", model_name);
    const std::string default_prefix = fmt::format("{}-default-", model_name);
    std::vector<fs::path> sps_candidates;
    std::vector<fs::path> other_candidates;

    for (const auto &entry : fs::directory_iterator(cache_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path &p = entry.path();
        if (p.extension() != ".h5") {
            continue;
        }
        const std::string fname = p.filename().string();
        if (fname.rfind(sps_prefix, 0) == 0) {
            sps_candidates.push_back(p);
        }
        else if (fname.rfind(default_prefix, 0) == 0) {
            other_candidates.push_back(p);
        }
    }

    std::sort(sps_candidates.begin(), sps_candidates.end());
    for (const auto &p : sps_candidates) {
        if (has_usable_branch(p)) {
            return p.string();
        }
    }

    std::sort(other_candidates.begin(), other_candidates.end());
    for (const auto &p : other_candidates) {
        if (has_usable_branch(p)) {
            return p.string();
        }
    }

    return "";
}

/// @brief Load a TWIST::Collocator for a benchmark model using the current v2 (and legacy v1) archive layout.
///
/// Prefers an existing continuation archive under `.cache/continuation_data/` (explicitly selecting
/// its primary periodic branch so multi-branch v2 archives load cleanly). If no continuation archive
/// exists for @p model_name, falls back to loading `example_models/<model_name>.json` together with
/// `.cache/models/init_data/<model_name>-default.h5`.
///
/// @param model_name Model name (e.g. "fhn", "tp06", "br_lca", "tnnp_full_m_p").
/// @param solution_index Solution index within the selected branch (default 0).
/// @param fallback_ncol Collocation stages used when falling back to model spec + init data (default 10).
/// @return Loaded TWIST::Collocator instance.
inline TWIST::Collocator load_benchmark_collocator(const std::string &model_name, const int solution_index = 0, const size_t fallback_ncol = 10)
{
    namespace fs = std::filesystem;

    const std::string archive_path = find_continuation_archive(model_name);
    if (!archive_path.empty()) {
        H5::H5File file(archive_path, H5F_ACC_RDONLY);
        TWIST::BranchInfo br;
        if (!select_periodic_branch(file, br)) {
            throw std::runtime_error(fmt::format("No periodic branch with solutions found in '{}'", archive_path));
        }
        return TWIST::Collocator(file, br.group_path, solution_index);
    }

    const std::string spec_path = fmt::format("example_models/{}.json", model_name);
    const std::string init_path = fmt::format(".cache/models/init_data/{}-default.h5", model_name);
    if (fs::exists(spec_path) && fs::exists(init_path)) {
        return load_collocator_from_spec_and_init(fallback_ncol, spec_path, "default");
    }

    throw std::runtime_error(fmt::format("Could not load benchmark data for model '{}': no continuation archive in '.cache/continuation_data/' and missing '{}' or '{}'", model_name, spec_path, init_path));
}
