#pragma once

#include "h5_archive.h"
#include "observer.h"
#include "shared.h"
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Quantity displayed on the vertical axis of the dispersion / bifurcation diagram.
    enum class DispersionYAxis : int
    {
        wave_speed = 0,
        l2_norm,
        amplitude,
        period,
        domain_length,
        parameter2,
        omega
    };

    /// @brief Horizontal coordinate convention for wave profile plots.
    enum class ProfileXAxis : int
    {
        normalized_0_1 = 0,
        physical_0_L,
        centered_half_L
    };

    /// @brief UI color theme selection.
    enum class ThemeMode : int
    {
        dark = 0,
        light
    };

    /// @brief Kind of background computation submitted through ComputeBackend.
    enum class JobKind : int
    {
        none = 0,
        build_model,
        initialize_wave,
        import_wave,
        steady_continuation,
        hopf_continuation,
        two_param_continuation,
        postprocess,
        simulate
    };

    /// @brief Mode for the built-in filesystem modal browser.
    enum class FileBrowserMode : int
    {
        open_archive = 0,
        open_model_spec,
        open_import_data,
        save_export
    };

    /// @brief Pre-extracted bifurcation marker point for dispersion plotting and tooltips.
    struct BifurcationMarker
    {
        int solution_index = 0;
        SolutionTypes type = SolutionTypes::regular;
        double parameter = 0.0;
        double wave_speed = 0.0;
        double norm_l2 = 0.0;
        double amplitude = 0.0;
        double period = 0.0;
        double domain_length = 0.0;
        double parameter2 = 0.0;
        double omega = 0.0;
    };

    /// @brief Contiguous run of indices with uniform stability classification for segmented plotting.
    struct StabilitySegment
    {
        int start_idx = 0;
        int end_idx = 0;   ///< Inclusive end index
        int stability = 0; ///< 0 = unknown, 1 = stable, 2 = unstable
    };

    /// @brief Cached summary arrays for one branch inside an open HDF5 archive.
    struct BranchPlotData
    {
        BranchInfo info;
        bool visible = true;
        bool has_stability = false;
        int color_index = 0;

        // Parallel arrays of length nsolutions
        std::vector<double> parameter;
        std::vector<double> wave_speed;
        std::vector<double> domain_length;
        std::vector<double> norm_l2;
        std::vector<int> solution_type;
        std::vector<int> n_unstable;
        std::vector<double> period;
        std::vector<double> amplitude;
        std::vector<size_t> nt;
        std::vector<double> parameter2;
        std::vector<double> omega;

        // Lazily computed min/max instantaneous wave speed envelopes for modulating branches (--speed-extrema)
        bool has_speed_extrema = false;
        std::vector<double> wave_speed_min;
        std::vector<double> wave_speed_max;

        // Derived plot helpers
        std::vector<StabilitySegment> segments;
        std::vector<BifurcationMarker> markers;

        /// @brief Return the y-axis data pointer for the requested DispersionYAxis.
        const std::vector<double> &ySeries(DispersionYAxis axis) const
        {
            switch (axis) {
            case DispersionYAxis::wave_speed:
                return wave_speed;
            case DispersionYAxis::l2_norm:
                return norm_l2;
            case DispersionYAxis::amplitude:
                return amplitude;
            case DispersionYAxis::period:
                return period;
            case DispersionYAxis::domain_length:
                return domain_length;
            case DispersionYAxis::parameter2:
                return parameter2;
            case DispersionYAxis::omega:
                return omega;
            }
            return wave_speed;
        }
    };

    /// @brief Single temporal Radau IIA dG element's spatial mesh and stage states for exact space-time evaluation.
    struct HopfTemporalElement
    {
        size_t npts = 0;              ///< Spatial collocation points: (nnodes - 1) * (nstages + 1) + 1
        std::vector<double> t;        ///< Spatial subinterval nodes in [0, 1], length nnodes
        std::vector<double> h;        ///< Spatial subinterval widths, length nnodes - 1
        std::vector<double> y_stages; ///< Flat row-major [st * npts * node]
    };

    /// @brief Serialized space-time Radau IIA / Gauss-Legendre element representation of a modulating wave.
    struct HopfSpaceTimeData
    {
        bool valid = false;
        size_t nt = 0;                             ///< Number of temporal elements
        size_t nstages = 0;                        ///< Spatial Gauss-Legendre collocation stages
        size_t ncol_time = 0;                      ///< Temporal Radau IIA stages (2..10)
        size_t node = 0;                           ///< Number of ODE state components
        std::vector<double> tau;                   ///< Temporal element boundaries in [0, 1], length nt + 1
        std::vector<HopfTemporalElement> elements; ///< Length nt
    };

    /// @brief On-demand loaded data for a single inspected solution (cached in LRU).
    struct SolutionCacheEntry
    {
        int archive_id = -1;
        int branch_index = -1;
        int solution_index = -1;
        BranchType branch_type = BranchType::periodic;

        // Scalar metadata
        double parameter = 0.0;
        double wave_speed = 0.0;
        double domain_length = 0.0;
        double norm_l2 = 0.0;
        double period = 0.0;
        double amplitude = 0.0;
        size_t nnodes = 0;
        size_t node = 0;
        SolutionTypes solution_type = SolutionTypes::regular;
        int n_unstable = -1;
        std::vector<double> p;

        // Spatial profile (flat row-major: u[i * node + d], length npts * node)
        std::vector<double> x;
        std::vector<double> u;
        size_t npts = 0;

        // Complex spectrum (steady/standing/pulse)
        bool has_spectrum = false;
        std::vector<double> lambda_real;
        std::vector<double> lambda_imag;

        // Floquet multipliers (modulating)
        bool has_floquet = false;
        std::vector<double> mu_real;
        std::vector<double> mu_imag;

        // Modulating wave kymograph: flat row-major kymo_u[(k * kymo_nx + j) * node + d] (fallback when elements absent)
        bool has_kymograph = false;
        size_t kymo_nt = 0;
        size_t kymo_nx = 0;
        std::vector<double> kymo_t;
        std::vector<double> kymo_x;
        std::vector<double> kymo_u;

        // Full space-time Radau/GL element data for high-resolution kymograph and exact profile reconstruction
        HopfSpaceTimeData spacetime;
    };

    /// @brief Loaded or freshly computed PDE simulation result (for kymograph + animated playback).
    struct SimulationData
    {
        bool valid = false;
        std::string label;
        std::string source_archive;
        std::string source_branch;
        int source_index = -1;
        size_t nt = 0;
        size_t nx = 0;
        size_t n_ode = 0;
        std::vector<std::string> state_names;
        std::vector<double> x;
        std::vector<double> t;
        std::vector<double> y; ///< Flat row-major: y[(it * nx + ix) * n_ode + d]
    };

    /// @brief Currently selected solution in the workspace.
    struct SelectionState
    {
        int archive_index = -1;
        int branch_index = -1;
        int solution_index = -1;
        bool hasSelection() const
        {
            return archive_index >= 0 && branch_index >= 0 && solution_index >= 0;
        }
        void clear()
        {
            archive_index = -1;
            branch_index = -1;
            solution_index = -1;
        }
    };

    /// @brief Live streaming curve points accumulated while a continuation/Hopf job is running.
    struct LiveBranchState
    {
        bool active = false;
        BranchType branch_type = BranchType::periodic;
        std::string label;
        std::vector<double> parameter;
        std::vector<double> wave_speed;
        std::vector<double> domain_length;
        std::vector<double> norm_l2;
        std::vector<double> period;
        std::vector<double> amplitude;
        std::vector<double> parameter2;
        std::vector<double> omega;
        std::vector<double> latest_x;
        std::vector<double> latest_u;
        size_t latest_node = 0;

        void clear()
        {
            active = false;
            label.clear();
            parameter.clear();
            wave_speed.clear();
            domain_length.clear();
            norm_l2.clear();
            period.clear();
            amplitude.clear();
            parameter2.clear();
            omega.clear();
            latest_x.clear();
            latest_u.clear();
            latest_node = 0;
        }

        const std::vector<double> &ySeries(DispersionYAxis axis) const
        {
            switch (axis) {
            case DispersionYAxis::wave_speed:
                return wave_speed;
            case DispersionYAxis::l2_norm:
                return norm_l2;
            case DispersionYAxis::amplitude:
                return amplitude;
            case DispersionYAxis::period:
                return period;
            case DispersionYAxis::domain_length:
                return domain_length;
            case DispersionYAxis::parameter2:
                return parameter2;
            case DispersionYAxis::omega:
                return omega;
            }
            return wave_speed;
        }
    };

    /// @brief Single console log entry with error flag.
    struct LogEntry
    {
        std::string text;
        bool is_error = false;
    };

    /// @brief Return short human-readable label for a DispersionYAxis enum value.
    inline const char *dispersion_y_axis_label(DispersionYAxis axis)
    {
        switch (axis) {
        case DispersionYAxis::wave_speed:
            return "Wave Speed (c)";
        case DispersionYAxis::l2_norm:
            return "L2 Norm";
        case DispersionYAxis::amplitude:
            return "Oscillation Amplitude (A)";
        case DispersionYAxis::period:
            return "Modulation Period (T)";
        case DispersionYAxis::domain_length:
            return "Domain Length (L)";
        case DispersionYAxis::parameter2:
            return "Parameter 2";
        case DispersionYAxis::omega:
            return "Hopf Frequency (omega)";
        }
        return "Wave Speed (c)";
    }

    /// @brief Return short marker abbreviation for a bifurcation SolutionTypes value.
    inline const char *bifurcation_short_label(SolutionTypes stype)
    {
        switch (stype) {
        case SolutionTypes::saddleNode:
            return "SN";
        case SolutionTypes::branchPoint:
            return "BP";
        case SolutionTypes::torusPoint:
            return "H";
        case SolutionTypes::foldPeriodic:
            return "LPC";
        case SolutionTypes::periodDoubling:
            return "PD";
        case SolutionTypes::neimarkSacker:
            return "NS";
        case SolutionTypes::standingWave:
            return "SW";
        case SolutionTypes::cusp:
            return "CP";
        case SolutionTypes::bogdanovTakens:
            return "BT";
        case SolutionTypes::generalizedHopf:
            return "GH";
        case SolutionTypes::zeroHopf:
            return "ZH";
        case SolutionTypes::doubleHopf:
            return "HH";
        case SolutionTypes::foldFlip:
            return "LPPD";
        default:
            return "";
        }
    }
} // namespace TWIST::Gui
