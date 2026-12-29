#pragma once

#include "shared.h"
#include <cstddef>
#include <string>
#include <vector>

namespace TWIST
{
    /// @brief High-level lifecycle state of an asynchronous TWIST computation.
    enum class JobState : int
    {
        idle = 0,
        running,
        stopping,
        completed,
        cancelled,
        failed
    };

    /// @brief Scalar summary plus optional spatial profile snapshot emitted after each accepted continuation step.
    struct LiveStepEvent
    {
        int step_index = 0;
        BranchType branch_type = BranchType::periodic;
        double parameter = 0.0;
        double wave_speed = 0.0;
        double domain_length = 0.0;
        double norm_l2 = 0.0;
        double ds = 0.0;
        size_t nnodes = 0;

        // Modulating-wave fields (zero for steady/standing/pulse branches)
        double period = 0.0;
        double amplitude = 0.0;
        size_t nt = 0;

        // Two-parameter bifurcation fields (zero for 1-parameter branches)
        double parameter2 = 0.0;
        double omega = 0.0;

        // Optional spatial profile snapshot (flat row-major: u[i * node + d])
        std::vector<double> x;
        std::vector<double> u;
        size_t node = 0;
    };

    /// @brief Progress telemetry emitted by long-running TWIST computations.
    struct ProgressEvent
    {
        double fraction = -1.0; ///< [0, 1] for determinate progress, < 0 for indeterminate
        int current_step = 0;
        int total_steps = 0;
        double parameter = 0.0;
        double wave_speed = 0.0;
        double ds = 0.0;
        size_t nnodes = 0;
        std::string status_text;
    };

    /// @brief Optional observer interface for GUI progress reporting, cancellation, and live plotting.
    ///
    /// Passed as a nullable pointer (`observer = nullptr` by default) so CLI runs incur zero overhead.
    struct RunObserver
    {
        virtual ~RunObserver() = default;

        /// @brief Return true when the caller has requested graceful cancellation.
        virtual bool shouldStop() const = 0;

        /// @brief Called periodically with scalar progress telemetry.
        virtual void onProgress(const ProgressEvent &event) = 0;

        /// @brief Called after each newly accepted continuation/Hopf solution step.
        virtual void onStep(const LiveStepEvent &event) = 0;

        /// @brief Called to emit a human-readable diagnostic or status message.
        virtual void onLog(const std::string &line, bool is_error) = 0;

        /// @brief Return true to flush HDF5 archives to disk after every serialized step.
        virtual bool flushEachStep() const
        {
            return true;
        }
    };
} // namespace TWIST
