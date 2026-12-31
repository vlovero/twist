#pragma once

#include "cli/cli_common.h"
#include "cli/cli_hopf.h"
#include "cli/cli_postprocess.h"
#include "gui/gui_types.h"
#include "observer.h"
#include "postprocess.h"
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Request parameters for compiling a model JSON spec.
    struct BuildRequest
    {
        std::string spec_path;
        std::string compiler = "g++";
        bool source_only = false;
        bool overwrite = false;
    };

    /// @brief Request parameters for generating an initial traveling wave.
    struct InitializeRequest
    {
        std::string spec_path;
        std::string parameter_set = "default";
        PreprocessingMethods method = PreprocessingMethods::RADAU_DG2;
        double tf_ode = 500.0;
        double tf_pde = 500.0;
        double stim_time = 50.0;
        double stim_dur = 2.0;
        double stim_amp = 0.4;
        int nx = 600;
        int ncol = 8;
        int min_nodes = 20;
        int max_nodes = 150;
        double geps = 1e-7;
        double steady_tol = 1e-6;
        double rtol = 1e-3;
        double atol = 1e-6;
        double max_time = 0.0;
        int max_steps = 2000;
        double init_speed = 0.0;
        bool no_adapt = false;
        bool center_wave = false;
        bool refine_rest_state = false;
        bool stop_at_ode = false;
        int nthreads = 0; ///< 0 = auto (max_threads - 1)
    };

    /// @brief Request parameters for steady / standing wave continuation.
    struct ContinuationRequest
    {
        std::string spec_path;
        std::string parameter_set = "default";
        std::string parameter = "sps";
        std::string from_data_file;
        std::string from_branch;
        int from_index = 0;
        bool use_from_data = false;
        bool backward = false;
        bool standing_wave = false;
        bool allow_speed_sign_change = false;
        bool allow_mesh_adaptation = true;
        double ds = 0.05;
        double dsmin = 1e-6;
        double dsmax = 0.5;
        double parmin = 0.1;
        double parmax = 5.0;
        int ncol = 10;
        double solve_tol = 0.0;
        double solve_geps = 1e-12;
        double solve_min_damp = 3.0517578125e-5; ///< 0.5^15
        int solve_max_iter = 100;
        int solve_nadapt = 2;
        int solve_min_nodes = 2;
        int solve_max_nodes = -1;
        int add_bumps = 0;
        LinearSolver linear_solver = LinearSolver::tree;
        int nthreads = 0;
        std::string tag = "gui";
        std::string prefix = ".cache/continuation_data";
        std::string branch_name = "branch_0";
    };

    /// @brief Request parameters for modulating wave (Hopf) continuation.
    struct HopfRequest
    {
        std::string spec_path;
        std::string parameter_set = "default";
        std::string parameter; ///< Empty = auto-infer from HDF5
        std::string source_h5;
        std::string source_branch;
        int source_index = 0;
        bool resume = false;
        double parmin = 0.1;
        double parmax = 5.0;
        double ds = 1e-2;
        double dsmin = 1e-6;
        double dsmax = 1e-1;
        double geps = 1e-10;
        int ncol = 0; ///< 0 = auto-infer from HDF5
        int nt = 20;
        int ncol_time = 10;
        int min_nodes = 20;
        int max_nodes = 200;
        int min_nt = 16;
        int max_nt = 30;
        bool allow_adapt = true;
        int max_steps = 5000;
        HopfPrecondOption precond = HopfPrecondOption::direct_lagged;
        Krylov::KrylovMethod outer_solver = Krylov::KrylovMethod::GMRES;
        HopfLocalSolverOption local_solver = HopfLocalSolverOption::hybrid_umf;
        int gmres_dim = 100;
        int windows = 0; ///< 0 = auto
        int direct_lag = 16;
        int recycle_k = 6;
        int nthreads = 0;
        std::string tag = "gui";
        std::string prefix = ".cache/continuation_data";
        std::string branch_name;
    };

    /// @brief Request parameters for two-parameter continuation of codimension-1 bifurcations.
    struct TwoParamRequest
    {
        std::string spec_path;
        std::string parameter_set = "default";
        std::string source_h5;
        std::string source_branch;
        int source_index = 0;
        bool resume = false;
        std::string bif_type = "auto"; ///< "auto", "fold", "hopf", "pd", "bp"
        std::string param1;            ///< Empty = auto-infer from HDF5
        std::string param2;            ///< Required for fresh run; optional override on resume
        double p1min = 0.0;
        double p1max = 5.0;
        double p2min = 0.0;
        double p2max = 5.0;
        double ds = 1e-2;
        double dsmin = 1e-6;
        double dsmax = 1e-1;
        int max_steps = 500;
        bool forward = true;
        bool backward = false;
        double bloch_gamma = 0.0;
        double solve_tol = 0.0;
        double solve_geps = 1e-12;
        double min_damp = 3.0517578125e-5; ///< 0.5^15
        int max_iter = 100;
        int min_nodes = 20;
        int max_nodes = -1;
        bool allow_adapt = true;
        bool allow_speed_sign_change = false;
        bool detect_codim2 = true;
        int nthreads = 0;
        std::string tag = "gui";
        std::string prefix = ".cache/continuation_data";
        std::string branch_name;
    };

    /// @brief Request parameters for postprocessing spectra, Floquet multipliers, and bifurcations.
    struct PostprocessRequest
    {
        std::string archive_path;
        std::vector<std::string> branch_names; ///< Empty = all branches
        bool compute_spectrum = true;
        bool compute_floquet = true;
        bool compute_bifurcations = true;
        SpectrumStrategy strategy = SpectrumStrategy::shiftAndInvert;
        bool less_memory = false;
        ExistingDataPolicy policy = ExistingDataPolicy::skip_existing;
        bool bif_saddle = true;
        bool bif_hopf = true;
        bool bif_branch = true;
        bool bif_pd = true;
        bool bif_standing = true;
        int nthreads = 0;
    };

    /// @brief Request parameters for forward PDE simulation of a computed solution.
    struct SimulateRequest
    {
        std::string archive_path;
        std::string branch_name;
        int solution_index = 0;
        SimulationMethods method = SimulationMethods::RADAU_DG2;
        int nspace = 400;
        int nsample = 250;
        double nloops = 1.0;
        bool override_time = false;
        double time_end = 100.0;
        double vscale = 0.0;
        double atol = 1e-6;
        double rtol = 2e-3;
        double xeps = 2e-3;
        bool adaptive_mesh = false;
        int nthreads = 0;
        std::string save_path = ".cache/sim_res.h5";
    };

    /// @brief Completion summary returned when an asynchronous job finishes.
    struct JobResult
    {
        JobKind kind = JobKind::none;
        JobState final_state = JobState::completed;
        std::string output_archive_path;
        std::string output_branch_name;
        std::string message;
        std::optional<SimulationData> simulation;
    };

    /// @brief Abstract compute backend interface (implemented locally now; extensible to remote SSH RPC later).
    class ComputeBackend
    {
    public:
        virtual ~ComputeBackend() = default;

        virtual bool submitBuild(const BuildRequest &req) = 0;
        virtual bool submitInitialize(const InitializeRequest &req) = 0;
        virtual bool submitContinuation(const ContinuationRequest &req) = 0;
        virtual bool submitHopf(const HopfRequest &req) = 0;
        virtual bool submitTwoParam(const TwoParamRequest &req) = 0;
        virtual bool submitPostprocess(const PostprocessRequest &req) = 0;
        virtual bool submitSimulate(const SimulateRequest &req) = 0;

        virtual void requestCancel() = 0;
        virtual JobState state() const = 0;
        virtual JobKind activeKind() const = 0;
        virtual double elapsedSeconds() const = 0;
        virtual bool isRunning() const = 0;

        virtual ProgressEvent latestProgress() = 0;
        virtual void drainLiveSteps(std::vector<LiveStepEvent> &out) = 0;
        virtual void drainLogs(std::vector<LogEntry> &out) = 0;
        virtual bool takeCompletedResult(JobResult &out) = 0;
    };

    /// @brief In-process multithreaded ComputeBackend linking directly to _twistlib.
    class LocalBackend : public ComputeBackend
    {
    public:
        LocalBackend() = default;
        ~LocalBackend() override;

        bool submitBuild(const BuildRequest &req) override;
        bool submitInitialize(const InitializeRequest &req) override;
        bool submitContinuation(const ContinuationRequest &req) override;
        bool submitHopf(const HopfRequest &req) override;
        bool submitTwoParam(const TwoParamRequest &req) override;
        bool submitPostprocess(const PostprocessRequest &req) override;
        bool submitSimulate(const SimulateRequest &req) override;

        void requestCancel() override;
        JobState state() const override;
        JobKind activeKind() const override;
        double elapsedSeconds() const override;
        bool isRunning() const override;

        ProgressEvent latestProgress() override;
        void drainLiveSteps(std::vector<LiveStepEvent> &out) override;
        void drainLogs(std::vector<LogEntry> &out) override;
        bool takeCompletedResult(JobResult &out) override;

    private:
        friend class LocalRunObserver;

        void joinFinishedThread();
        void pushProgress(const ProgressEvent &ev);
        void pushStep(const LiveStepEvent &ev);
        void pushLog(const std::string &line, bool is_error);
        void finishJob(JobResult res);
        int resolveThreads(int requested) const;

        std::thread m_worker;
        std::atomic<int> m_state{ (int)JobState::idle };
        std::atomic<int> m_kind{ (int)JobKind::none };
        std::atomic<bool> m_cancel{ false };
        std::chrono::steady_clock::time_point m_start_time{};

        mutable std::mutex m_mutex;
        ProgressEvent m_progress;
        std::vector<LiveStepEvent> m_pending_steps;
        std::vector<LogEntry> m_pending_logs;
        std::optional<JobResult> m_completed_result;
    };
} // namespace TWIST::Gui
