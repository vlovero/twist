#include "bif_points/bif_curve_solver.h"
#include "bif_points/hopf_point.h"
#include "cli/load.h"
#include "cli/model_generation.h"
#include "collocator.h"
#include "continuation.h"
#include "fmt/core.h"
#include "gui/archive_document.h"
#include "gui/compute_backend.h"
#include "h5_archive.h"
#include "libloader.h"
#include "modulating/hopf_branch_solver.h"
#include "modulating/hopf_continuation.h"
#include "numpy_like.h"
#include "postprocess.h"
#include "preprocess/drxd.h"
#include "preprocess/preprocess.h"
#include "preprocess/radau_dg_sim.h"
#include "preprocess/radau_ivp_init.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <omp.h>
#include <stdexcept>
#include <valarray>

namespace TWIST::Gui
{
    /// @brief Bridges TWIST::RunObserver callbacks from the worker thread into LocalBackend queues.
    class LocalRunObserver : public RunObserver
    {
    public:
        explicit LocalRunObserver(LocalBackend *backend) : m_backend(backend)
        {
        }

        bool shouldStop() const override
        {
            return m_backend->m_cancel.load(std::memory_order_relaxed);
        }

        void onProgress(const ProgressEvent &event) override
        {
            m_backend->pushProgress(event);
        }

        void onStep(const LiveStepEvent &event) override
        {
            m_backend->pushStep(event);
        }

        void onLog(const std::string &line, bool is_error) override
        {
            m_backend->pushLog(line, is_error);
        }

        bool flushEachStep() const override
        {
            return true;
        }

    private:
        LocalBackend *m_backend = nullptr;
    };

    namespace
    {
        Modulating::PrecondMode to_hopf_precond(HopfPrecondOption opt)
        {
            switch (opt) {
            case HopfPrecondOption::direct_lagged:
                return Modulating::PrecondMode::DirectLagged;
            case HopfPrecondOption::two_level:
                return Modulating::PrecondMode::TwoLevel;
            case HopfPrecondOption::schur_bdf2:
                return Modulating::PrecondMode::SchurBDF2;
            case HopfPrecondOption::schur_be:
                return Modulating::PrecondMode::SchurBE;
            }
            return Modulating::PrecondMode::DirectLagged;
        }

        Modulating::LocalStageSolverMode to_hopf_local_solver(HopfLocalSolverOption opt)
        {
            switch (opt) {
            case HopfLocalSolverOption::hw:
                return Modulating::LocalStageSolverMode::HairerWanner;
            case HopfLocalSolverOption::bgs:
                return Modulating::LocalStageSolverMode::BlockGaussSeidel;
            case HopfLocalSolverOption::hybrid:
                return Modulating::LocalStageSolverMode::Hybrid;
            case HopfLocalSolverOption::umfpack:
                return Modulating::LocalStageSolverMode::Umfpack;
            case HopfLocalSolverOption::hybrid_umf:
                return Modulating::LocalStageSolverMode::HybridUmfpack;
            }
            return Modulating::LocalStageSolverMode::HybridUmfpack;
        }

        int resolve_param_index(const std::vector<std::string> &params, const std::string &param_name)
        {
            if (param_name == "sps" || param_name == "spatial_period_scale") {
                return (int)params.size() + 1;
            }
#ifdef TEST_WAVE_NUMBER_PARAM
            if (param_name == "wave_number") {
                return (int)params.size() + 2;
            }
#endif
            auto it = std::find(params.begin(), params.end(), param_name);
            if (it == params.end()) {
                throw std::runtime_error(fmt::format("'{}' is not a valid parameter name", param_name));
            }
            return 1 + (int)(it - params.begin());
        }
    } // namespace

    LocalBackend::~LocalBackend()
    {
        requestCancel();
        if (m_worker.joinable()) {
            m_worker.join();
        }
    }

    void LocalBackend::joinFinishedThread()
    {
        if (m_worker.joinable()) {
            m_worker.join();
        }
    }

    int LocalBackend::resolveThreads(int requested) const
    {
        if (requested > 0) {
            return requested;
        }
        return std::max(1, omp_get_max_threads() - 1);
    }

    void LocalBackend::pushProgress(const ProgressEvent &ev)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_progress = ev;
    }

    void LocalBackend::pushStep(const LiveStepEvent &ev)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pending_steps.push_back(ev);
    }

    void LocalBackend::pushLog(const std::string &line, bool is_error)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_pending_logs.push_back({ line, is_error });
    }

    void LocalBackend::finishJob(JobResult res)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress.status_text = res.message;
            m_completed_result = std::move(res);
        }
        m_state.store((int)m_completed_result->final_state, std::memory_order_release);
    }

    void LocalBackend::requestCancel()
    {
        if (isRunning()) {
            m_cancel.store(true, std::memory_order_relaxed);
            m_state.store((int)JobState::stopping, std::memory_order_release);
            pushLog("Cancellation requested...", false);
        }
    }

    JobState LocalBackend::state() const
    {
        return (JobState)m_state.load(std::memory_order_acquire);
    }

    JobKind LocalBackend::activeKind() const
    {
        return (JobKind)m_kind.load(std::memory_order_acquire);
    }

    bool LocalBackend::isRunning() const
    {
        const JobState st = state();
        return st == JobState::running || st == JobState::stopping;
    }

    double LocalBackend::elapsedSeconds() const
    {
        if (!isRunning()) {
            return 0.0;
        }
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - m_start_time).count();
    }

    ProgressEvent LocalBackend::latestProgress()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_progress;
    }

    void LocalBackend::drainLiveSteps(std::vector<LiveStepEvent> &out)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_pending_steps.empty()) {
            out.insert(out.end(), std::make_move_iterator(m_pending_steps.begin()), std::make_move_iterator(m_pending_steps.end()));
            m_pending_steps.clear();
        }
    }

    void LocalBackend::drainLogs(std::vector<LogEntry> &out)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_pending_logs.empty()) {
            out.insert(out.end(), std::make_move_iterator(m_pending_logs.begin()), std::make_move_iterator(m_pending_logs.end()));
            m_pending_logs.clear();
        }
    }

    bool LocalBackend::takeCompletedResult(JobResult &out)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_completed_result.has_value()) {
            return false;
        }
        out = std::move(*m_completed_result);
        m_completed_result.reset();
        return true;
    }

    bool LocalBackend::submitBuild(const BuildRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::build_model);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = fmt::format("Compiling model '{}'...", req.spec_path);
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::build_model;
            try {
                if (!std::filesystem::exists(req.spec_path)) {
                    throw std::runtime_error(fmt::format("Model spec '{}' does not exist", req.spec_path));
                }
                if (!req.source_only && !req.overwrite) {
                    simdjson::dom::parser parser;
                    simdjson::dom::element doc;
                    verified_json_load(req.spec_path, doc, parser);
                    const std::string name = std::string(get_json_string(doc, "name"));
                    const std::string lib_path = fmt::format(".cache/models/lib/{}{}", name, TWIST_LIB_EXT);
                    if (std::filesystem::exists(lib_path)) {
                        throw std::runtime_error(fmt::format("Model '{}' is already compiled at '{}' (overwrite not confirmed)", name, lib_path));
                    }
                }
                pushLog(fmt::format("Building model from '{}' using {}...", req.spec_path, req.compiler), false);
                compile_model(req.spec_path.c_str(), req.compiler.c_str(), req.source_only, true);
                res.final_state = JobState::completed;
                res.message = fmt::format("Compiled model '{}'", std::filesystem::path(req.spec_path).filename().string());
                pushLog(res.message, false);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Build failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitInitialize(const InitializeRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::initialize_wave);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = fmt::format("Initializing wave for '{}' ({})...", std::filesystem::path(req.spec_path).filename().string(), req.parameter_set);
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::initialize_wave;
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));

                simdjson::dom::parser parser;
                simdjson::dom::element doc;
                verified_json_load(req.spec_path, doc, parser);
                const std::string name = std::string(get_json_string(doc, "name"));
                const std::string lib_path = fmt::format(".cache/models/lib/{}{}", name, TWIST_LIB_EXT);
                if (!std::filesystem::exists(lib_path)) {
                    throw std::runtime_error(fmt::format("Model '{}' is not compiled yet. Build it in the Model tab first.", name));
                }

                LibHandle lib = open_shared_library(lib_path);
                func_t func_ode = load_symbol<func_t>(lib, "func_ode");
                func_t fjac_ode = load_symbol<func_t>(lib, "fjac_ode");

                auto diffusion = load_diffusion(doc);
                auto transforms = load_transforms(doc);
                auto system = entry_to_map("system", doc);
                auto params = entry_to_list<std::string>("params", doc, false);
                const size_t node = system.size();
                const double L = get_json_double(doc, "spatial_period");
                std::vector<double> rest_state = entry_to_list<double>("rest_state", doc, false);
                std::vector<std::string> state_vars;
                for (const auto &[k, _] : system) {
                    state_vars.push_back(k);
                }
                for (const auto &[vname, sc] : transforms) {
                    auto it = std::find(state_vars.begin(), state_vars.end(), vname);
                    if (it != state_vars.end()) {
                        rest_state[(size_t)(it - state_vars.begin())] = (rest_state[(size_t)(it - state_vars.begin())] + sc.first) / sc.second;
                    }
                }

                auto psets = get_json_object(doc, "parameter_sets");
                auto pset_obj = get_json_object(psets.value(), req.parameter_set.c_str());
#ifdef TEST_WAVE_NUMBER_PARAM
                std::vector<double> p(params.size() + 3, 0.0);
#else
                std::vector<double> p(params.size() + 2, 0.0);
#endif
                for (auto [pname, val] : pset_obj) {
                    auto it = std::find(params.begin(), params.end(), pname);
                    if (it != params.end()) {
                        p[1 + (size_t)(it - params.begin())] = (double)val;
                    }
                }
                p[params.size() + 1] = 1.0;
#ifdef TEST_WAVE_NUMBER_PARAM
                p[params.size() + 2] = 1.0;
#endif

                const bool is_radau = is_radau_dg_preprocessing_method(req.method);
                pushLog(fmt::format("Running initial wave simulation for '{}' ({})...", name, req.parameter_set), false);

                if (is_radau) {
                    omp_set_max_active_levels(1);
                    func_t func = load_symbol<func_t>(lib, "func");
                    func_t fjac = load_symbol<func_t>(lib, "fjac");
                    pjac_t pjac = load_symbol<pjac_t>(lib, "pjac");
                    const size_t st = radau_dg_stages_for_preprocessing_method(req.method);
                    const double use_max_time = (req.max_time > 0.0) ? req.max_time : req.tf_pde;
                    OpenBLASThreadContext __openblas_context(1);
                    generate_initial_guess_radau(func_ode, fjac_ode, func, fjac, pjac, name.c_str(), req.parameter_set.c_str(), L, p.data(), p.size(), (size_t)req.nx, node, rest_state.data(), req.tf_ode, { req.stim_time, req.stim_dur, req.stim_amp }, diffusion, st, (size_t)req.ncol, (size_t)req.min_nodes, (size_t)req.max_nodes, req.geps, req.steady_tol, req.rtol, req.atol, use_max_time, req.max_steps, req.init_speed, !req.no_adapt, req.center_wave, false, req.refine_rest_state, req.stop_at_ode, false, true);
                }
                else {
                    generate_initial_guess(func_ode, fjac_ode, name.c_str(), req.parameter_set.c_str(), L, p.data(), (size_t)req.nx, node, rest_state.data(), req.tf_ode, req.tf_pde, { req.stim_time, req.stim_dur, req.stim_amp }, diffusion, req.method, false, req.refine_rest_state, req.stop_at_ode);
                }

                res.final_state = JobState::completed;
                res.message = fmt::format("Initialized wave for '{}' ({})", name, req.parameter_set);
                pushLog(res.message, false);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Initialize failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitContinuation(const ContinuationRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::steady_continuation);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = fmt::format("Starting continuation in '{}'...", req.parameter);
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::steady_continuation;
            LocalRunObserver observer(this);
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));

                if (!std::filesystem::exists(req.spec_path)) {
                    throw std::runtime_error(fmt::format("Model spec '{}' does not exist", req.spec_path));
                }

                simdjson::dom::parser parser;
                simdjson::dom::element doc;
                verified_json_load(req.spec_path, doc, parser);
                const std::string name = std::string(get_json_string(doc, "name"));
                const auto params = entry_to_list<std::string>("params", doc, false);
                const int parnum = resolve_param_index(params, req.parameter);

                Collocator collocator;
                LibHandle lib;
                if (req.use_from_data && !req.from_data_file.empty()) {
                    verify_hdf5_file(req.from_data_file);
                    H5::H5File h5data(req.from_data_file, H5F_ACC_RDONLY);
                    std::optional<std::string> req_br = req.from_branch.empty() ? std::nullopt : std::optional<std::string>(req.from_branch);
                    BranchInfo br = resolve_branch(h5data, req_br);
                    collocator = load_collocator_from_h5data_and_index(h5data, br.group_path, req.from_index, (size_t)req.ncol, &lib);
                    h5data.close();
                    if (req.standing_wave && !collocator.isStandingWave()) {
                        collocator.enableStandingWaveMode();
                    }
                }
                else {
                    collocator = load_collocator_from_spec_and_init((size_t)req.ncol, req.spec_path, req.parameter_set, &lib, req.standing_wave);
                }

                collocator.setLinearSolver(req.linear_solver);
                collocator.setModelMetadata(load_model_metadata_from_spec(req.spec_path, req.parameter_set, req.parameter, collocator.getDiffusion(), collocator.getNParam()));
                collocator.setSerializationBranchName(req.branch_name);

                pushLog(fmt::format("Refining initial wave for '{}'...", name), false);
                collocator.solveWithAdaptation(req.solve_nadapt, req.solve_geps, (size_t)req.solve_min_nodes, (size_t)req.solve_max_nodes, req.solve_tol, req.solve_min_damp, req.solve_max_iter, false);
                if (req.add_bumps > 0) {
                    collocator.copyCollocatorDataIntoSelf(extend_to_multiwave_solution(collocator, req.add_bumps));
                    collocator.solveWithAdaptation(req.solve_nadapt, req.solve_geps, (size_t)((req.add_bumps + 1) * req.solve_min_nodes), (size_t)req.solve_max_nodes, req.solve_tol, req.solve_min_damp, req.solve_max_iter, false);
                }

                const double signed_ds = std::abs(req.ds) * (req.backward ? -1.0 : 1.0);
                const bool stop_sign = (!req.allow_speed_sign_change) && (!collocator.isStandingWave());
                ContinuationBounds bounds{ signed_ds, req.dsmin, req.dsmax, req.parmin, req.parmax, req.solve_geps, req.solve_min_nodes, req.solve_max_nodes, req.allow_mesh_adaptation, stop_sign };

                pushLog(fmt::format("Starting continuation: {} in [{:.4g}, {:.4g}], ds={:.3g}", req.parameter, req.parmin, req.parmax, signed_ds), false);
                continuation_work_loop(collocator, parnum, bounds, name, req.parameter_set, req.parameter, req.tag, req.prefix, true, &observer);

                res.output_archive_path = collocator.serializationFilePath();
                res.output_branch_name = req.branch_name;
                res.final_state = m_cancel.load() ? JobState::cancelled : JobState::completed;
                res.message = m_cancel.load() ? "Continuation stopped by user" : fmt::format("Continuation finished -> {}", res.output_archive_path);
                pushLog(res.message, false);
            }
            catch (const H5::Exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("HDF5 error during continuation: {}", e.getDetailMsg());
                pushLog(res.message, true);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Continuation failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitHopf(const HopfRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::hopf_continuation);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = "Initializing Hopf / modulating wave continuation...";
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::hopf_continuation;
            LocalRunObserver observer(this);
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));
                omp_set_max_active_levels(1);
                OpenBLASThreadContext __openblas_context(1);

                simdjson::dom::parser parser;
                simdjson::dom::element doc;
                verified_json_load(req.spec_path, doc, parser);
                const std::string name = std::string(get_json_string(doc, "name"));
                const auto params = entry_to_list<std::string>("params", doc, false);

                Modulating::HopfBranchSolver solver;
                Modulating::HopfSolverConfig cfg;
                cfg.precond_mode = to_hopf_precond(req.precond);
                cfg.outer_solver = req.outer_solver;
                cfg.local_solver = to_hopf_local_solver(req.local_solver);
                cfg.outer_gmres_dim = std::max(1, req.gmres_dim);
                cfg.direct_lag_max = std::max(1, req.direct_lag);
                cfg.outer_recycle_k = std::max(1, req.recycle_k);
                cfg.user_win_M = (req.windows > 0) ? (size_t)req.windows : 0;
                solver.setSolverConfig(cfg);

                verify_hdf5_file(req.source_h5);
                std::string param_name = req.parameter;
                std::string branch_name = req.branch_name;
                bool skip_initial = false;
                int source_idx = req.source_index;

                if (req.resume) {
                    H5::H5File h5file(req.source_h5, H5F_ACC_RDWR);
                    const ArchiveInfo ainfo = read_archive_info(h5file);
                    std::optional<std::string> req_br = req.source_branch.empty() ? std::nullopt : std::optional<std::string>(req.source_branch);
                    BranchInfo chosen = resolve_branch(h5file, req_br);
                    if (param_name.empty()) {
                        param_name = ainfo.continuation_parameter.empty() ? "sps" : ainfo.continuation_parameter;
                    }
                    branch_name = chosen.name;
                    const int idx = std::clamp(req.source_index, 0, std::max(0, (int)chosen.nsolutions - 1));
                    solver.loadFromH5(h5file, chosen.group_path, idx);
                    solver.setSerializationTarget(h5file, chosen.group_path, (int)chosen.nsolutions);
                    skip_initial = true;
                    solver.solveNewton(0.0, 1e-10, 1e-4, 10, false);
                    solver.computeTangent();
                    solver.acceptStep();
                }
                else {
                    H5::H5File h5data(req.source_h5, H5F_ACC_RDONLY);
                    const ArchiveInfo ainfo = read_archive_info(h5data);
                    std::optional<std::string> req_br = req.source_branch.empty() ? std::nullopt : std::optional<std::string>(req.source_branch);
                    BranchInfo parent_br = resolve_branch(h5data, req_br);
                    if (param_name.empty()) {
                        param_name = ainfo.continuation_parameter.empty() ? "sps" : ainfo.continuation_parameter;
                    }
                    const int parnum = req.parameter.empty() ? parent_br.pmask[1] : resolve_param_index(params, param_name);
                    const size_t use_ncol = (req.ncol > 0) ? (size_t)req.ncol : parent_br.nstages;
                    Collocator col;
                    LibHandle hopf_lib;
                    if (use_ncol == parent_br.nstages) {
                        col = Collocator(h5data, parent_br.group_path, req.source_index);
                        hopf_lib = col.getLibHandle();
                    }
                    else {
                        col = load_collocator_from_h5data_and_index(h5data, parent_br.group_path, req.source_index, use_ncol, &hopf_lib);
                    }

                    double omega = 0.0;
                    std::vector<std::complex<double>> psi;
                    H5::Group sols_grp = open_solutions_group(h5data, parent_br);
                    H5::Group sol_grp = sols_grp.openGroup(fmt::format("{}", req.source_index));
                    if (sol_grp.nameExists("hopf_info")) {
                        H5::Group hg = sol_grp.openGroup("hopf_info");
                        double *pr = nullptr, *pi = nullptr;
                        size_t len = 0;
                        if (hg.attrExists("omega")) {
                            read_attr<double>(hg, "omega", omega);
                        }
                        else if (hg.nameExists("omega")) {
                            deserialize(hg, "omega", omega);
                        }
                        deserialize(hg, "psi_real", pr, len);
                        deserialize(hg, "psi_imag", pi, len);
                        if (len == col.NUnknowns() && omega > 0.0) {
                            psi.resize(len);
                            for (size_t i = 0; i < len; i++) {
                                psi[i] = std::complex<double>(pr[i], pi[i]);
                            }
                        }
                        free(pr);
                        free(pi);
                    }
                    h5data.close();

                    if (psi.empty() || omega <= 0.0) {
                        throw std::runtime_error("Selected solution does not contain stored Hopf eigenpair (run Postprocess with Bifurcations first).");
                    }

                    solver.initFromHopfPoint(col, omega, psi.data(), (size_t)req.nt, (size_t)req.ncol_time, parnum);
                    solver.setModelMetadata(load_model_metadata_from_spec(req.spec_path, req.parameter_set, param_name, col.getDiffusion(), col.getNParam()));
                    solver.setParentBranch(parent_br.name == "(root)" ? "" : parent_br.name);
                    if (branch_name.empty()) {
                        branch_name = fmt::format("hopf_from_{}_{}", parent_br.name, req.source_index);
                    }
                }

                Modulating::HopfContinuationBounds bounds;
                bounds.ds = req.ds;
                bounds.dsmin = req.dsmin;
                bounds.dsmax = req.dsmax;
                bounds.parmin = req.parmin;
                bounds.parmax = req.parmax;
                bounds.geps = req.geps;
                bounds.min_nodes_adapt = (size_t)req.min_nodes;
                bounds.max_nodes_adapt = (size_t)req.max_nodes;
                bounds.min_nt_adapt = (size_t)req.min_nt;
                bounds.max_nt_adapt = (size_t)req.max_nt;
                bounds.allow_mesh_adaptation = req.allow_adapt;

                Modulating::hopf_continuation_work_loop(solver, bounds, name, req.parameter_set, param_name, req.tag, req.prefix, false, req.max_steps, req.source_h5, branch_name, source_idx, skip_initial, &observer);

                res.output_archive_path = solver.serializationFilePath().empty() ? req.source_h5 : solver.serializationFilePath();
                res.output_branch_name = branch_name;
                res.final_state = m_cancel.load() ? JobState::cancelled : JobState::completed;
                res.message = m_cancel.load() ? "Hopf continuation stopped by user" : fmt::format("Hopf continuation finished -> {}:{}", res.output_archive_path, branch_name);
                pushLog(res.message, false);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Hopf continuation failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitTwoParam(const TwoParamRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::two_param_continuation);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = "Initializing two-parameter bifurcation continuation...";
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::two_param_continuation;
            LocalRunObserver observer(this);
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));
                omp_set_max_active_levels(1);
                OpenBLASThreadContext __openblas_context(1);

                if (req.p1min >= req.p1max) {
                    throw std::runtime_error(fmt::format("p1min ({}) must be strictly less than p1max ({}).", req.p1min, req.p1max));
                }
                if (req.p2min >= req.p2max) {
                    throw std::runtime_error(fmt::format("p2min ({}) must be strictly less than p2max ({}).", req.p2min, req.p2max));
                }
                if (req.dsmin > req.dsmax) {
                    throw std::runtime_error(fmt::format("dsmin ({}) must be <= dsmax ({}).", req.dsmin, req.dsmax));
                }
                if (!req.forward && !req.backward) {
                    throw std::runtime_error("Select at least one continuation direction (Forward or Backward).");
                }
                if (!std::filesystem::exists(req.spec_path)) {
                    throw std::runtime_error(fmt::format("Model spec '{}' does not exist", req.spec_path));
                }
                verify_hdf5_file(req.source_h5);

                simdjson::dom::parser parser;
                simdjson::dom::element doc;
                verified_json_load(req.spec_path, doc, parser);
                const std::string model_name = std::string(get_json_string(doc, "name"));
                const auto params = entry_to_list<std::string>("params", doc, false);

                auto param_name_from_idx = [&](int idx) -> std::string {
                    if (idx == 0) {
                        return "c";
                    }
                    if (idx >= 1 && (size_t)(idx - 1) < params.size()) {
                        return params[(size_t)(idx - 1)];
                    }
                    if (idx == (int)params.size() + 1) {
                        return "sps";
                    }
                    return fmt::format("param{}", idx);
                };

                Bifurcation::TwoParamConfig cfg;
                cfg.p1min = req.p1min;
                cfg.p1max = req.p1max;
                cfg.p2min = req.p2min;
                cfg.p2max = req.p2max;
                cfg.ds = req.ds;
                cfg.dsmin = req.dsmin;
                cfg.dsmax = req.dsmax;
                cfg.max_steps = req.max_steps;
                cfg.solve_tol = req.solve_tol;
                cfg.solve_geps = req.solve_geps;
                cfg.min_damp = req.min_damp;
                cfg.max_iter = req.max_iter;
                cfg.min_nodes = req.min_nodes;
                cfg.max_nodes = req.max_nodes;
                cfg.allow_adapt = req.allow_adapt;
                cfg.bloch_gamma = req.bloch_gamma;
                cfg.allow_speed_sign_change = req.allow_speed_sign_change;
                cfg.detect_codim2 = req.detect_codim2;
                cfg.forward = req.forward;
                cfg.backward = req.backward;
                cfg.verbose = false;
                cfg.quiet = true;

                H5::H5File h5_in(req.source_h5, H5F_ACC_RDONLY);
                const std::optional<std::string> req_br = req.source_branch.empty() ? std::nullopt : std::optional<std::string>(req.source_branch);
                const BranchInfo br = resolve_branch(h5_in, req_br);
                if (br.nsolutions == 0) {
                    throw std::runtime_error(fmt::format("Branch '{}' contains 0 solutions.", br.name));
                }
                const int idx = std::clamp(req.source_index, 0, (int)br.nsolutions - 1);

                Bifurcation::TwoParamBifSolver solver;
                std::string out_path;
                std::string branch_name;
                std::string parent_branch = br.name;
                int parent_index = idx;
                std::string source_file = req.source_h5;
                bool append_existing = false;

                if (req.resume) {
                    if (req.bif_type != "auto" && !req.bif_type.empty()) {
                        cfg.type = Bifurcation::bif_curve_type_from_name(req.bif_type);
                    }
                    else if (!br.bifurcation_type.empty()) {
                        cfg.type = Bifurcation::bif_curve_type_from_name(br.bifurcation_type);
                    }
                    else {
                        throw std::runtime_error("Could not infer bifurcation type from resumed branch; select a type explicitly.");
                    }
                    cfg.param1_name = !req.param1.empty() ? req.param1 : (!br.parameter1_name.empty() ? br.parameter1_name : param_name_from_idx(br.parameter1_idx));
                    cfg.param2_name = !req.param2.empty() ? req.param2 : (!br.parameter2_name.empty() ? br.parameter2_name : param_name_from_idx(br.parameter2_idx));
                    cfg.param1_idx = resolve_param_index(params, cfg.param1_name);
                    cfg.param2_idx = resolve_param_index(params, cfg.param2_name);
                    if (cfg.bloch_gamma == 0.0 && br.bloch_gamma != 0.0) {
                        cfg.bloch_gamma = br.bloch_gamma;
                    }
                    parent_branch = br.parent_branch;
                    parent_index = br.parent_index;
                    source_file = br.source_file;
                    h5_in.close();

                    pushLog(fmt::format("Resuming two-parameter {} continuation in ({}, {}) from '{}:{}' [{}]...", Bifurcation::bif_curve_type_name(cfg.type), cfg.param1_name, cfg.param2_name, std::filesystem::path(req.source_h5).filename().string(), br.name, idx), false);
                    solver.resumeFromH5(req.source_h5, br.group_path, idx, cfg, req.spec_path);
                    if (!solver.computeTangent(true)) {
                        throw std::runtime_error("Failed to compute continuation tangent when resuming 2-parameter branch.");
                    }
                    if (req.backward && !req.forward) {
                        solver.flipTangentDirection();
                    }
                    out_path = req.source_h5;
                    branch_name = !req.branch_name.empty() ? req.branch_name : br.name;
                    append_existing = req.branch_name.empty();
                }
                else {
                    if (req.param2.empty()) {
                        throw std::runtime_error("Select a second continuation parameter (Parameter 2).");
                    }
                    if (req.bif_type == "auto" || req.bif_type.empty()) {
                        H5::Group sols = open_solutions_group(h5_in, br);
                        H5::Group sg = sols.openGroup(fmt::format("{}", idx));
                        uint64_t st_raw = 0;
                        if (sg.attrExists("solution_type_id")) {
                            read_attr<uint64_t>(sg, "solution_type_id", st_raw);
                        }
                        else if (sg.nameExists("stype")) {
                            ::deserialize(sg, "stype", st_raw);
                        }
                        const SolutionTypes st = (SolutionTypes)st_raw;
                        if (!Bifurcation::infer_bif_curve_type(st, cfg.type)) {
                            throw std::runtime_error(fmt::format("Solution index {} has type '{}' (not a codim-1 bifurcation). Select Fold, Hopf, PD, or BP explicitly.", idx, solution_type_name(st)));
                        }
                    }
                    else {
                        cfg.type = Bifurcation::bif_curve_type_from_name(req.bif_type);
                    }
                    cfg.param1_idx = !req.param1.empty() ? resolve_param_index(params, req.param1) : br.pmask[1];
                    cfg.param1_name = !req.param1.empty() ? req.param1 : param_name_from_idx(cfg.param1_idx);
                    cfg.param2_name = req.param2;
                    cfg.param2_idx = resolve_param_index(params, cfg.param2_name);
                    if (cfg.param1_idx == cfg.param2_idx) {
                        throw std::runtime_error(fmt::format("Parameter 1 and Parameter 2 must be distinct (both are '{}').", cfg.param1_name));
                    }
                    h5_in.close();

                    pushLog(fmt::format("Initializing two-parameter {} continuation in ({}, {}) from '{}:{}' [{}]...", Bifurcation::bif_curve_type_name(cfg.type), cfg.param1_name, cfg.param2_name, std::filesystem::path(req.source_h5).filename().string(), br.name, idx), false);
                    solver.initFromSteadyArchive(req.source_h5, br.group_path, idx, cfg, req.spec_path);
                    if (!solver.polishAtFixedParam2(cfg.solve_tol, cfg.max_iter)) {
                        pushLog(fmt::format("Warning: initial point polish at fixed {}={:.6g} did not reach tol {:.2e}; proceeding.", cfg.param2_name, solver.currentParam2(), cfg.solve_tol), false);
                    }
                    if (!solver.computeTangent(false)) {
                        throw std::runtime_error("Failed to compute initial tangent for two-parameter continuation.");
                    }

                    out_path = fmt::format("{}/{}-{}-{}-{}-{}-{}.h5", req.prefix, model_name, req.parameter_set, Bifurcation::bif_curve_type_name(cfg.type), cfg.param1_name, cfg.param2_name, req.tag);
                    branch_name = !req.branch_name.empty() ? req.branch_name : fmt::format("{}_{}_from_{}", Bifurcation::bif_curve_type_name(cfg.type), cfg.param2_name, idx);
                }

                int total_steps = 0;
                if (req.forward && req.backward && !req.resume) {
                    total_steps += solver.runContinuation(out_path, branch_name, parent_branch, parent_index, source_file, &observer, false);
                    if (!m_cancel.load()) {
                        Bifurcation::TwoParamBifSolver bwd_solver;
                        bwd_solver.initFromSteadyArchive(req.source_h5, br.group_path, idx, cfg, req.spec_path);
                        bwd_solver.polishAtFixedParam2(cfg.solve_tol, cfg.max_iter);
                        bwd_solver.computeTangent(false);
                        bwd_solver.flipTangentDirection();
                        total_steps += bwd_solver.runContinuation(out_path, fmt::format("{}_bwd", branch_name), parent_branch, parent_index, source_file, &observer, false);
                    }
                }
                else {
                    if (req.backward && !req.forward && !req.resume) {
                        solver.flipTangentDirection();
                    }
                    total_steps += solver.runContinuation(out_path, branch_name, parent_branch, parent_index, source_file, &observer, append_existing);
                }

                res.output_archive_path = out_path;
                res.output_branch_name = branch_name;
                res.final_state = m_cancel.load() ? JobState::cancelled : JobState::completed;
                res.message = m_cancel.load() ? fmt::format("Two-parameter continuation stopped by user ({} pts)", total_steps) : fmt::format("Two-parameter continuation finished ({} pts) -> {}", total_steps, out_path);
                pushLog(res.message, false);
            }
            catch (const H5::Exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("HDF5 error during two-parameter continuation: {}", e.getDetailMsg());
                pushLog(res.message, true);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Two-parameter continuation failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitPostprocess(const PostprocessRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::postprocess);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = fmt::format("Postprocessing '{}'...", std::filesystem::path(req.archive_path).filename().string());
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::postprocess;
            res.output_archive_path = req.archive_path;
            LocalRunObserver observer(this);
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));

                verify_hdf5_file(req.archive_path);
                std::vector<std::pair<std::string, std::string>> steady_targets;
                std::vector<std::pair<std::string, std::string>> steady_bif_targets;
                std::vector<std::pair<std::string, std::string>> hopf_targets;

                {
                    H5::H5File f(req.archive_path, H5F_ACC_RDONLY);
                    for (const auto &br : list_branches(f)) {
                        if (!req.branch_names.empty() && std::find(req.branch_names.begin(), req.branch_names.end(), br.name) == req.branch_names.end()) {
                            continue;
                        }
                        if (br.type == BranchType::modulating) {
                            hopf_targets.emplace_back(req.archive_path, br.group_path);
                        }
                        else {
                            steady_targets.emplace_back(req.archive_path, br.group_path);
                            if (br.type != BranchType::pulse) {
                                steady_bif_targets.emplace_back(req.archive_path, br.group_path);
                            }
                        }
                    }
                    f.close();
                }

                // Never prompt on stdin from GUI
                const ExistingDataPolicy safe_policy = (req.policy == ExistingDataPolicy::prompt) ? ExistingDataPolicy::skip_existing : req.policy;

                if (req.compute_spectrum && !steady_targets.empty() && !m_cancel.load()) {
                    pushLog("Computing steady-wave spectra...", false);
                    if (req.less_memory) {
                        evaluate_spectrum_for_each_solution_inplace(steady_targets, req.strategy, safe_policy, &observer);
                    }
                    else {
                        OpenBLASThreadContext __openblas_context(1);
                        evaluate_spectrum_for_each_solution_inplace_distributed(steady_targets, req.strategy, safe_policy, &observer);
                    }
                }

                if (req.compute_floquet && !hopf_targets.empty() && !m_cancel.load()) {
                    pushLog("Computing Floquet multipliers...", false);
                    ProgressEvent pe;
                    pe.fraction = -1.0;
                    pe.status_text = "Computing Floquet multipliers...";
                    pushProgress(pe);
                    if (req.less_memory) {
                        evaluate_floquet_for_each_solution_inplace(hopf_targets, safe_policy);
                    }
                    else {
                        OpenBLASThreadContext __openblas_context(1);
                        evaluate_floquet_for_each_solution_inplace_distributed(hopf_targets, safe_policy);
                    }
                }

                if (req.compute_bifurcations && !m_cancel.load()) {
                    for (const auto &[file, bpath] : steady_bif_targets) {
                        if (m_cancel.load()) {
                            break;
                        }
                        ProgressEvent pe;
                        pe.fraction = -1.0;
                        pe.status_text = fmt::format("Locating bifurcations on '{}'...", bpath);
                        pushProgress(pe);

                        Collocator cache(file, bpath, 0);
                        if (req.bif_saddle && !m_cancel.load()) {
                            pushLog("Locating saddle-node bifurcations...", false);
                            locate_all_saddle_nodes_inplace(file, cache, bpath);
                        }
                        if (req.bif_hopf && !m_cancel.load()) {
                            pushLog("Locating Hopf bifurcations...", false);
                            locate_all_hopf_points_inplace_new(file, bpath);
                        }
                        if (req.bif_branch && !m_cancel.load()) {
                            pushLog("Detecting branch points...", false);
                            detect_all_branch_points_inplace(file, true, bpath);
                        }
                        if (req.bif_pd && !m_cancel.load()) {
                            pushLog("Detecting period-doubling points...", false);
                            detect_all_period_doubling_inplace(file, true, bpath);
                        }
                        if (req.bif_standing && !m_cancel.load()) {
                            pushLog("Locating standing waves...", false);
                            locate_all_standing_waves_inplace(file, bpath);
                        }
                    }
                    for (const auto &[file, bpath] : hopf_targets) {
                        if (m_cancel.load()) {
                            break;
                        }
                        pushLog("Locating Floquet bifurcations...", false);
                        locate_all_floquet_bifurcations_inplace(file, bpath);
                    }
                }

                res.final_state = m_cancel.load() ? JobState::cancelled : JobState::completed;
                res.message = m_cancel.load() ? "Postprocessing cancelled" : "Postprocessing completed";
                pushLog(res.message, false);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Postprocess failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }

    bool LocalBackend::submitSimulate(const SimulateRequest &req)
    {
        if (isRunning()) {
            return false;
        }
        joinFinishedThread();

        m_cancel.store(false);
        m_kind.store((int)JobKind::simulate);
        m_state.store((int)JobState::running);
        m_start_time = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_progress = ProgressEvent{};
            m_progress.status_text = fmt::format("Simulating solution {}...", req.solution_index);
            m_pending_steps.clear();
        }

        m_worker = std::thread([this, req]() {
            JobResult res;
            res.kind = JobKind::simulate;
            LocalRunObserver observer(this);
            try {
                std::lock_guard<std::mutex> h5_lock(h5_global_mutex());
                omp_set_num_threads(resolveThreads(req.nthreads));

                verify_hdf5_file(req.archive_path);
                H5::H5File h5_in(req.archive_path, H5F_ACC_RDONLY);
                const ArchiveInfo ainfo = read_archive_info(h5_in);
                std::optional<std::string> req_br = req.branch_name.empty() ? std::nullopt : std::optional<std::string>(req.branch_name);
                const BranchInfo br = resolve_branch(h5_in, req_br);
                const int nsol = (int)br.nsolutions;
                const int idx = ((req.solution_index % nsol) + nsol) % nsol;
                Collocator collocator(h5_in, br.group_path, idx);
                h5_in.close();

                const ptrdiff_t node = (ptrdiff_t)collocator.getNode();
                const auto diffusion = collocator.getDiffusion();
                const size_t n_ode = (size_t)node - diffusion.size();
                const double c = collocator.waveSpeed();
                const double L = collocator.spatialPeriod();
                const double *p = collocator.p();
                const LibHandle &lib = collocator.getLibHandle();

                double t_end = req.override_time ? req.time_end : ((std::abs(c) > 1e-12) ? (req.nloops * (L / std::abs(c))) : (req.nloops * L));
                if (t_end <= 0.0) {
                    throw std::runtime_error("Simulation end time must be positive");
                }

                const size_t nx = (size_t)std::max(16, req.nspace);
                const size_t nt = (size_t)std::max(10, req.nsample);
                std::vector<double> x = linspace(0.0, 1.0, nx);
                std::vector<double> t = linspace(0.0, t_end, nt);
                std::vector<double> yeval(nt * nx * n_ode, 0.0);

                pushLog(fmt::format("Simulating {}:{} [{}] for t in [0, {:.4f}] ({}x{})...", std::filesystem::path(req.archive_path).filename().string(), br.name, idx, t_end, nt, nx), false);

                if (is_radau_dg_simulation_method(req.method)) {
                    for (double &xv : x) {
                        xv *= L;
                    }
                    RadauDGSimConfig cfg;
                    cfg.st = radau_dg_stages_for_simulation_method(req.method);
                    cfg.atol = req.atol;
                    cfg.rtol = req.rtol;
                    cfg.geps = req.xeps;
                    cfg.allow_adapt = req.adaptive_mesh;
                    cfg.quiet = true;

                    RadauDGSimulator sim;
                    sim.initFromCollocator(collocator, req.vscale, cfg);
                    sim.run(t.back(), nt, t.data(), nx, x.data(), yeval.data(), &observer);
                }
                else {
                    func_t func_ode = load_symbol<func_t>(lib, "func_ode");
                    func_t fjac_ode = load_symbol<func_t>(lib, "fjac_ode");
                    std::vector<double> ynov(nx * n_ode, 0.0);
                    std::vector<double> ywithv((size_t)node, 0.0);
                    for (size_t i = 0; i < nx; i++) {
                        collocator.denseOutput(&x[i], 1, ywithv.data());
                        x[i] *= L;
                        for (ptrdiff_t j = 0, k = 0; j < node; j++, k++) {
                            ynov[i * n_ode + (size_t)k] = ywithv[(size_t)j];
                            for (const auto &[loc, _] : diffusion) {
                                if (loc == k) {
                                    j++;
                                    break;
                                }
                            }
                        }
                        ynov[i * n_ode] *= (1.0 + req.vscale);
                    }

                    std::tuple<double *, double *, long, double> sim_res = { nullptr, nullptr, 0, c };
                    switch (req.method) {
                    case SimulationMethods::DIRK5:
                        sim_res = rxdiff_simulate<Simulation::Tables::DIRK5>(func_ode, fjac_ode, diffusion, nx, x.data(), n_ode, ynov.data(), p, t.back(), req.xeps, req.atol, req.rtol, false, req.adaptive_mesh, nt, t.data(), nx, x.data(), yeval.data(), false);
                        break;
                    case SimulationMethods::DIRK865:
                        sim_res = rxdiff_simulate<Simulation::Tables::DIRK865>(func_ode, fjac_ode, diffusion, nx, x.data(), n_ode, ynov.data(), p, t.back(), req.xeps, req.atol, req.rtol, false, req.adaptive_mesh, nt, t.data(), nx, x.data(), yeval.data(), false);
                        break;
                    case SimulationMethods::DIRK965:
                        sim_res = rxdiff_simulate<Simulation::Tables::DIRK965>(func_ode, fjac_ode, diffusion, nx, x.data(), n_ode, ynov.data(), p, t.back(), req.xeps, req.atol, req.rtol, false, req.adaptive_mesh, nt, t.data(), nx, x.data(), yeval.data(), false);
                        break;
                    case SimulationMethods::DIRK1175:
                        sim_res = rxdiff_simulate<Simulation::Tables::DIRK1175>(func_ode, fjac_ode, diffusion, nx, x.data(), n_ode, ynov.data(), p, t.back(), req.xeps, req.atol, req.rtol, false, req.adaptive_mesh, nt, t.data(), nx, x.data(), yeval.data(), false);
                        break;
                    case SimulationMethods::IIF2:
                        sim_res = rxdiff_simulate_iif2(func_ode, fjac_ode, diffusion, nx, x.data(), n_ode, ynov.data(), p, t.back(), -1, req.atol, req.rtol, false, nt, t.data(), nx, x.data(), yeval.data(), false);
                        break;
                    default:
                        break;
                    }
                    free(std::get<0>(sim_res));
                    free(std::get<1>(sim_res));
                }

                if (!req.save_path.empty()) {
                    std::filesystem::path sp(req.save_path);
                    if (sp.has_parent_path()) {
                        std::filesystem::create_directories(sp.parent_path());
                    }
                    H5::H5File out_file(sp.string(), H5F_ACC_TRUNC);
                    serialize<double, 1>(out_file, "x", x.data(), { (hsize_t)nx });
                    serialize<double, 1>(out_file, "t", t.data(), { (hsize_t)nt });
                    serialize<double, 3>(out_file, "Y", yeval.data(), { (hsize_t)nt, (hsize_t)nx, (hsize_t)n_ode });
                    H5::Group mg = out_file.createGroup("meta_data");
                    serialize<int>(mg, "file_type", FileType::simulation);
                    out_file.close();
                }

                SimulationData sim_data;
                sim_data.valid = true;
                sim_data.label = fmt::format("{}:{}[{}]", std::filesystem::path(req.archive_path).filename().string(), br.name, idx);
                sim_data.source_archive = req.archive_path;
                sim_data.source_branch = br.name;
                sim_data.source_index = idx;
                sim_data.nt = nt;
                sim_data.nx = nx;
                sim_data.n_ode = n_ode;
                sim_data.state_names = ainfo.ode_state_names;
                sim_data.x = std::move(x);
                sim_data.t = std::move(t);
                sim_data.y = std::move(yeval);

                res.simulation = std::move(sim_data);
                res.final_state = m_cancel.load() ? JobState::cancelled : JobState::completed;
                res.message = m_cancel.load() ? "Simulation stopped by user" : fmt::format("Simulation finished (t_end = {:.4f})", t_end);
                pushLog(res.message, false);
            }
            catch (const std::exception &e) {
                res.final_state = JobState::failed;
                res.message = fmt::format("Simulation failed: {}", e.what());
                pushLog(res.message, true);
            }
            finishJob(std::move(res));
        });
        return true;
    }
} // namespace TWIST::Gui
