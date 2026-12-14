#include "modulating/hopf_continuation.h"
#include "cli/colors.h"
#include "continuation.h"
#include "fmt/core.h"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <signal.h>

static volatile sig_atomic_t hopf_sigint_received = 0;

static void hopf_sigint_handler(int)
{
    hopf_sigint_received = 1;
}

namespace TWIST::Modulating
{
    static void emit_hopf_step(TWIST::RunObserver *observer, const HopfBranchSolver &solver, int step_idx, double alpha, double amp, double parmin, double parmax, double ds, const std::string &parameter)
    {
        if (!observer) {
            return;
        }

        TWIST::LiveStepEvent ev;
        ev.step_index = step_idx;
        ev.branch_type = TWIST::BranchType::modulating;
        ev.parameter = alpha;
        ev.wave_speed = solver.waveSpeed();
        ev.domain_length = solver.spatialPeriod();
        ev.norm_l2 = solver.solutionNormL2();
        ev.ds = std::abs(ds);
        ev.nnodes = solver.maxSpatialNodes();
        ev.period = solver.period();
        ev.amplitude = amp;
        ev.nt = solver.nt();
        observer->onStep(ev);

        TWIST::ProgressEvent prog;
        if (parmax > parmin) {
            double frac = (alpha - parmin) / (parmax - parmin);
            prog.fraction = std::max(0.0, std::min(1.0, frac));
        }
        else {
            prog.fraction = -1.0;
        }
        prog.current_step = step_idx + 1;
        prog.total_steps = 0;
        prog.parameter = alpha;
        prog.wave_speed = ev.wave_speed;
        prog.ds = std::abs(ds);
        prog.nnodes = ev.nnodes;
        prog.status_text = fmt::format("Hopf step {} | {}={:.5e} | A={:.3e} | T={:.5f} | c={:.5f} | {}x{}", step_idx, parameter, alpha, amp, ev.period, ev.wave_speed, ev.nt, ev.nnodes);
        observer->onProgress(prog);
    }

    void hopf_continuation_work_loop(HopfBranchSolver &solver, HopfContinuationBounds &bounds, const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix, bool verbose, int max_steps, const std::string &target_h5_path, const std::string &branch_name, int source_index, bool skip_initial_serialize, TWIST::RunObserver *observer)
    {
        if (!observer) {
            signal(SIGINT, &hopf_sigint_handler);
            hopf_sigint_received = 0;
        }

        auto log_msg = [&](const std::string &msg, bool is_err = false) {
            if (observer) {
                observer->onLog(msg, is_err);
            }
            else {
                fmt::println("{}", msg);
            }
        };

        const double parmin = bounds.parmin;
        const double parmax = bounds.parmax;
        double ds = std::abs(bounds.ds);

        const double alpha0 = solver.continuationParam();
        double alpha = alpha0;
        double alpha_prev = alpha0;
        bool classified_branch = false;
        bool already_failed = false;
        int emitted_step = 0;

        LocationBar pbar(parmin, parmax);

        solver.resetTimingStats();
        const double t_loop_start = omp_get_wtime();

        if (!skip_initial_serialize) {
            solver.serialize(name, parameter_set, parameter, tag, prefix, TWIST::SolutionTypes::torusPoint, target_h5_path, branch_name, source_index);
            emit_hopf_step(observer, solver, emitted_step++, alpha0, 0.0, parmin, parmax, ds, parameter);
        }

        log_msg(fmt::format("Starting modulating wave continuation at {} = {:.6e}, c = {:.6f}, T = {:.6f}", parameter, alpha0, solver.waveSpeed(), solver.period()));

        for (int step = 1; step <= max_steps && ((!observer && !hopf_sigint_received) || (observer && !observer->shouldStop())); step++) {
            if (!((parmin <= alpha) && (alpha <= parmax))) {
                log_msg(fmt::format("Out of bounds: {} not in ({}, {})", alpha, parmin, parmax));
                break;
            }

            double step_ds = ds;
            if (step == 1 && solver.oscillationAmplitude() < 1e-8) {
                step_ds = std::min(ds, 0.05);
            }

            solver.predict(step_ds);
            const bool converged = solver.solveNewton(step_ds, 1e-10, 1e-4, 25, verbose);

            if (!converged) {
                solver.timingStats().n_failed_steps++;
                solver.restoreAcceptedStep();
                ds *= 0.5;
                if (ds < bounds.dsmin) {
                    if (already_failed) {
                        log_msg(fmt::format("Stopping: ds ({:.3e}) < dsmin ({:.3e})", ds, bounds.dsmin), true);
                        break;
                    }
                    ds = bounds.dsmin;
                    already_failed = true;
                }
                if (verbose || observer) {
                    log_msg(fmt::format("[HopfCont] step {} failed, reducing ds -> {:.3e}", step, ds));
                }
                continue;
            }

            already_failed = false;

            if (bounds.allow_mesh_adaptation && (step >= 2 || solver.oscillationAmplitude() > 1e-3)) {
                solver.adaptSpaceTimeMesh(bounds, step_ds, true, verbose);
            }

            solver.updatePhaseConditions();
            solver.computeTangent();
            solver.acceptStep();

            alpha = solver.continuationParam();
            const double delta_alpha = alpha - alpha_prev;
            alpha_prev = alpha;
            const double amp = solver.oscillationAmplitude();

            if (!classified_branch && step >= 2 && std::abs(alpha - alpha0) > 1e-10) {
                classified_branch = true;
                const char *dir_str = (alpha > alpha0) ? "alpha > alpha_Hopf" : "alpha < alpha_Hopf";
                log_msg(fmt::format("[HopfBranch] Branch emerging toward {} (alpha={:.6e}, A={:.3e}, T={:.6f})", dir_str, alpha, amp, solver.period()));
            }

            if (!observer) {
                pbar.update(alpha, fmt::format(" | {}={: .5e} | A={:.3e} | T={:.5f} | c={:.5f} | {}x{} | ds={:.2e} |", parameter, alpha, amp, solver.period(), solver.waveSpeed(), solver.nt(), solver.maxSpatialNodes(), ds));
            }

            solver.serialize(name, parameter_set, parameter, tag, prefix, TWIST::SolutionTypes::regular, target_h5_path, branch_name, source_index, amp);
            emit_hopf_step(observer, solver, emitted_step++, alpha, amp, parmin, parmax, ds, parameter);

            if (step > 3 && amp < 1e-8) {
                log_msg(fmt::format("Modulating wave branch reconnected to steady wave (A = {:.3e})", amp));
                break;
            }

            if (step >= 2 && std::abs(delta_alpha) < 1e-12 * (1.0 + std::abs(alpha)) && amp < 1e-9) {
                log_msg("Stopping: step change too small");
                break;
            }
            const int nit = solver.lastNewtonIters();
            if (nit <= 4) {
                ds = std::min(bounds.dsmax, 1.3 * ds);
            }
            else if (nit >= 10) {
                ds = std::max(bounds.dsmin, 0.75 * ds);
            }
        }

        if (!observer) {
            puts("");
            if (hopf_sigint_received) {
                fmt::println(COLOR_YELLOW "\n The Hopf continuation loop has been interrupted by ctrl+C" COLOR_RESET);
            }
            hopf_sigint_received = 0;
            signal(SIGINT, SIG_DFL);
        }
        else {
            if (observer->shouldStop()) {
                observer->onLog("Hopf continuation stopped by user.", false);
            }
            solver.closeSerializationFile();
        }
        if (verbose) {
            solver.collectCondenserStats();
            solver.timingStats().printSummary(omp_get_wtime() - t_loop_start);
        }
    }
} // namespace TWIST::Modulating
