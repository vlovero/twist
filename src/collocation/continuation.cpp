#include <signal.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#endif

#include "cli/colors.h"
#include "collocator.h"
#include "continuation.h"
#include "fmt/core.h"
#include "shared.h"

static volatile sig_atomic_t sigint_received;

static void handler(int)
{
    sigint_received = 1;
}

LocationBar::LocationBar(double a, double b) : m_a(a), m_b(b), m_pos(0)
{
    ptrdiff_t total, width;
    m_nwhite = 101;
    total = m_nwhite + 25 + 40;
    ptrdiff_t term_cols = 80;
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        term_cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
    }
#else
    struct winsize w;
    if (ioctl(fileno(stdout), TIOCGWINSZ, &w) == 0 && w.ws_col > 0) {
        term_cols = w.ws_col;
    }
#endif
    width = std::min<ptrdiff_t>(1024, term_cols);
    if (total > (width)) {
        m_nwhite -= total - width;
    }
    m_nwhite = std::max<ptrdiff_t>(m_nwhite, 1);
    m_pbar = fmt::format("\r{: .3e} [{:{}s}] {:.3e}", m_a, "", m_nwhite, m_b);
    m_offset = m_pbar.find('[', 0) + 1;
    m_prev_checkpoint = std::chrono::high_resolution_clock::now();
}

void LocationBar::update(const double y, const std::string &tail)
{
    m_curr_checkpoint = std::chrono::high_resolution_clock::now();
    const double elapsed = std::chrono::duration<double>(m_curr_checkpoint - m_prev_checkpoint).count();

    // don't let io take up too many resources
    if (elapsed < 5e-2) {
        return;
    }
    m_prev_checkpoint = m_curr_checkpoint;

    if (m_a == m_b) {
        fmt::print("{}{}", m_pbar, tail);
        fflush(stdout);
        return;
    }
    int new_pos = std::round((m_nwhite - 1) * (y - m_a) / (m_b - m_a));
    new_pos = std::max(0, new_pos);
    new_pos = std::min((int)(m_nwhite - 1), new_pos);
    m_pbar[m_pos + m_offset] = ' ';
    m_pbar[new_pos + m_offset] = '+';

    fmt::print("{}{}", m_pbar, tail);
    fflush(stdout);

    m_pos = new_pos;
}


static void emit_continuation_step(TWIST::RunObserver *observer, TWIST::Collocator &collocator, int step_idx, double alpha, double parmin, double parmax, double ds)
{
    if (!observer) {
        return;
    }

    const double L = collocator.spatialPeriod();
    const double c = collocator.waveSpeed();
    const size_t nnodes = collocator.getNNodes();
    const size_t nstages = collocator.getNStages();
    const size_t node = collocator.getNode();
    const size_t npts = (nnodes - 1) * (nstages + 1) + 1;

    TWIST::LiveStepEvent ev;
    ev.step_index = step_idx;
    ev.branch_type = collocator.isStandingWave() ? TWIST::BranchType::standing : TWIST::BranchType::periodic;
    ev.parameter = alpha;
    ev.wave_speed = c;
    ev.domain_length = L;
    ev.norm_l2 = collocator.solutionNorm(false);
    ev.ds = std::abs(ds);
    ev.nnodes = nnodes;
    ev.node = node;
    ev.x = collocator.plottablePoints();
    for (double &xv : ev.x) {
        xv *= L;
    }
    const double *y_ptr = collocator.y();
    ev.u.assign(y_ptr, y_ptr + npts * node);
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
    prog.wave_speed = c;
    prog.ds = std::abs(ds);
    prog.nnodes = nnodes;
    prog.status_text = fmt::format("Step {} | param = {:.6e} | c = {:.6f} | nodes = {} | ds = {:.2e}", step_idx, alpha, c, nnodes, std::abs(ds));
    observer->onProgress(prog);
}


void continuation_work_loop(TWIST::Collocator &collocator, int parnum, TWIST::ContinuationBounds &bounds, const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix, const bool get_nullspace, TWIST::RunObserver *observer, const bool skip_initial_serialize)
{
    bool need_to_break = false;
    bool failed_to_converge = false;
    bool already_failed = false;
    auto &&[ds, dsmin, dsmax, parmin, parmax, geps, min_nodes_adapt, max_nodes_adapt, allow_mesh_adaptation, stop_on_speed_sign_change] = bounds;
    LocationBar pbar(parmin, parmax);
    double alpha, alpha_prev, delta_alpha;
    size_t nnodes;
    int step_index = 0;

    if (!observer) {
        signal(SIGINT, &handler);
    }
    else {
        collocator.setFlushOnSerialize(observer->flushEachStep());
    }

    auto log_msg = [&](const std::string &msg, bool is_err = false) {
        if (observer) {
            observer->onLog(msg, is_err);
        }
        else {
            fmt::println("{}", msg);
        }
    };

    collocator.setContinuationParameter(parnum);
    alpha = collocator.getContinuationParameterValue();
    alpha_prev = alpha;
    if (get_nullspace) {
        collocator.generateNullspace();
    }

    // serialize initial solution (skipped when resuming an existing branch)
    if (!skip_initial_serialize) {
        collocator.serialize(name, parameter_set, parameter, tag, prefix);
        emit_continuation_step(observer, collocator, step_index++, alpha, parmin, parmax, bounds.ds);
    }

    const bool check_speed_sign = stop_on_speed_sign_change && (!collocator.isStandingWave());
    double c_prev = collocator.waveSpeed();
    if (check_speed_sign) {
        if (c_prev < 0.0) {
            log_msg(fmt::format("[Warning]: initial wave speed is negative (c = {:.6e}). Continuation will stop if wave speed changes sign or reaches zero.", c_prev), false);
        }
        else if (c_prev == 0.0) {
            log_msg("[Warning]: initial wave speed is zero (c = 0). Use standing-wave mode or allow wave-speed sign changes.", false);
        }
    }

    sigint_received = 0;
    while ((!observer && !sigint_received) || (observer && !observer->shouldStop())) {
        if (!((parmin <= alpha) && (alpha <= parmax))) {
            log_msg(fmt::format("Out of bounds: {} not in ({}, {})", alpha, parmin, parmax));
            break;
        }
        if (need_to_break) {
            break;
        }

        TWIST::Collocator backup{ collocator };
        failed_to_converge = collocator.solveTWave(2, bounds, 0.0, pow(0.5, 15), 100, false);

        if ((!already_failed) && failed_to_converge) {
            if (!observer) {
                puts("\nfailed");
            }
            else {
                observer->onLog("Newton step failed; retrying with dsmin", false);
            }
            collocator.copyCollocatorDataIntoSelf(backup);
            bounds.ds = TWIST::sign(ds) * bounds.dsmin;
            if (std::abs(bounds.ds) < (1e3 * std::numeric_limits<double>::epsilon())) {
                need_to_break = true;
                log_msg("Stopping: ds is too small (likely at parmin/parmax)");
                break;
            }
            already_failed = true;
            continue;
        }

        if (!failed_to_converge && check_speed_sign) {
            const double c_curr = collocator.waveSpeed();
            const bool speed_crossed = ((c_prev > 0.0) && (c_curr <= 0.0)) || ((c_prev < 0.0) && (c_curr >= 0.0)) || ((c_prev == 0.0) && (c_curr < 0.0));
            if (speed_crossed) {
                collocator.copyCollocatorDataIntoSelf(backup);
                log_msg(fmt::format("Stopping continuation: wave speed changed sign or reached zero ({:.6e} -> {:.6e})", c_prev, c_curr));
                break;
            }
            c_prev = c_curr;
        }

        alpha = collocator.getContinuationParameterValue();
        delta_alpha = alpha - alpha_prev;
        alpha_prev = alpha;
        nnodes = collocator.getNNodes();
        if (!need_to_break) {
            if (!observer) {
                pbar.update(alpha, fmt::format(" | {: .6e} | {:4d} | {:.3e} |", alpha, nnodes, std::abs(bounds.ds)));
            }

            const bool ds_too_small = std::abs(bounds.ds) < (1e3 * std::numeric_limits<double>::epsilon());
            const bool alpha_change_too_small = std::abs(delta_alpha) < (1e3 * std::numeric_limits<double>::epsilon() * std::max(std::abs(alpha), std::abs(alpha_prev)));

            if (!failed_to_converge) {
                collocator.serialize(name, parameter_set, parameter, tag, prefix);
                emit_continuation_step(observer, collocator, step_index++, alpha, parmin, parmax, bounds.ds);
                already_failed = false;
            }

            if (failed_to_converge) {
                need_to_break = true;
                log_msg("Stopping: Newton iteration failed to converge", true);
                break;
            }
            else if (ds_too_small) {
                need_to_break = true;
                log_msg("Stopping: ds is too small (likely at parmin/parmax)");
                break;
            }
            else if (alpha_change_too_small) {
                need_to_break = true;
                log_msg("Stopping: change in continuation parameter is too small");
                break;
            }
            else {
                need_to_break = false;
                already_failed = false;
            }
        }
    }

    if (!observer) {
        puts("");
        if (sigint_received) {
            fmt::println(COLOR_YELLOW "\n The continuation loop has been interrupted by ctrl+C" COLOR_RESET);
        }
        sigint_received = 0;
        signal(SIGINT, SIG_DFL);
    }
    else {
        if (observer->shouldStop()) {
            observer->onLog("Continuation stopped by user.", false);
        }
        collocator.closeSerializationFile();
    }
}
