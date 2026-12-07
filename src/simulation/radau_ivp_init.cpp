#include "preprocess/radau_ivp_init.h"
#include "cli/colors.h"
#include "fmt/core.h"
#include "linalg.h"
#include "preprocess/preprocess.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>
#include <signal.h>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#endif

namespace
{
    volatile sig_atomic_t radau_ivp_sigint_received = 0;

    void radau_ivp_sigint_handler(int)
    {
        radau_ivp_sigint_received = 1;
    }

    size_t find_grid_interval(const double *x, size_t n, double key)
    {
        if (key <= x[0]) {
            return 0;
        }
        if (key >= x[n - 1]) {
            return n - 2;
        }
        size_t lo = 0;
        size_t hi = n - 1;
        while (lo + 1 < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (x[mid] <= key) {
                lo = mid;
            }
            else {
                hi = mid;
            }
        }
        return lo;
    }

    // Local 4-point cubic Lagrange interpolation from (x_src, y_src) onto query point xi in [x_src[0], x_src[n_src-1]].
    void cubic_lagrange_interp_point(const double *x_src, const double *y_src, size_t n_src, size_t node_dim, double xi, double *out)
    {
        if (n_src <= 1) {
            memcpy(out, y_src, node_dim * sizeof(double));
            return;
        }
        if (n_src < 4) {
            const size_t idx = find_grid_interval(x_src, n_src, xi);
            const double dx = x_src[idx + 1] - x_src[idx];
            const double alpha = (dx > 0.0) ? ((xi - x_src[idx]) / dx) : 0.0;
            const double *y0 = &y_src[idx * node_dim];
            const double *y1 = &y_src[(idx + 1) * node_dim];
            for (size_t d = 0; d < node_dim; d++) {
                out[d] = (1.0 - alpha) * y0[d] + alpha * y1[d];
            }
            return;
        }

        const size_t seg = find_grid_interval(x_src, n_src, xi);
        size_t i0 = (seg >= 1) ? (seg - 1) : 0;
        if (i0 + 3 >= n_src) {
            i0 = n_src - 4;
        }
        const double x0 = x_src[i0 + 0];
        const double x1 = x_src[i0 + 1];
        const double x2 = x_src[i0 + 2];
        const double x3 = x_src[i0 + 3];

        const double w0 = ((xi - x1) * (xi - x2) * (xi - x3)) / ((x0 - x1) * (x0 - x2) * (x0 - x3));
        const double w1 = ((xi - x0) * (xi - x2) * (xi - x3)) / ((x1 - x0) * (x1 - x2) * (x1 - x3));
        const double w2 = ((xi - x0) * (xi - x1) * (xi - x3)) / ((x2 - x0) * (x2 - x1) * (x2 - x3));
        const double w3 = ((xi - x0) * (xi - x1) * (xi - x2)) / ((x3 - x0) * (x3 - x1) * (x3 - x2));

        const double *y0 = &y_src[(i0 + 0) * node_dim];
        const double *y1 = &y_src[(i0 + 1) * node_dim];
        const double *y2 = &y_src[(i0 + 2) * node_dim];
        const double *y3 = &y_src[(i0 + 3) * node_dim];
        for (size_t d = 0; d < node_dim; d++) {
            out[d] = w0 * y0[d] + w1 * y1[d] + w2 * y2[d] + w3 * y3[d];
        }
    }

    // Evaluates high-order GL dense output on `slice` at arbitrary xi_pts[0..npts-1] in [0, 1].
    void eval_slice_dense_output(const TWIST::Modulating::SpatialSlice &slice, const double *Y, size_t npts, const double *xi_pts, double *y_out)
    {
        const size_t s = slice.nstages;
        const size_t n_basis = s + 1;
        const size_t m = slice.node;
        const size_t n_sub = slice.nSub();
        double nodes[n_basis];
        nodes[0] = 0.0;
        for (size_t j = 0; j < s; j++) {
            nodes[j + 1] = slice.c_c[j];
        }

        double w[n_basis];
        for (size_t q = 0; q < npts; q++) {
            double xi = xi_pts[q];
            if (xi <= 0.0) {
                memcpy(&y_out[q * m], Y, m * sizeof(double));
                continue;
            }
            if (xi >= 1.0) {
                memcpy(&y_out[q * m], &Y[n_sub * n_basis * m], m * sizeof(double));
                continue;
            }
            const size_t k = find_grid_interval(slice.t, slice.nnodes, xi);
            const double theta = (xi - slice.t[k]) / slice.h[k];
            for (size_t j = 0; j < n_basis; j++) {
                double prod = 1.0;
                for (size_t l = 0; l < n_basis; l++) {
                    if (l != j) {
                        prod *= (theta - nodes[l]) / (nodes[j] - nodes[l]);
                    }
                }
                w[j] = prod;
            }
            const double *src_blk = &Y[k * n_basis * m];
            double *dst = &y_out[q * m];
            for (size_t d = 0; d < m; d++) {
                dst[d] = w[0] * src_blk[d];
            }
            for (size_t j = 1; j < n_basis; j++) {
                const double wj = w[j];
                const double *sj = &src_blk[j * m];
                for (size_t d = 0; d < m; d++) {
                    dst[d] += wj * sj[d];
                }
            }
        }
    }

    size_t get_terminal_cols()
    {
        size_t cols = 80;
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi;
        if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
            cols = (size_t)(csbi.srWindow.Right - csbi.srWindow.Left + 1);
        }
#else
        struct winsize w;
        if (ioctl(fileno(stdout), TIOCGWINSZ, &w) == 0 && w.ws_col > 0) {
            cols = (size_t)w.ws_col;
        }
#endif
        return cols;
    }
} // namespace

namespace TWIST
{
    RadauIVPInitializer::~RadauIVPInitializer()
    {
        freeBuffers();
    }

    void RadauIVPInitializer::freeBuffers()
    {
        m_condenser.freeBuffers();
        m_transfer.freeBuffers();
        m_slice.freeBuffers();
        m_slice_next.freeBuffers();

        auto safe_free = [](auto *&ptr) {
            if (ptr) {
                free(ptr);
                ptr = nullptr;
            }
        };
        safe_free(m_p);
        safe_free(m_y_prev);
        safe_free(m_y0);
        safe_free(m_y_stages);
        safe_free(m_y_trial);
        safe_free(m_res_stages);
        safe_free(m_res_trial);
        safe_free(m_rhs_batch);
        safe_free(m_dk_batch);
        safe_free(m_kc_cached);
        safe_free(m_yp_scratch);
        safe_free(m_mass_tmp);
        safe_free(m_err_buf);
        safe_free(m_v_phase);
        safe_free(m_quad_weights);
        safe_free(m_phys_weights);
        safe_free(m_phys_mask);
        safe_free(m_mon_F);
        safe_free(m_mon_v);
        safe_free(m_mon_vmax);
        safe_free(m_mon_work);
        safe_free(m_best_t);
        safe_free(m_best_y);

        m_n_space = 0;
        m_space_cap = 0;
        m_mon_cap = 0;
        m_best_t_cap = 0;
        m_best_y_cap = 0;
        m_converged_steady = false;
        m_has_best = false;
        m_has_v_rest = false;
        m_v_rest = 0.0;
    }

    void RadauIVPInitializer::allocateForSlice(size_t n_space)
    {
        m_n_space = n_space;
        if (m_space_cap < n_space) {
            const size_t cap = n_space;
            m_y_prev = (double *)realloc(m_y_prev, cap * sizeof(double));
            m_y0 = (double *)realloc(m_y0, cap * sizeof(double));
            m_y_stages = (double *)realloc(m_y_stages, m_st * cap * sizeof(double));
            m_y_trial = (double *)realloc(m_y_trial, m_st * cap * sizeof(double));
            m_res_stages = (double *)realloc(m_res_stages, m_st * cap * sizeof(double));
            m_res_trial = (double *)realloc(m_res_trial, m_st * cap * sizeof(double));
            m_rhs_batch = (double *)realloc(m_rhs_batch, 2 * m_st * cap * sizeof(double));
            m_dk_batch = (double *)realloc(m_dk_batch, 2 * m_st * cap * sizeof(double));
            m_kc_cached = (double *)realloc(m_kc_cached, m_st * cap * sizeof(double));
            m_yp_scratch = (double *)realloc(m_yp_scratch, cap * sizeof(double));
            m_mass_tmp = (double *)realloc(m_mass_tmp, cap * sizeof(double));
            m_err_buf = (double *)realloc(m_err_buf, 2 * cap * sizeof(double));
            m_v_phase = (double *)realloc(m_v_phase, cap * sizeof(double));
            m_quad_weights = (double *)realloc(m_quad_weights, cap * sizeof(double));
            m_phys_weights = (double *)realloc(m_phys_weights, cap * sizeof(double));
            m_space_cap = cap;
        }

        const size_t need_mon = std::max(m_slice.nnodes + 4, m_cfg.max_nodes + 4);
        if (m_mon_cap < need_mon) {
            m_mon_F = (double *)realloc(m_mon_F, need_mon * sizeof(double));
            m_mon_v = (double *)realloc(m_mon_v, need_mon * sizeof(double));
            m_mon_vmax = (double *)realloc(m_mon_vmax, need_mon * sizeof(double));
            m_mon_cap = need_mon;
        }
        const size_t mon_work_len = 2 * m_slice.node * m_slice.nstages + m_slice.nstages * m_slice.nstages + 16;
        m_mon_work = (double *)realloc(m_mon_work, mon_work_len * sizeof(double));
    }

    void RadauIVPInitializer::buildWeightsAndPhaseMask()
    {
        const size_t n_sub = m_slice.nSub();
        const size_t m = m_slice.node;
        const size_t s = m_slice.nstages;

        m_slice.fillQuadratureWeights(m_quad_weights, true);

        memset(m_phys_weights, 0, m_n_space * sizeof(double));
        for (size_t k = 0; k < n_sub; k++) {
            const size_t stride_k = k * (s + 1) * m;
            const double hk = m_slice.h[k];
            for (size_t i = 0; i < s; i++) {
                const double w = hk * m_slice.c_b[i];
                for (size_t d = 0; d < m; d++) {
                    if (m_phys_mask[d] > 0.5) {
                        m_phys_weights[stride_k + (i + 1) * m + d] = w;
                    }
                }
            }
        }
    }

    void RadauIVPInitializer::initFromODEProfile(func_t func, func_t fjac, pjac_t pjac, size_t node_ode, const diffusion_t &diffusion, double L, const double *p_in, size_t np, size_t Nx_ode, const double *x_ode, const double *y_ode, double tf_ode, const RadauIVPConfig &cfg)
    {
        freeBuffers();

        m_cfg = cfg;
        m_st = cfg.st;
        if (m_st < 2 || m_st > Modulating::MAX_RADAU_STAGES) {
            throw std::invalid_argument("RadauIVPInitializer: st must be 2, 3, 4, 5, or 6");
        }
        m_node_ode = node_ode;
        m_node = node_ode + diffusion.size();
        m_np = np;
        m_L = L;
        m_tf_ode = (tf_ode > 0.0) ? tf_ode : 1.0;

        m_p = (double *)malloc(np * sizeof(double));
        memcpy(m_p, p_in, np * sizeof(double));

        m_c = (cfg.init_speed != 0.0) ? cfg.init_speed : (L / m_tf_ode);
        if (std::abs(m_c) < 1e-12) {
            m_c = 1.0;
        }
        m_c_sign = (m_c < 0.0) ? -1.0 : 1.0;
        m_c_floor = std::max(1e-8, 1e-4 * std::abs(m_c));
        m_p[0] = m_c;
        if (Nx_ode > 0 && node_ode > 0) {
            m_v_rest = y_ode[0];
            m_has_v_rest = true;
        }

        // Build physical variable mask (0 on auxiliary r = v_x variables)
        m_phys_mask = (double *)malloc(m_node * sizeof(double));
        for (size_t d = 0; d < m_node; d++) {
            m_phys_mask[d] = 1.0;
        }
        int offset = 1;
        for (size_t q = 0; q < diffusion.size(); q++) {
            const size_t idx_r = (size_t)(diffusion[q].first + offset);
            if (idx_r < m_node) {
                m_phys_mask[idx_r] = 0.0;
            }
            offset++;
        }

        // Convert ODE profile on [0, L] to first-order DAE coordinates (v, v_x, w)
        double *u_ode = add_velocities(2, x_ode, y_ode, (ptrdiff_t)Nx_ode, (ptrdiff_t)node_ode, diffusion);
        double *xi_ode = (double *)malloc(Nx_ode * sizeof(double));
        const double inv_L = (L > 0.0) ? (1.0 / L) : 1.0;
        for (size_t i = 0; i < Nx_ode; i++) {
            xi_ode[i] = (x_ode[i] - x_ode[0]) * inv_L;
        }
        xi_ode[0] = 0.0;
        xi_ode[Nx_ode - 1] = 1.0;

        const size_t nn_init = std::clamp<size_t>(std::max<size_t>(30, cfg.min_nodes), 3, cfg.max_nodes);
        double *t_init = (double *)malloc(nn_init * sizeof(double));
        for (size_t i = 0; i < nn_init; i++) {
            t_init[i] = (double)i / (double)(nn_init - 1);
        }

        const double sps = m_p[m_np - 1];
        m_slice.init(cfg.ncol, m_node, nn_init, t_init, func, fjac, pjac, diffusion, L);
        m_slice.updateMassMatrices(m_c, sps);
        allocateForSlice(m_slice.n_space);
        free(t_init);

        auto populate_from_ode = [&](const Modulating::SpatialSlice &sl, double *dst_y) {
            const size_t npts = sl.nPoints();
            const size_t s = sl.nstages;
            for (size_t q = 0; q < npts; q++) {
                double xi = 1.0;
                if (q < npts - 1) {
                    const size_t k = q / (s + 1);
                    const size_t sub = q % (s + 1);
                    xi = (sub == 0) ? sl.t[k] : (sl.t[k] + sl.c_c[sub - 1] * sl.h[k]);
                }
                cubic_lagrange_interp_point(xi_ode, u_ode, Nx_ode, m_node, xi, &dst_y[q * m_node]);
            }
            // Enforce exact periodic endpoint matching
            memcpy(&dst_y[(npts - 1) * m_node], dst_y, m_node * sizeof(double));
        };

        populate_from_ode(m_slice, m_y_prev);

        // Pre-adapt M_0 twice using moderate tolerance so sharp fronts start resolved without over-refining the ODE stimulus kink
        if (cfg.allow_adapt) {
            const double geps_init = std::max(cfg.geps, 1e-3);
            for (int pass = 0; pass < 2; pass++) {
                double theta = 0.0, err_exp = 0.0;
                m_slice.computeMonitorFromState(m_y_prev, m_mon_F, m_mon_v, theta, err_exp, m_mon_work);
                size_t nn_opt = m_slice.nnodes;
                double *t_opt = m_slice.equidistributeMesh(m_mon_F, m_mon_v, theta, err_exp, geps_init, cfg.min_nodes, std::min<size_t>(cfg.max_nodes, 60), nn_opt, false);
                m_slice.updateGrid(nn_opt, t_opt);
                free(t_opt);
                allocateForSlice(m_slice.n_space);
                populate_from_ode(m_slice, m_y_prev);
            }
        }

        buildWeightsAndPhaseMask();
        memcpy(m_y0, m_y_prev, m_n_space * sizeof(double));
        m_condenser.setMode(Modulating::LocalStageSolverMode::Hybrid);

        free(xi_ode);
        delete[] u_ode;
    }

    void RadauIVPInitializer::initFromDAEProfile(func_t func, func_t fjac, pjac_t pjac, size_t node_dae, const diffusion_t &diffusion, double L, const double *p_in, size_t np, size_t nnodes_init, const double *t_init, const double *y_dae_pts, double c_init, const RadauIVPConfig &cfg)
    {
        freeBuffers();

        m_cfg = cfg;
        m_st = cfg.st;
        if (m_st < 2 || m_st > Modulating::MAX_RADAU_STAGES) {
            throw std::invalid_argument("RadauIVPInitializer: st must be 2, 3, 4, 5, or 6");
        }
        m_node = node_dae;
        m_node_ode = node_dae - diffusion.size();
        m_np = np;
        m_L = L;
        m_tf_ode = (L > 0.0 && std::abs(c_init) > 0.0) ? (L / std::abs(c_init)) : 1.0;

        m_p = (double *)malloc(np * sizeof(double));
        memcpy(m_p, p_in, np * sizeof(double));

        m_c = (c_init != 0.0) ? c_init : 1.0;
        m_c_sign = (m_c < 0.0) ? -1.0 : 1.0;
        m_c_floor = std::max(1e-8, 1e-4 * std::abs(m_c));
        m_p[0] = m_c;

        m_phys_mask = (double *)malloc(m_node * sizeof(double));
        for (size_t d = 0; d < m_node; d++) {
            m_phys_mask[d] = 1.0;
        }
        int offset = 1;
        for (size_t q = 0; q < diffusion.size(); q++) {
            const size_t idx_r = (size_t)(diffusion[q].first + offset);
            if (idx_r < m_node) {
                m_phys_mask[idx_r] = 0.0;
            }
            offset++;
        }

        m_slice.init(cfg.ncol, m_node, nnodes_init, t_init, func, fjac, pjac, diffusion, L);
        m_slice.updateMassMatrices(m_c, m_p[m_np - 1]);
        allocateForSlice(m_slice.n_space);

        memcpy(m_y_prev, y_dae_pts, m_n_space * sizeof(double));
        memcpy(m_y0, m_y_prev, m_n_space * sizeof(double));
        buildWeightsAndPhaseMask();
        m_condenser.setMode(Modulating::LocalStageSolverMode::Hybrid);
    }

    void RadauIVPInitializer::evalSpatialDerivPhys(const double *Y, double *dY_dxi) const
    {
        const size_t nsub = m_slice.nSub();
        const size_t m = m_slice.node;
        const size_t s = m_slice.nstages;
        const size_t n_basis = s + 1;
        const double *D_gl = m_slice.D_gl;

        for (size_t k = 0; k < nsub; k++) {
            const size_t stride_k = k * n_basis * m;
            const double inv_hk = 1.0 / m_slice.h[k];
            for (size_t l = 0; l < n_basis; l++) {
                double *out = &dY_dxi[stride_k + l * m];
                memset(out, 0, m * sizeof(double));
                for (size_t j = 0; j < n_basis; j++) {
                    const double w = inv_hk * D_gl[l * n_basis + j];
                    const double *src = &Y[stride_k + j * m];
                    for (size_t d = 0; d < m; d++) {
                        if (m_phys_mask[d] > 0.5) {
                            out[d] += w * src[d];
                        }
                    }
                }
            }
        }
        memcpy(&dY_dxi[nsub * n_basis * m], dY_dxi, m * sizeof(double));
    }

    void RadauIVPInitializer::buildPhaseTemplate()
    {
        evalSpatialDerivPhys(m_y0, m_v_phase);
        double norm2_sq = 0.0;
        for (size_t q = 0; q < m_n_space; q++) {
            norm2_sq += m_phys_weights[q] * m_v_phase[q] * m_v_phase[q];
        }
        const double norm = std::sqrt(norm2_sq);
        if (norm > 1e-14) {
            const double inv = 1.0 / norm;
            for (size_t q = 0; q < m_n_space; q++) {
                m_v_phase[q] = m_phys_weights[q] * m_v_phase[q] * inv;
            }
        }
        else {
            memset(m_v_phase, 0, m_n_space * sizeof(double));
        }
    }

    double RadauIVPInitializer::computeWeightedNorm(const double *vec) const
    {
        double sq = 0.0;
        for (size_t q = 0; q < m_n_space; q++) {
            sq += m_quad_weights[q] * vec[q] * vec[q];
        }
        return std::sqrt(sq);
    }

    double RadauIVPInitializer::computeStageResidualNorm(const double *res_stages, double psi_val, bool freeze_c) const
    {
        double sq = 0.0;
        for (size_t l = 0; l < m_st; l++) {
            const double *rl = &res_stages[l * m_n_space];
            for (size_t q = 0; q < m_n_space; q++) {
                sq += m_quad_weights[q] * rl[q] * rl[q];
            }
        }
        if (freeze_c) {
            sq += psi_val * psi_val;
        }
        return std::sqrt(sq);
    }

    double RadauIVPInitializer::computePhysicalL2DiffNorm(const double *a, const double *b) const
    {
        double sq = 0.0;
        for (size_t q = 0; q < m_n_space; q++) {
            const double w = m_phys_weights[q];
            if (w > 0.0) {
                const double d = a[q] - b[q];
                sq += w * d * d;
            }
        }
        return std::sqrt(sq);
    }

    double RadauIVPInitializer::computePhysicalAmplitude(const double *Y) const
    {
        const size_t npts = m_slice.nPoints();
        double max_amp = 0.0;
        for (size_t d = 0; d < m_node; d++) {
            if (m_phys_mask[d] < 0.5) {
                continue;
            }
            double vmin = Y[d];
            double vmax = Y[d];
            for (size_t q = 1; q < npts; q++) {
                const double val = Y[q * m_node + d];
                if (val < vmin) {
                    vmin = val;
                }
                if (val > vmax) {
                    vmax = val;
                }
            }
            if ((vmax - vmin) > max_amp) {
                max_amp = vmax - vmin;
            }
        }
        return max_amp;
    }

    void RadauIVPInitializer::evalStepResidual(const double *y_stages, double c_val, double dt, bool freeze_c, double *res_stages, double *psi_out) const
    {
        const Modulating::RadauDGMethod &rm = Modulating::get_radau_dg(m_st);
        const size_t ns = m_n_space;
        const double sps = m_p[m_np - 1];

        double p_trial[m_np];
        memcpy(p_trial, m_p, m_np * sizeof(double));
        p_trial[0] = c_val;

        int rows[m_node];
        int cols[m_node];
        double vals[m_node];
        size_t nnz = 0;
        m_slice.buildSparseMass(c_val, sps, nnz, rows, cols, vals);

        // Term 1: B_M(c_val) * (Y_{n,j} - Y_{n,0})
        for (size_t j = 0; j < m_st; j++) {
            const double *yj = &y_stages[j * ns];
            for (size_t i = 0; i < ns; i++) {
                m_mass_tmp[i] = yj[i] - m_y0[i];
            }
            m_slice.applyMassOpSparse(nnz, rows, cols, vals, m_mass_tmp, &res_stages[j * ns], 1.0, 0.0);
        }

        // Term 2: -dt * sum_{l=0}^{st-1} A^R_{j,l} R_space(Y_{n,l}; c_val, alpha)
        for (size_t l = 0; l < m_st; l++) {
            m_slice.evaluateResidual(&y_stages[l * ns], p_trial, m_mass_tmp, m_yp_scratch);
            for (size_t j = 0; j < m_st; j++) {
                const double scale = -dt * rm.A[j * m_st + l];
                double *rj = &res_stages[j * ns];
                for (size_t i = 0; i < ns; i++) {
                    rj[i] += scale * m_mass_tmp[i];
                }
            }
        }

        if (psi_out) {
            if (!freeze_c) {
                *psi_out = 0.0;
            }
            else {
                const double *y_end = &y_stages[(m_st - 1) * ns];
                double dot = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    dot += m_v_phase[i] * (y_end[i] - m_y0[i]);
                }
                *psi_out = dot;
            }
        }
    }

    bool RadauIVPInitializer::solveStep(double dt, bool freeze_c, int &out_niters, int &out_nfacts)
    {
        const Modulating::RadauDGMethod &rm = Modulating::get_radau_dg(m_st);
        const size_t ns = m_n_space;
        const size_t total = m_st * ns;
        const double sps = m_p[m_np - 1];

        out_niters = 0;
        out_nfacts = 0;

        if (freeze_c) {
            buildPhaseTemplate();
            double v_norm = 0.0;
            for (size_t i = 0; i < ns; i++) {
                v_norm += m_v_phase[i] * m_v_phase[i];
            }
            if (v_norm <= 1e-24) {
                return false;
            }
        }

        // Constant predictor Y_{n,l} = Y_{n,0}
        for (size_t l = 0; l < m_st; l++) {
            memcpy(&m_y_stages[l * ns], m_y0, ns * sizeof(double));
        }

        double c_curr = m_c;
        double psi_val = 0.0;
        evalStepResidual(m_y_stages, c_curr, dt, freeze_c, m_res_stages, &psi_val);
        double norm_r = computeStageResidualNorm(m_res_stages, psi_val, freeze_c);
        const double norm_r0 = norm_r;

        // Compute weighted norm of Y_0 for relative step tolerance
        double y0_norm_w = computeWeightedNorm(m_y0);
        const double newton_rtol = (dt > 10.0 * m_tf_ode) ? std::min(1e-9, 0.01 * m_cfg.steady_tol) : std::min(1e-8, 0.05 * m_cfg.rtol);
        const double newton_atol = 1e-12;

        if (norm_r <= newton_atol * (1.0 + y0_norm_w)) {
            return true;
        }

        constexpr int MAX_NEWTON_ITERS = 20;
        constexpr int MAX_CHORD_STEPS = 4;
        double prev_norm_r = norm_r;
        int chord_count = 0;
        double denom_cached = 1.0;
        bool has_kc_cache = false;

        for (int iter = 0; iter < MAX_NEWTON_ITERS; iter++) {
            out_niters = iter + 1;

            const bool need_factor = (iter == 0) || !has_kc_cache || (chord_count >= MAX_CHORD_STEPS) || (norm_r > 0.35 * prev_norm_r);
            const double rel_r = (norm_r0 > 0.0) ? (norm_r / norm_r0) : 0.0;
            const double local_rtol = std::clamp(0.01 * std::min(rel_r, newton_rtol), 1e-12, 1e-9);

            if (need_factor) {
                m_p[0] = c_curr;
                m_slice.updateMassMatrices(c_curr, sps);
                m_condenser.factor(&m_slice, m_st, m_y_stages, m_p, dt, true);
                out_nfacts++;
                chord_count = 0;

                if (freeze_c) {
                    // Pack column 0 = -G_n, column 1 = dG_n/dc
                    const size_t K = 2;
                    for (size_t l = 0; l < m_st; l++) {
                        const double *rl = &m_res_stages[l * ns];
                        double *dst = &m_rhs_batch[(l * K + 0) * ns];
                        for (size_t i = 0; i < ns; i++) {
                            dst[i] = -rl[i];
                        }
                    }

                    for (size_t l = 0; l < m_st; l++) {
                        const double *yl = &m_y_stages[l * ns];
                        for (size_t i = 0; i < ns; i++) {
                            m_mass_tmp[i] = yl[i] - m_y0[i];
                        }
                        m_slice.applyMassDerivC(m_mass_tmp, &m_rhs_batch[(l * K + 1) * ns], 1.0, 0.0, nullptr);
                    }
                    for (size_t l = 0; l < m_st; l++) {
                        m_condenser.evalSpatialParamDeriv(l, &m_y_stages[l * ns], m_p, 0, m_mass_tmp);
                        for (size_t j = 0; j < m_st; j++) {
                            const double scale = -dt * rm.A[j * m_st + l];
                            double *rj = &m_rhs_batch[(j * K + 1) * ns];
                            for (size_t i = 0; i < ns; i++) {
                                rj[i] += scale * m_mass_tmp[i];
                            }
                        }
                    }

                    m_condenser.solveLocalStagesBatch(K, m_rhs_batch, m_dk_batch, true, local_rtol);

                    for (size_t l = 0; l < m_st; l++) {
                        memcpy(&m_kc_cached[l * ns], &m_dk_batch[(l * K + 1) * ns], ns * sizeof(double));
                    }
                    const double *kc_end = &m_kc_cached[(m_st - 1) * ns];
                    denom_cached = 0.0;
                    for (size_t i = 0; i < ns; i++) {
                        denom_cached += m_v_phase[i] * kc_end[i];
                    }
                    has_kc_cache = true;
                }
                else {
                    for (size_t i = 0; i < total; i++) {
                        m_rhs_batch[i] = -m_res_stages[i];
                    }
                    m_condenser.solveLocalStages(m_rhs_batch, m_dk_batch, true, local_rtol);
                    has_kc_cache = true;
                }
            }
            else {
                // Simplified / Chord-Newton reuse
                chord_count++;
                if (freeze_c) {
                    for (size_t i = 0; i < total; i++) {
                        m_rhs_batch[i] = -m_res_stages[i];
                    }
                    // Store k_rhs in m_dk_batch[0..total) with stride 1, or reuse layout
                    m_condenser.solveLocalStages(m_rhs_batch, m_dk_batch, true, local_rtol);
                }
                else {
                    for (size_t i = 0; i < total; i++) {
                        m_rhs_batch[i] = -m_res_stages[i];
                    }
                    m_condenser.solveLocalStages(m_rhs_batch, m_dk_batch, true, local_rtol);
                }
            }

            // Extract k_rhs (at stride K=2 if just factored with freeze_c, else contiguous)
            double *krhs_stages = m_dk_batch;
            double *krhs_end = nullptr;
            if (freeze_c && need_factor) {
                // Pack k_rhs contiguously into m_rhs_batch for clean vector update
                for (size_t l = 0; l < m_st; l++) {
                    memcpy(&m_rhs_batch[l * ns], &m_dk_batch[(l * 2 + 0) * ns], ns * sizeof(double));
                }
                krhs_stages = m_rhs_batch;
                krhs_end = &krhs_stages[(m_st - 1) * ns];
            }
            else {
                krhs_end = &m_dk_batch[(m_st - 1) * ns];
            }

            double dc = 0.0;
            if (freeze_c) {
                if (std::abs(denom_cached) < 1e-14 || !std::isfinite(denom_cached)) {
                    return false;
                }
                double v_dot_krhs = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    v_dot_krhs += m_v_phase[i] * krhs_end[i];
                }
                dc = (psi_val + v_dot_krhs) / denom_cached;
                if (!std::isfinite(dc)) {
                    return false;
                }
                for (size_t i = 0; i < total; i++) {
                    m_dk_batch[i] = krhs_stages[i] - dc * m_kc_cached[i];
                }
            }
            else {
                if (krhs_stages != m_dk_batch) {
                    memcpy(m_dk_batch, krhs_stages, total * sizeof(double));
                }
            }

            // Compute weighted step norm
            double step_sq = 0.0;
            for (size_t l = 0; l < m_st; l++) {
                const double *dl = &m_dk_batch[l * ns];
                for (size_t i = 0; i < ns; i++) {
                    step_sq += m_quad_weights[i] * dl[i] * dl[i];
                }
            }
            const double step_norm = std::sqrt(step_sq + dc * dc);
            if (!std::isfinite(step_norm)) {
                return false;
            }

            // Damped backtracking line search with positivity guard on c_curr
            double damp = 1.0;
            if (freeze_c && std::abs(dc) > 0.5 * std::abs(c_curr)) {
                damp = std::min(damp, (0.5 * std::abs(c_curr)) / std::abs(dc));
            }
            const double min_damp = std::pow(0.5, 10);
            bool accepted_ls = false;
            double c_trial = c_curr;
            double psi_trial = psi_val;
            double norm_trial = norm_r;

            while (damp >= min_damp) {
                c_trial = c_curr + damp * dc;
                if (freeze_c && (c_trial * m_c_sign < m_c_floor)) {
                    damp *= 0.5;
                    continue;
                }
                for (size_t i = 0; i < total; i++) {
                    m_y_trial[i] = m_y_stages[i] + damp * m_dk_batch[i];
                }
                evalStepResidual(m_y_trial, c_trial, dt, freeze_c, m_res_trial, &psi_trial);
                norm_trial = computeStageResidualNorm(m_res_trial, psi_trial, freeze_c);

                if (std::isfinite(norm_trial) && (norm_trial < norm_r || norm_trial <= newton_atol * (1.0 + y0_norm_w) + newton_rtol * norm_r0)) {
                    accepted_ls = true;
                    break;
                }
                damp *= 0.5;
            }

            if (!accepted_ls) {
                // If Chord-Newton failed line search, try one fresh full Jacobian before failing
                if (!need_factor) {
                    has_kc_cache = false;
                    prev_norm_r = norm_r;
                    continue;
                }
                return false;
            }

            if (damp < 1.0) {
                chord_count = MAX_CHORD_STEPS;
            }

            memcpy(m_y_stages, m_y_trial, total * sizeof(double));
            memcpy(m_res_stages, m_res_trial, total * sizeof(double));
            c_curr = c_trial;
            psi_val = psi_trial;
            prev_norm_r = norm_r;
            norm_r = norm_trial;

            if ((norm_r <= newton_atol * (1.0 + y0_norm_w) + newton_rtol * std::max(norm_r0, 1e-30)) && (damp * step_norm <= newton_atol * (1.0 + y0_norm_w) + 10.0 * newton_rtol * y0_norm_w)) {
                m_c = c_curr;
                m_p[0] = m_c;
                m_slice.updateMassMatrices(m_c, sps);
                return true;
            }
        }

        // Accept if residual was driven very small even at max iters
        if (norm_r <= 1e-6 * std::max(1.0, norm_r0)) {
            m_c = c_curr;
            m_p[0] = m_c;
            m_slice.updateMassMatrices(m_c, sps);
            return true;
        }
        return false;
    }

    void RadauIVPInitializer::computeSpatialErrorAndMonitor(const double *y_stages, bool all_stages, double *F_cum, double *v_max, double &theta, double &err_exp, double &err_space) const
    {
        const size_t n_sub = m_slice.nSub();
        const size_t nn = m_slice.nnodes;
        const size_t n_eval = all_stages ? m_st : 1;

        for (size_t k = 0; k < n_sub; k++) {
            v_max[k] = 0.0;
        }

        for (size_t l = 0; l < n_eval; l++) {
            const double *yl = all_stages ? &y_stages[l * m_n_space] : y_stages;
            double th_l = 0.0;
            m_slice.computeMonitorFromState(yl, F_cum, m_mon_v, th_l, err_exp, m_mon_work);
            for (size_t k = 0; k < n_sub; k++) {
                if (m_mon_v[k] > v_max[k]) {
                    v_max[k] = m_mon_v[k];
                }
            }
        }

        F_cum[0] = 0.0;
        double v_elem_max = 0.0;
        for (size_t k = 0; k < n_sub; k++) {
            F_cum[k + 1] = F_cum[k] + v_max[k];
            if (v_max[k] > v_elem_max) {
                v_elem_max = v_max[k];
            }
        }
        theta = F_cum[n_sub];
        if (theta > 0.0) {
            for (size_t i = 0; i < nn; i++) {
                F_cum[i] /= theta;
            }
        }
        else {
            for (size_t i = 0; i < nn; i++) {
                F_cum[i] = m_slice.t[i];
            }
        }

        const double p_sp = (double)(m_slice.nstages + 1);
        const double err_eq = m_slice.c_chat[0] * std::pow(theta / (double)n_sub, p_sp);
        const double err_max = m_slice.c_chat[0] * std::pow(v_elem_max, p_sp);
        err_space = std::max(err_eq, err_max);
    }

    bool RadauIVPInitializer::adaptSpatialMesh(double err_space, double *F_cum, double *v_max, double theta, double err_exp, bool force_unconstrained, bool update_y0_only)
    {
        const bool small_change = (!force_unconstrained) && (err_space <= 100.0 * m_cfg.geps);
        size_t nn_new = m_slice.nnodes;
        double *t_new = m_slice.equidistributeMesh(F_cum, v_max, theta, err_exp, m_cfg.geps, m_cfg.min_nodes, m_cfg.max_nodes, nn_new, small_change);

        auto project_transfer_manifold = [](const Modulating::SpatialSlice &sl, double *Y) {
            // Project interior stage values along zero-integral Legendre jump mode q
            // so y_{k+1,0} - y_{k,0} == g^T (y_{k,1..s} - y_{k,0} * 1) with g = A_gl^{-T} b.
            // This eliminates the Index-2 periodic impulse on zero-diffusion advection components at small dt.
            const size_t s_m = sl.nstages;
            const size_t m_dim = sl.node;
            if (s_m == 0 || m_dim == 0) {
                return;
            }
            double g[s_m];
            dgemv("N", (int)s_m, (int)s_m, 1.0, sl.A_gl_invT, (int)s_m, sl.c_b, 1, 0.0, g, 1);
            double b_dot_g = 0.0;
            double g_norm2 = 0.0;
            for (size_t i = 0; i < s_m; i++) {
                b_dot_g += sl.c_b[i] * g[i];
                g_norm2 += g[i] * g[i];
            }
            double q[s_m];
            double g_dot_q = 0.0;
            for (size_t i = 0; i < s_m; i++) {
                q[i] = g[i] - b_dot_g;
                g_dot_q += g[i] * q[i];
            }
            if (g_dot_q < 1e-14) {
                for (size_t i = 0; i < s_m; i++) {
                    q[i] = g[i];
                }
                g_dot_q = g_norm2;
            }
            if (g_dot_q <= 1e-14) {
                return;
            }
            const double inv_gq = 1.0 / g_dot_q;
            const size_t nsub_s = sl.nSub();
            // Ensure exact periodic wrap at right endpoint
            memcpy(&Y[nsub_s * (s_m + 1) * m_dim], Y, m_dim * sizeof(double));
            for (size_t k = 0; k < nsub_s; k++) {
                const size_t base_k = k * (s_m + 1) * m_dim;
                const size_t base_k1 = (k + 1) * (s_m + 1) * m_dim;
                const double *yk0 = &Y[base_k];
                const double *yk1 = &Y[base_k1];
                for (size_t d = 0; d < m_dim; d++) {
                    double dot = 0.0;
                    for (size_t i = 0; i < s_m; i++) {
                        dot += g[i] * (Y[base_k + (i + 1) * m_dim + d] - yk0[d]);
                    }
                    const double defect = (yk1[d] - yk0[d]) - dot;
                    const double alpha = defect * inv_gq;
                    for (size_t i = 0; i < s_m; i++) {
                        Y[base_k + (i + 1) * m_dim + d] += alpha * q[i];
                    }
                }
            }
        };

        // Hysteresis against unnecessary churn:
        // If err_space <= 1.5*geps, only remesh for meaningful coarsening (>= 15% node reduction)
        if (!force_unconstrained && err_space <= 1.5 * m_cfg.geps) {
            if (nn_new > (size_t)(0.85 * (double)m_slice.nnodes)) {
                free(t_new);
                return false;
            }
        }
        if (nn_new == m_slice.nnodes) {
            if (err_space <= 2.0 * m_cfg.geps) {
                free(t_new);
                return false;
            }
            double max_rel_shift = 0.0;
            for (size_t k = 1; k + 1 < nn_new; k++) {
                const double h_loc = std::min(m_slice.h[k - 1], m_slice.h[k]);
                const double rel = std::abs(t_new[k] - m_slice.t[k]) / std::max(h_loc, 1e-14);
                if (rel > max_rel_shift) {
                    max_rel_shift = rel;
                }
            }
            if (max_rel_shift < 0.25) {
                free(t_new);
                return false;
            }
        }

        // Build new SpatialSlice and upwind DG transfer operator P_{old -> new}
        m_slice_next = m_slice;
        m_slice_next.updateGrid(nn_new, t_new);
        m_slice_next.updateMassMatrices(m_c, m_p[m_np - 1]);
        free(t_new);

        m_transfer.build(m_slice, m_slice_next);
        const size_t ns_new = m_slice_next.n_space;
        if (m_space_cap < ns_new) {
            // Allocate new capacity while preserving m_y_prev / m_y0
            double *tmp_prev = (double *)malloc(m_n_space * sizeof(double));
            memcpy(tmp_prev, m_y_prev, m_n_space * sizeof(double));
            double *tmp_y0 = (double *)malloc(m_n_space * sizeof(double));
            memcpy(tmp_y0, m_y0, m_n_space * sizeof(double));

            m_slice = m_slice_next;
            allocateForSlice(ns_new);
            buildWeightsAndPhaseMask();

            if (update_y0_only) {
                m_transfer.apply(tmp_y0, m_y0);
                project_transfer_manifold(m_slice, m_y0);
                memcpy(m_y_prev, m_y0, ns_new * sizeof(double));
            }
            else {
                m_transfer.apply(tmp_prev, m_y_prev);
                project_transfer_manifold(m_slice, m_y_prev);
                memcpy(m_y0, m_y_prev, ns_new * sizeof(double));
            }
            free(tmp_prev);
            free(tmp_y0);
        }
        else {
            double *dst_buf = m_err_buf;
            if (update_y0_only) {
                m_transfer.apply(m_y0, dst_buf);
                m_slice = m_slice_next;
                m_n_space = ns_new;
                buildWeightsAndPhaseMask();
                project_transfer_manifold(m_slice, dst_buf);
                memcpy(m_y0, dst_buf, ns_new * sizeof(double));
                memcpy(m_y_prev, dst_buf, ns_new * sizeof(double));
            }
            else {
                m_transfer.apply(m_y_prev, dst_buf);
                m_slice = m_slice_next;
                m_n_space = ns_new;
                buildWeightsAndPhaseMask();
                project_transfer_manifold(m_slice, dst_buf);
                memcpy(m_y_prev, dst_buf, ns_new * sizeof(double));
                memcpy(m_y0, dst_buf, ns_new * sizeof(double));
            }
        }
        return true;
    }

    void RadauIVPInitializer::updateBestSnapshot(double res_space, double res_time)
    {
        if (m_has_best && res_space >= m_best_res_space) {
            return;
        }
        m_has_best = true;
        m_best_res_space = res_space;
        m_best_res_time = res_time;
        m_best_c = m_c;
        m_best_nnodes = m_slice.nnodes;
        m_best_n_space = m_n_space;

        if (m_best_t_cap < m_best_nnodes) {
            m_best_t = (double *)realloc(m_best_t, m_best_nnodes * sizeof(double));
            m_best_t_cap = m_best_nnodes;
        }
        if (m_best_y_cap < m_best_n_space) {
            m_best_y = (double *)realloc(m_best_y, m_best_n_space * sizeof(double));
            m_best_y_cap = m_best_n_space;
        }
        memcpy(m_best_t, m_slice.t, m_best_nnodes * sizeof(double));
        memcpy(m_best_y, m_y_prev, m_best_n_space * sizeof(double));
    }

    RadauIVPResult RadauIVPInitializer::run()
    {
        RadauIVPResult res;
        res.min_nnodes_used = m_slice.nnodes;
        res.max_nnodes_used = m_slice.nnodes;

        const Modulating::RadauDGMethod &rm = Modulating::get_radau_dg(m_st);
        const double max_time = (m_cfg.max_time > 0.0) ? m_cfg.max_time : std::max(200.0 * m_tf_ode, 1e5);
        const double dt_min = std::min(1e-7, 1e-6 * m_tf_ode);
        const double dt_max = std::max(1e6, 100.0 * max_time);
        const double t_start = omp_get_wtime();

        signal(SIGINT, &radau_ivp_sigint_handler);
        radau_ivp_sigint_received = 0;

        auto last_print = std::chrono::high_resolution_clock::now();
        const size_t term_cols = get_terminal_cols();
        const double err_order_exp = -1.0 / (double)(m_st + 1);

        // Initial startup phase with fixed c_0 allows diffusion to smooth ODE stimulus kinks onto PDE manifold before freezing
        const int n_startup = 4;
        const double t_freeze = std::min(10.0, 0.02 * m_tf_ode);
        double dt = std::clamp(5e-4 * m_tf_ode, 1e-3, 0.1);
        double t_curr = 0.0;
        double c_prev_step = m_c;
        int freeze_active_steps = 0;
        int mid_remesh_this_step = 0;
        int steps_since_remesh = 0;
        const double amp_init = computePhysicalAmplitude(m_y_prev);
        double amp_curr = amp_init;

        for (int step_idx = 0; step_idx < m_cfg.max_steps && t_curr < max_time && !radau_ivp_sigint_received;) {
            const bool freeze_c = (res.steps_accepted >= n_startup) && (t_curr >= t_freeze) && (amp_curr >= 0.01 * amp_init);
            if (t_curr + dt > max_time) {
                dt = max_time - t_curr;
            }
            if (dt < dt_min) {
                dt = dt_min;
            }

            memcpy(m_y0, m_y_prev, m_n_space * sizeof(double));

            int niters = 0;
            int nfacts = 0;
            bool ok = solveStep(dt, freeze_c, niters, nfacts);
            res.total_newton_iters += niters;
            res.total_factorizations += nfacts;

            if (!ok) {
                // If early freezing hit a violent initial transient or a stalling/collapsing bump hits c_floor, take 1 fixed-c fallback step
                if (freeze_c && ((freeze_active_steps < 3 && dt <= 1e-2 * m_tf_ode) || (m_c * m_c_sign <= 1.1 * m_c_floor) || (amp_curr < 0.05 * amp_init))) {
                    int fb_nit = 0, fb_nf = 0;
                    ok = solveStep(dt, false, fb_nit, fb_nf);
                    res.total_newton_iters += fb_nit;
                    res.total_factorizations += fb_nf;
                }
                if (!ok) {
                    res.steps_rejected++;
                    dt *= 0.5;
                    if (dt < dt_min) {
                        if (m_cfg.verbose) {
                            fmt::println(COLOR_YELLOW "\n[radau-ivp] dt ({:.3e}) fell below dt_min ({:.3e}); stopping." COLOR_RESET, dt, dt_min);
                        }
                        break;
                    }
                    continue;
                }
            }

            // Evaluate stiffly-filtered temporal error estimate on physical variables
            const size_t ns = m_n_space;
            double *y_end = &m_y_stages[(m_st - 1) * ns];
            double err_t = 0.0;

            if (res.steps_accepted >= n_startup) {
                double *e_raw = m_err_buf;
                double *e_filt = m_err_buf + ns;
                for (size_t i = 0; i < ns; i++) {
                    double acc = rm.err_weights[0] * m_y0[i];
                    for (size_t l = 0; l < m_st; l++) {
                        acc += rm.err_weights[l + 1] * m_y_stages[l * ns + i];
                    }
                    e_raw[i] = acc;
                }
                m_condenser.filterErrorVector(e_raw, e_filt);

                double w_sum = 0.0;
                double e_sq = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    const double w = m_phys_weights[i];
                    if (w > 0.0) {
                        const double sc = m_cfg.atol + m_cfg.rtol * std::max(std::abs(m_y0[i]), std::abs(y_end[i]));
                        const double ratio = e_filt[i] / sc;
                        e_sq += w * ratio * ratio;
                        w_sum += w;
                    }
                }
                err_t = (w_sum > 0.0) ? std::sqrt(e_sq / w_sum) : 0.0;
                if (!std::isfinite(err_t)) {
                    err_t = 10.0;
                }

                if (err_t > 1.0 && dt > 1.1 * dt_min) {
                    res.steps_rejected++;
                    const double fac = std::clamp(0.9 * std::pow(err_t, err_order_exp), 0.2, 0.5);
                    dt = std::max(dt_min, fac * dt);
                    continue;
                }
            }

            // Mid-step spatial AMR guard: at most once per step, refine if front sharpened far beyond geps
            double theta = 0.0, err_exp = 0.0, err_space = 0.0;
            if (m_cfg.allow_adapt && mid_remesh_this_step == 0 && m_slice.nnodes < m_cfg.max_nodes) {
                computeSpatialErrorAndMonitor(m_y_stages, true, m_mon_F, m_mon_vmax, theta, err_exp, err_space);
                if (err_space > 100.0 * m_cfg.geps) {
                    const bool adapted = adaptSpatialMesh(err_space, m_mon_F, m_mon_vmax, theta, err_exp, true, true);
                    if (adapted) {
                        mid_remesh_this_step++;
                        steps_since_remesh = 0;
                        res.num_remeshes++;
                        res.min_nnodes_used = std::min(res.min_nnodes_used, m_slice.nnodes);
                        res.max_nnodes_used = std::max(res.max_nnodes_used, m_slice.nnodes);
                        continue;
                    }
                }
            }

            // Accept step
            t_curr += dt;
            res.steps_accepted++;
            step_idx++;
            mid_remesh_this_step = 0;
            steps_since_remesh++;
            if (freeze_c) {
                freeze_active_steps++;
            }
            memcpy(m_y_prev, y_end, ns * sizeof(double));

            // Check wave collapse / extinction
            const double amp = computePhysicalAmplitude(m_y_prev);
            amp_curr = amp;
            if (amp < 1e-6) {
                res.wave_collapsed = true;
                res.final_time = t_curr;
                res.wave_speed = m_c;
                res.nnodes_final = m_slice.nnodes;
                break;
            }

            // Evaluate steady-state criteria: spatial BVP residual + physical temporal rate + speed drift
            m_p[0] = m_c;
            m_slice.evaluateResidual(m_y_prev, m_p, m_err_buf, m_yp_scratch);
            const double res_sp_raw = computeWeightedNorm(m_err_buf);
            const double y_norm_w = computeWeightedNorm(m_y_prev);
            const double res_space = res_sp_raw / (1.0 + y_norm_w);

            const double diff_phys = computePhysicalL2DiffNorm(m_y_prev, m_y0);
            double pnorm_sq = 0.0;
            for (size_t i = 0; i < ns; i++) {
                pnorm_sq += m_phys_weights[i] * m_y_prev[i] * m_y_prev[i];
            }
            const double res_time = diff_phys / (std::max(dt, 1e-15) * (1.0 + std::sqrt(pnorm_sq)));
            const double res_c = std::abs(m_c - c_prev_step) / std::max(std::abs(m_c), 1e-12);
            c_prev_step = m_c;

            res.final_res_space = res_space;
            res.final_res_time = res_time;
            res.final_time = t_curr;
            res.wave_speed = m_c;
            res.nnodes_final = m_slice.nnodes;

            if (freeze_c) {
                updateBestSnapshot(res_space, res_time);
            }

            if (m_cfg.allow_adapt) {
                computeSpatialErrorAndMonitor(m_y_stages, true, m_mon_F, m_mon_vmax, theta, err_exp, err_space);
            }

            // Progress display
            if (!m_cfg.quiet) {
                const auto now = std::chrono::high_resolution_clock::now();
                const double elapsed = std::chrono::duration<double>(now - last_print).count();
                if (m_cfg.verbose) {
                    double min_h = m_slice.h[0], max_h = m_slice.h[0];
                    for (size_t k = 1; k < m_slice.nSub(); k++) {
                        if (m_slice.h[k] < min_h) {
                            min_h = m_slice.h[k];
                        }
                        if (m_slice.h[k] > max_h) {
                            max_h = m_slice.h[k];
                        }
                    }
                    double min_v = m_y_prev[0], max_v = m_y_prev[0], max_r = 0.0;
                    for (size_t q = 0; q < m_slice.nPoints(); q++) {
                        min_v = std::min(min_v, m_y_prev[q * m_node + 0]);
                        max_v = std::max(max_v, m_y_prev[q * m_node + 0]);
                        if (m_node > 1) {
                            max_r = std::max(max_r, std::abs(m_y_prev[q * m_node + 1]));
                        }
                    }
                    fmt::println("[radau-ivp] step={:4d} t={:10.3f} dt={:.3e} c={:.6f} nx={:3d} h=[{:.2e},{:.2e}] v=[{:.2e},{:.2e}] |r|={:.2e} nit={:2d} err_t={:.2e} err_x={:.2e} |R_sp|={:.3e} |R_t|={:.3e} ({})", res.steps_accepted, t_curr, dt, m_c, m_slice.nnodes, min_h, max_h, min_v, max_v, max_r, niters, err_t, err_space, res_space, res_time, m_condenser.isActiveBgs() ? "bgs" : "hw");
                }
                else if (elapsed >= 0.05) {
                    last_print = now;
                    std::string line = fmt::format("[radau-ivp] step={:4d} | t={:9.2f} | dt={:.2e} | c={:.6f} | nx={:3d} | |R_sp|={:.2e}", res.steps_accepted, t_curr, dt, m_c, m_slice.nnodes, res_space);
                    if (line.size() + 1 > term_cols) {
                        line.resize(term_cols > 1 ? term_cols - 1 : 0);
                    }
                    fmt::print("\r{:<{}s}", line, term_cols > 1 ? term_cols - 1 : 0);
                    fflush(stdout);
                }
            }

            // Steady-state convergence check
            if (freeze_active_steps >= 3 && res_space < m_cfg.steady_tol && res_time < m_cfg.steady_tol && res_c < 10.0 * m_cfg.steady_tol) {
                if (m_cfg.allow_adapt && err_space > 5.0 * m_cfg.geps && m_slice.nnodes < m_cfg.max_nodes) {
                    const bool adapted = adaptSpatialMesh(err_space, m_mon_F, m_mon_vmax, theta, err_exp, false, false);
                    if (adapted) {
                        steps_since_remesh = 0;
                        res.num_remeshes++;
                        res.min_nnodes_used = std::min(res.min_nnodes_used, m_slice.nnodes);
                        res.max_nnodes_used = std::max(res.max_nnodes_used, m_slice.nnodes);
                        dt = std::min(dt_max, 2.0 * dt);
                        continue;
                    }
                }
                res.converged_steady = true;
                m_converged_steady = true;
                break;
            }

            // Post-step spatial AMR (refinement and coarsening) with hysteresis and upwind DG transfer
            if (m_cfg.allow_adapt) {
                const bool needs_refine = (err_space > 1.5 * m_cfg.geps) && ((m_slice.nnodes < m_cfg.max_nodes && steps_since_remesh >= 2) || (m_slice.nnodes >= m_cfg.max_nodes && err_space > 5.0 * m_cfg.geps && steps_since_remesh >= 5));
                const bool needs_coarsen = (err_space < 0.05 * m_cfg.geps) && (m_slice.nnodes > m_cfg.min_nodes) && (steps_since_remesh >= 5);
                if (needs_refine || needs_coarsen) {
                    const bool adapted = adaptSpatialMesh(err_space, m_mon_F, m_mon_vmax, theta, err_exp, false, false);
                    if (adapted) {
                        steps_since_remesh = 0;
                        res.num_remeshes++;
                        res.min_nnodes_used = std::min(res.min_nnodes_used, m_slice.nnodes);
                        res.max_nnodes_used = std::max(res.max_nnodes_used, m_slice.nnodes);
                    }
                }
            }

            // Update dt for next step
            if (res.steps_accepted <= n_startup) {
                dt = std::min(dt_max, 2.0 * dt);
            }
            else {
                double fac = (err_t > 1e-16) ? (0.9 * std::pow(err_t, err_order_exp)) : 5.0;
                fac = std::clamp(fac, 0.2, 5.0);
                // Once near steady state, allow faster ramp toward large-dt steady Newton
                if (res_space < 1e-2 && err_t < 0.1) {
                    fac = std::max(fac, 2.5);
                }
                dt = std::clamp(fac * dt, dt_min, dt_max);
            }
        }

        if (radau_ivp_sigint_received) {
            res.interrupted = true;
        }
        radau_ivp_sigint_received = 0;
        signal(SIGINT, SIG_DFL);

        res.wall_seconds = omp_get_wtime() - t_start;
        res.final_time = t_curr;
        res.wave_speed = m_c;
        res.nnodes_final = m_slice.nnodes;

        if (!m_cfg.quiet && !m_cfg.verbose) {
            fmt::println("");
        }

        if (m_cfg.center_wave && !res.wave_collapsed) {
            centerWave();
            res.wave_speed = m_c;
            res.nnodes_final = m_slice.nnodes;
        }

        return res;
    }

    void RadauIVPInitializer::centerWave()
    {
        if (!m_converged_steady && m_has_best && m_best_y && m_best_t && m_best_nnodes >= 2) {
            if (m_best_nnodes != m_slice.nnodes || m_best_n_space != m_n_space) {
                m_slice.updateGrid(m_best_nnodes, m_best_t);
                allocateForSlice(m_slice.n_space);
                buildWeightsAndPhaseMask();
            }
            m_c = m_best_c;
            m_p[0] = m_c;
            m_slice.updateMassMatrices(m_c, m_p[m_np - 1]);
            memcpy(m_y_prev, m_best_y, m_n_space * sizeof(double));
            memcpy(m_y0, m_best_y, m_n_space * sizeof(double));
            m_has_best = false;
        }

        const size_t n_sub = m_slice.nSub();
        const size_t s = m_slice.nstages;
        const size_t m = m_slice.node;
        const size_t n_basis = s + 1;
        if (m_n_space == 0 || n_sub == 0 || m == 0 || s == 0) {
            return;
        }

        // Exact element-wise cumulative integral I(xi) = int_0^xi v(tau) dtau for primary wave variable d=0
        double *I_node = (double *)malloc((n_sub + 1) * sizeof(double));
        I_node[0] = 0.0;
        for (size_t k = 0; k < n_sub; k++) {
            double seg = 0.0;
            const double *yk = &m_y_prev[k * n_basis * m];
            for (size_t i = 0; i < s; i++) {
                seg += m_slice.c_b[i] * yk[(i + 1) * m + 0];
            }
            I_node[k + 1] = I_node[k] + m_slice.h[k] * seg;
        }
        const double I_total = I_node[n_sub];

        // Identify the quietest (minimal |dv/dxi|) rest baseline and check wave amplitude
        const size_t npts = m_slice.nPoints();
        double vmin = m_y_prev[0];
        double vmax = m_y_prev[0];
        double v_rest = m_y_prev[0];
        if (m_has_v_rest) {
            v_rest = m_v_rest;
            for (size_t q = 0; q < npts; q++) {
                const double val = m_y_prev[q * m + 0];
                if (val < vmin) {
                    vmin = val;
                }
                if (val > vmax) {
                    vmax = val;
                }
            }
        }
        else {
            evalSpatialDerivPhys(m_y_prev, m_err_buf);
            double min_slope = std::abs(m_err_buf[0]);
            for (size_t q = 0; q < npts; q++) {
                const double val = m_y_prev[q * m + 0];
                const double sl = std::abs(m_err_buf[q * m + 0]);
                if (val < vmin) {
                    vmin = val;
                }
                if (val > vmax) {
                    vmax = val;
                }
                if (sl < min_slope) {
                    min_slope = sl;
                    v_rest = val;
                }
            }
        }
        if ((vmax - vmin) <= 1e-14) {
            free(I_node);
            return;
        }

        double nodes[n_basis];
        nodes[0] = 0.0;
        for (size_t j = 0; j < s; j++) {
            nodes[j + 1] = m_slice.c_c[j];
        }

        auto cum_integral = [&](double xi) -> double {
            const double wrap = std::floor(xi);
            double r = xi - wrap;
            if (r < 0.0) {
                r += 1.0;
            }
            if (r >= 1.0) {
                return (wrap + 1.0) * I_total;
            }
            if (r <= 0.0) {
                return wrap * I_total;
            }
            const size_t k = find_grid_interval(m_slice.t, m_slice.nnodes, r);
            const double theta = (r - m_slice.t[k]) / m_slice.h[k];
            if (theta <= 0.0) {
                return wrap * I_total + I_node[k];
            }
            const double *yk = &m_y_prev[k * n_basis * m];
            double partial = 0.0;
            for (size_t q = 0; q < s; q++) {
                const double tau = theta * m_slice.c_c[q];
                double v_tau = 0.0;
                for (size_t j = 0; j < n_basis; j++) {
                    double lj = 1.0;
                    for (size_t l = 0; l < n_basis; l++) {
                        if (l != j) {
                            lj *= (tau - nodes[l]) / (nodes[j] - nodes[l]);
                        }
                    }
                    v_tau += lj * yk[j * m + 0];
                }
                partial += m_slice.c_b[q] * v_tau;
            }
            return wrap * I_total + I_node[k] + theta * m_slice.h[k] * partial;
        };

        auto eval_balance = [&](double delta) -> double { return 2.0 * (cum_integral(delta + 0.5) - cum_integral(delta)) - I_total; };

        auto score_center = [&](double delta) -> double {
            double score = 0.0;
            for (size_t k = 0; k < n_sub; k++) {
                const double tk = m_slice.t[k];
                const double hk = m_slice.h[k];
                const double *yk = &m_y_prev[k * n_basis * m];
                for (size_t i = 0; i < s; i++) {
                    const double xi_old = tk + m_slice.c_c[i] * hk;
                    double xi_new = xi_old - delta;
                    xi_new -= std::floor(xi_new);
                    const double sin_val = std::sin(M_PI * xi_new);
                    const double dv = yk[(i + 1) * m + 0] - v_rest;
                    score += hk * m_slice.c_b[i] * (sin_val * sin_val) * (dv * dv);
                }
            }
            return score;
        };

        constexpr size_t M_SCAN = 512;
        double f_scan[M_SCAN + 1];
        for (size_t j = 0; j < M_SCAN; j++) {
            f_scan[j] = eval_balance((double)j / (double)M_SCAN);
        }
        f_scan[M_SCAN] = f_scan[0];

        bool found_root = false;
        double best_delta = 0.0;
        double best_score = -1.0;

        for (size_t j = 0; j < M_SCAN; j++) {
            const double a0 = (double)j / (double)M_SCAN;
            const double b0 = (double)(j + 1) / (double)M_SCAN;
            const double fa0 = f_scan[j];
            const double fb0 = f_scan[j + 1];

            double root = a0;
            bool has_candidate = false;
            if (fa0 == 0.0) {
                root = a0;
                has_candidate = true;
            }
            else if ((fa0 < 0.0 && fb0 > 0.0) || (fa0 > 0.0 && fb0 < 0.0)) {
                double a = a0;
                double b = b0;
                double fa = fa0;
                for (int it = 0; it < 60; it++) {
                    const double mid = 0.5 * (a + b);
                    const double fm = eval_balance(mid);
                    if (fm == 0.0 || (b - a) <= 1e-15) {
                        a = mid;
                        b = mid;
                        break;
                    }
                    if ((fa < 0.0 && fm < 0.0) || (fa > 0.0 && fm > 0.0)) {
                        a = mid;
                        fa = fm;
                    }
                    else {
                        b = mid;
                    }
                }
                root = 0.5 * (a + b);
                has_candidate = true;
            }

            if (has_candidate) {
                root -= std::floor(root);
                const double sc = score_center(root);
                if (!found_root || sc > best_score) {
                    found_root = true;
                    best_score = sc;
                    best_delta = root;
                }
            }
        }

        free(I_node);

        if (!found_root) {
            return;
        }
        best_delta -= std::floor(best_delta);
        if (best_delta <= 1e-12 || (1.0 - best_delta) <= 1e-12) {
            return;
        }

        // Apply exact circular shift xi_new = (xi_old - best_delta) mod 1, preserving the adaptive AMR grid
        const size_t k0 = find_grid_interval(m_slice.t, m_slice.nnodes, best_delta);
        constexpr double SNAP_TOL = 1e-12;
        bool split = false;
        size_t k_start = k0;
        size_t n_new = n_sub;

        if ((best_delta - m_slice.t[k0]) <= SNAP_TOL) {
            k_start = k0;
        }
        else if ((m_slice.t[k0 + 1] - best_delta) <= SNAP_TOL) {
            k_start = (k0 + 1) % n_sub;
        }
        else {
            split = true;
            n_new = n_sub + 1;
        }

        double *t_new = (double *)malloc((n_new + 1) * sizeof(double));
        double *Y_new = (double *)malloc((n_new * n_basis + 1) * m * sizeof(double));

        if (!split) {
            t_new[0] = 0.0;
            for (size_t j = 0; j < n_new; j++) {
                const size_t ok = (k_start + j) % n_sub;
                t_new[j + 1] = t_new[j] + m_slice.h[ok];
                memcpy(&Y_new[j * n_basis * m], &m_y_prev[ok * n_basis * m], n_basis * m * sizeof(double));
            }
            t_new[n_new] = 1.0;
        }
        else {
            double xi_sub[n_basis];

            // Element 0: right piece [best_delta, t[k0+1]] mapped to [0, h_r]
            const double h_r = m_slice.t[k0 + 1] - best_delta;
            t_new[0] = 0.0;
            t_new[1] = h_r;
            xi_sub[0] = best_delta;
            for (size_t i = 0; i < s; i++) {
                xi_sub[i + 1] = best_delta + m_slice.c_c[i] * h_r;
            }
            eval_slice_dense_output(m_slice, m_y_prev, n_basis, xi_sub, &Y_new[0]);

            // Old elements (k0 + 1) .. (n_sub - 1)
            size_t dst_j = 1;
            for (size_t ok = k0 + 1; ok < n_sub; ok++, dst_j++) {
                t_new[dst_j + 1] = t_new[dst_j] + m_slice.h[ok];
                memcpy(&Y_new[dst_j * n_basis * m], &m_y_prev[ok * n_basis * m], n_basis * m * sizeof(double));
            }

            // Old elements 0 .. (k0 - 1)
            for (size_t ok = 0; ok < k0; ok++, dst_j++) {
                t_new[dst_j + 1] = t_new[dst_j] + m_slice.h[ok];
                memcpy(&Y_new[dst_j * n_basis * m], &m_y_prev[ok * n_basis * m], n_basis * m * sizeof(double));
            }

            // Final element (n_new - 1): left piece [t[k0], best_delta] mapped to [1 - h_l, 1]
            const double h_l = best_delta - m_slice.t[k0];
            t_new[n_new] = 1.0;
            xi_sub[0] = m_slice.t[k0];
            for (size_t i = 0; i < s; i++) {
                xi_sub[i + 1] = m_slice.t[k0] + m_slice.c_c[i] * h_l;
            }
            eval_slice_dense_output(m_slice, m_y_prev, n_basis, xi_sub, &Y_new[(n_new - 1) * n_basis * m]);
        }

        // Exact periodic wrap at right endpoint
        memcpy(&Y_new[n_new * n_basis * m], Y_new, m * sizeof(double));

        m_slice.updateGrid(n_new + 1, t_new);
        m_slice.updateMassMatrices(m_c, m_p[m_np - 1]);
        allocateForSlice(m_slice.n_space);
        buildWeightsAndPhaseMask();
        memcpy(m_y_prev, Y_new, m_n_space * sizeof(double));
        memcpy(m_y0, Y_new, m_n_space * sizeof(double));

        free(t_new);
        free(Y_new);
    }

    void RadauIVPInitializer::exportInitialData(size_t &nnodes_out, double **t_out, double **y_out, double &wave_speed_out) const
    {
        // Use the best-residual snapshot if we didn't finish at steady state (e.g. modulating wave)
        // or the final converged state directly if it's already best/converged.
        Modulating::SpatialSlice tmp_slice;
        const Modulating::SpatialSlice *use_slice = &m_slice;
        const double *use_y = m_y_prev;
        wave_speed_out = m_c;

        if (!m_converged_steady && m_has_best) {
            if (m_best_nnodes != m_slice.nnodes || m_best_n_space != m_n_space) {
                tmp_slice = m_slice;
                tmp_slice.updateGrid(m_best_nnodes, m_best_t);
                use_slice = &tmp_slice;
                use_y = m_best_y;
                wave_speed_out = m_best_c;
            }
            else {
                bool same = true;
                for (size_t i = 0; i < m_n_space; i++) {
                    if (m_best_y[i] != m_y_prev[i]) {
                        same = false;
                        break;
                    }
                }
                if (!same) {
                    tmp_slice = m_slice;
                    tmp_slice.updateGrid(m_best_nnodes, m_best_t);
                    use_slice = &tmp_slice;
                    use_y = m_best_y;
                    wave_speed_out = m_best_c;
                }
            }
        }

        const size_t n_sub = use_slice->nSub();
        const size_t s = use_slice->nstages;
        // Sample interior GL subinterval points so Collocator's piecewise-linear startup captures high-order waveform
        const size_t m_sub = std::clamp<size_t>((160 + n_sub - 1) / n_sub, 2, s);
        nnodes_out = n_sub * m_sub + 1;

        *t_out = (double *)malloc(nnodes_out * sizeof(double));
        *y_out = (double *)malloc(nnodes_out * m_node * sizeof(double));

        size_t pos = 0;
        for (size_t k = 0; k < n_sub; k++) {
            const double tk = use_slice->t[k];
            const double hk = use_slice->h[k];
            (*t_out)[pos++] = tk;
            for (size_t j = 1; j < m_sub; j++) {
                (*t_out)[pos++] = tk + ((double)j / (double)m_sub) * hk;
            }
        }
        (*t_out)[pos++] = 1.0;

        eval_slice_dense_output(*use_slice, use_y, nnodes_out, *t_out, *y_out);
        // Ensure exact periodic wrap
        memcpy(&(*y_out)[(nnodes_out - 1) * m_node], *y_out, m_node * sizeof(double));
    }

    void RadauIVPInitializer::exportPhysicalProfile(size_t npts_out, double **x_out, double **y_phys_out) const
    {
        *x_out = (double *)malloc(npts_out * sizeof(double));
        *y_phys_out = (double *)malloc(npts_out * m_node_ode * sizeof(double));
        double *xi = (double *)malloc(npts_out * sizeof(double));
        double *y_full = (double *)malloc(npts_out * m_node * sizeof(double));

        for (size_t i = 0; i < npts_out; i++) {
            xi[i] = (double)i / (double)(npts_out - 1);
            (*x_out)[i] = m_L * xi[i];
        }
        eval_slice_dense_output(m_slice, m_y_prev, npts_out, xi, y_full);

        for (size_t i = 0; i < npts_out; i++) {
            size_t out_d = 0;
            for (size_t d = 0; d < m_node; d++) {
                if (m_phys_mask[d] > 0.5) {
                    (*y_phys_out)[i * m_node_ode + out_d] = y_full[i * m_node + d];
                    out_d++;
                }
            }
        }

        free(xi);
        free(y_full);
    }
} // namespace TWIST
