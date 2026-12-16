#include "preprocess/radau_dg_sim.h"
#include "cli/colors.h"
#include "fmt/core.h"
#include "indicators/progress_bar.hpp"
#include "linalg.h"
#include "python/plotting.h"
#include "tools/helpers.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <omp.h>
#include <signal.h>
#include <stdexcept>
#include <thread>

namespace
{
    volatile sig_atomic_t radau_dg_sim_sigint_received = 0;

    void radau_dg_sim_sigint_handler(int)
    {
        radau_dg_sim_sigint_received = 1;
    }

    /**
     * @brief Binary search locating the subinterval k such that x[k] <= key <= x[k + 1].
     */
    size_t find_grid_interval(const double *x, const size_t n, const double key)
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

    /**
     * @brief Projects interior GL stage values along the zero-integral Legendre jump mode q
     *        so that y_{k+1,0} - y_{k,0} == g^T (y_{k,1..s} - y_{k,0} * 1) with g = A_gl^{-T} b.
     *
     * Eliminates Index-2 periodic impulses on zero-diffusion advection components after mesh
     * transfer at small time steps.
     */
    void project_transfer_manifold(const TWIST::Modulating::SpatialSlice &sl, double *Y)
    {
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
        // Enforce exact periodic wrap at right endpoint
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
    }
} // namespace

namespace TWIST
{
    RadauDGSimulator::~RadauDGSimulator()
    {
        freeBuffers();
    }

    void RadauDGSimulator::freeBuffers()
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
        safe_free(m_rhs_buf);
        safe_free(m_dk_buf);
        safe_free(m_yp_scratch);
        safe_free(m_mass_tmp);
        safe_free(m_err_buf);
        safe_free(m_quad_weights);
        safe_free(m_phys_weights);
        safe_free(m_phys_mask);
        safe_free(m_phys_indices);
        safe_free(m_mon_F);
        safe_free(m_mon_v);
        safe_free(m_mon_vmax);
        safe_free(m_mon_work);

        m_n_space = 0;
        m_space_cap = 0;
        m_mon_cap = 0;
        m_node = 0;
        m_node_ode = 0;
        m_np = 0;
        m_L = 0.0;
        m_c = 0.0;
    }

    void RadauDGSimulator::allocateForSlice(const size_t n_space)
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
            m_rhs_buf = (double *)realloc(m_rhs_buf, m_st * cap * sizeof(double));
            m_dk_buf = (double *)realloc(m_dk_buf, m_st * cap * sizeof(double));
            m_yp_scratch = (double *)realloc(m_yp_scratch, cap * sizeof(double));
            m_mass_tmp = (double *)realloc(m_mass_tmp, cap * sizeof(double));
            m_err_buf = (double *)realloc(m_err_buf, 2 * cap * sizeof(double));
            m_quad_weights = (double *)realloc(m_quad_weights, cap * sizeof(double));
            m_phys_weights = (double *)realloc(m_phys_weights, cap * sizeof(double));
            m_space_cap = cap;
        }

        const size_t need_mon = std::max(m_slice.nnodes + 4, m_max_nodes + 4);
        if (m_mon_cap < need_mon) {
            m_mon_F = (double *)realloc(m_mon_F, need_mon * sizeof(double));
            m_mon_v = (double *)realloc(m_mon_v, need_mon * sizeof(double));
            m_mon_vmax = (double *)realloc(m_mon_vmax, need_mon * sizeof(double));
            m_mon_cap = need_mon;
        }
        const size_t mon_work_len = 2 * m_slice.node * m_slice.nstages + m_slice.nstages * m_slice.nstages + 16;
        m_mon_work = (double *)realloc(m_mon_work, mon_work_len * sizeof(double));
    }

    void RadauDGSimulator::buildPhysicalMetadata()
    {
        m_node = m_slice.node;
        m_node_ode = m_node - m_slice.ndiff;

        m_phys_mask = (double *)realloc(m_phys_mask, m_node * sizeof(double));
        m_phys_indices = (int *)realloc(m_phys_indices, m_node_ode * sizeof(int));

        for (size_t d = 0; d < m_node; d++) {
            m_phys_mask[d] = 1.0;
        }
        for (size_t q = 0; q < m_slice.ndiff; q++) {
            const int idx_r = m_slice.to_delete[q];
            if (idx_r >= 0 && (size_t)idx_r < m_node) {
                m_phys_mask[idx_r] = 0.0;
            }
        }

        size_t pos = 0;
        for (size_t d = 0; d < m_node; d++) {
            if (m_phys_mask[d] > 0.5 && pos < m_node_ode) {
                m_phys_indices[pos] = (int)d;
                pos++;
            }
        }
    }

    void RadauDGSimulator::buildWeights()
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

    void RadauDGSimulator::initFromCollocator(const Collocator &col, const double vscale, const RadauDGSimConfig &cfg)
    {
        Modulating::SpatialSlice slice;
        slice.initFromCollocator(col);

        Collocator &col_mut = *((Collocator *)&col);
        const size_t np = col.getNParam();
        initFromSlice(slice, col_mut.y(), col.p(), np, cfg);

        // Apply optional initial voltage perturbation consistently to v_0 and its derivative r_0 = (v_0)_x
        if (vscale != 0.0 && m_node > 0) {
            const double scale = 1.0 + vscale;
            const size_t npts = m_slice.nPoints();
            const bool v0_is_diffusive = (m_slice.ndiff > 0 && m_slice.to_delete[0] == 1);
            for (size_t q = 0; q < npts; q++) {
                m_y_prev[q * m_node + 0] *= scale;
                if (v0_is_diffusive) {
                    m_y_prev[q * m_node + 1] *= scale;
                }
            }
            memcpy(m_y0, m_y_prev, m_n_space * sizeof(double));
        }
    }

    void RadauDGSimulator::initFromSlice(const Modulating::SpatialSlice &slice, const double *y_init, const double *p_in, const size_t np, const RadauDGSimConfig &cfg)
    {
        freeBuffers();

        m_cfg = cfg;
        m_st = cfg.st;
        if (m_st < 2 || m_st > Modulating::MAX_RADAU_STAGES) {
            throw std::invalid_argument("RadauDGSimulator: st must be between 2 and 10");
        }
        if (np == 0 || !p_in || !y_init) {
            throw std::invalid_argument("RadauDGSimulator: invalid initial state or parameter vector");
        }

        m_c = p_in[0];
        if (std::abs(m_c) < 1e-14) {
            throw std::invalid_argument("RadauDGSimulator: wave speed c must be nonzero for co-moving DAE formulation");
        }

        m_np = np;
        m_p = (double *)malloc(np * sizeof(double));
        memcpy(m_p, p_in, np * sizeof(double));

        m_slice = slice;
        const double sps = m_p[m_np - 1];
        m_L = sps * m_slice.unscaled_spatial_period;
        if (m_L <= 0.0) {
            throw std::invalid_argument("RadauDGSimulator: spatial period L must be positive");
        }
        m_slice.updateMassMatrices(m_c, sps);

        m_min_nodes = std::min(cfg.min_nodes, m_slice.nnodes);
        m_max_nodes = std::max(cfg.max_nodes, m_slice.nnodes);

        buildPhysicalMetadata();
        allocateForSlice(m_slice.n_space);
        buildWeights();

        memcpy(m_y_prev, y_init, m_n_space * sizeof(double));
        memcpy(m_y0, y_init, m_n_space * sizeof(double));
        m_condenser.setMode(Modulating::LocalStageSolverMode::Hybrid);
    }

    double RadauDGSimulator::computeWeightedNorm(const double *vec) const
    {
        double sq = 0.0;
        for (size_t i = 0; i < m_n_space; i++) {
            sq += m_quad_weights[i] * vec[i] * vec[i];
        }
        return std::sqrt(sq);
    }

    double RadauDGSimulator::computeStageResidualNorm(const double *res_stages) const
    {
        double sq = 0.0;
        for (size_t l = 0; l < m_st; l++) {
            const double *rl = &res_stages[l * m_n_space];
            for (size_t i = 0; i < m_n_space; i++) {
                sq += m_quad_weights[i] * rl[i] * rl[i];
            }
        }
        return std::sqrt(sq);
    }

    void RadauDGSimulator::evalStepResidual(const double *y_stages, const double dt, double *res_stages) const
    {
        const Modulating::RadauDGMethod &rm = Modulating::get_radau_dg(m_st);
        const size_t ns = m_n_space;

        // Term 1: B_M(c, L) * (Y_{n,j} - Y_{n,0})
        for (size_t j = 0; j < m_st; j++) {
            const double *yj = &y_stages[j * ns];
            for (size_t i = 0; i < ns; i++) {
                m_mass_tmp[i] = yj[i] - m_y0[i];
            }
            m_slice.applyMassOpSparse(m_slice.m_nnz, m_slice.m_rows, m_slice.m_cols, m_slice.m_vals, m_mass_tmp, &res_stages[j * ns], 1.0, 0.0);
        }

        // Term 2: -dt * sum_{l=0}^{st-1} A^R_{j,l} R_space(Y_{n,l}; p)
        for (size_t l = 0; l < m_st; l++) {
            m_slice.evaluateResidual(&y_stages[l * ns], m_p, m_mass_tmp, m_yp_scratch);
            for (size_t j = 0; j < m_st; j++) {
                const double scale = -dt * rm.A[j * m_st + l];
                double *rj = &res_stages[j * ns];
                for (size_t i = 0; i < ns; i++) {
                    rj[i] += scale * m_mass_tmp[i];
                }
            }
        }
    }

    bool RadauDGSimulator::solveStep(const double dt, int &out_niters, int &out_nfacts)
    {
        const size_t ns = m_n_space;
        const size_t total = m_st * ns;

        out_niters = 0;
        out_nfacts = 0;

        // Constant stage predictor Y_{n,l} = Y_{n,0}
        for (size_t l = 0; l < m_st; l++) {
            memcpy(&m_y_stages[l * ns], m_y0, ns * sizeof(double));
        }

        evalStepResidual(m_y_stages, dt, m_res_stages);
        double norm_r = computeStageResidualNorm(m_res_stages);
        const double norm_r0 = norm_r;

        const double y0_norm_w = computeWeightedNorm(m_y0);
        const double newton_rtol = std::min(1e-8, 0.05 * m_cfg.rtol);
        const double newton_atol = 1e-12;

        if (norm_r <= newton_atol * (1.0 + y0_norm_w)) {
            return true;
        }

        constexpr int MAX_NEWTON_ITERS = 20;
        constexpr int MAX_CHORD_STEPS = 4;
        double prev_norm_r = norm_r;
        int chord_count = 0;
        bool has_factor = false;

        for (int iter = 0; iter < MAX_NEWTON_ITERS; iter++) {
            out_niters = iter + 1;

            const bool need_factor = (iter == 0) || !has_factor || (chord_count >= MAX_CHORD_STEPS) || (norm_r > 0.35 * prev_norm_r);
            const double rel_r = (norm_r0 > 0.0) ? (norm_r / norm_r0) : 0.0;
            const double local_rtol = std::clamp(0.01 * std::min(rel_r, newton_rtol), 1e-12, 1e-9);

            if (need_factor) {
                m_condenser.factor(&m_slice, m_st, m_y_stages, m_p, dt, true);
                out_nfacts++;
                chord_count = 0;
                has_factor = true;
            }
            else {
                chord_count++;
            }

            for (size_t i = 0; i < total; i++) {
                m_rhs_buf[i] = -m_res_stages[i];
            }
            m_condenser.solveLocalStages(m_rhs_buf, m_dk_buf, true, local_rtol);

            // Compute weighted Newton step norm
            double step_sq = 0.0;
            for (size_t l = 0; l < m_st; l++) {
                const double *dl = &m_dk_buf[l * ns];
                for (size_t i = 0; i < ns; i++) {
                    step_sq += m_quad_weights[i] * dl[i] * dl[i];
                }
            }
            const double step_norm = std::sqrt(step_sq);
            if (!std::isfinite(step_norm)) {
                return false;
            }

            // Damped backtracking line search
            double damp = 1.0;
            const double min_damp = std::pow(0.5, 10);
            bool accepted_ls = false;
            double norm_trial = norm_r;

            while (damp >= min_damp) {
                for (size_t i = 0; i < total; i++) {
                    m_y_trial[i] = m_y_stages[i] + damp * m_dk_buf[i];
                }
                evalStepResidual(m_y_trial, dt, m_res_trial);
                norm_trial = computeStageResidualNorm(m_res_trial);

                if (std::isfinite(norm_trial) && (norm_trial < norm_r || norm_trial <= newton_atol * (1.0 + y0_norm_w) + newton_rtol * norm_r0)) {
                    accepted_ls = true;
                    break;
                }
                damp *= 0.5;
            }

            if (!accepted_ls) {
                if (!need_factor) {
                    has_factor = false;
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
            prev_norm_r = norm_r;
            norm_r = norm_trial;

            if ((norm_r <= newton_atol * (1.0 + y0_norm_w) + newton_rtol * std::max(norm_r0, 1e-30)) && (damp * step_norm <= newton_atol * (1.0 + y0_norm_w) + 10.0 * newton_rtol * y0_norm_w)) {
                return true;
            }
        }

        return (norm_r <= 1e-6 * std::max(1.0, norm_r0));
    }

    void RadauDGSimulator::computeSpatialErrorAndMonitor(const double *y_stages, double *F_cum, double *v_max, double &theta, double &err_exp, double &err_space) const
    {
        const size_t n_sub = m_slice.nSub();
        const size_t nn = m_slice.nnodes;

        for (size_t k = 0; k < n_sub; k++) {
            v_max[k] = 0.0;
        }

        for (size_t l = 0; l < m_st; l++) {
            const double *yl = &y_stages[l * m_n_space];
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

    bool RadauDGSimulator::adaptSpatialMesh(const double err_space, double *F_cum, double *v_max, const double theta, const double err_exp, const bool force_unconstrained, const bool update_y0_only)
    {
        const bool small_change = (!force_unconstrained) && (err_space <= 100.0 * m_cfg.geps);
        size_t nn_new = m_slice.nnodes;
        double *t_new = m_slice.equidistributeMesh(F_cum, v_max, theta, err_exp, m_cfg.geps, m_min_nodes, m_max_nodes, nn_new, small_change);

        // Hysteresis against unnecessary remesh churn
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
            double *tmp_src = (double *)malloc(m_n_space * sizeof(double));
            memcpy(tmp_src, update_y0_only ? m_y0 : m_y_prev, m_n_space * sizeof(double));

            m_slice = m_slice_next;
            allocateForSlice(ns_new);
            buildWeights();

            m_transfer.apply(tmp_src, m_y_prev);
            project_transfer_manifold(m_slice, m_y_prev);
            memcpy(m_y0, m_y_prev, ns_new * sizeof(double));
            free(tmp_src);
        }
        else {
            double *dst_buf = m_err_buf;
            m_transfer.apply(update_y0_only ? m_y0 : m_y_prev, dst_buf);
            m_slice = m_slice_next;
            m_n_space = ns_new;
            buildWeights();
            project_transfer_manifold(m_slice, dst_buf);
            memcpy(m_y_prev, dst_buf, ns_new * sizeof(double));
            memcpy(m_y0, dst_buf, ns_new * sizeof(double));
        }
        return true;
    }

    void RadauDGSimulator::evalPhysical(const double *Y_comoving, const size_t nxeval, const double *xeval, double *y_phys_out) const
    {
        const size_t s = m_slice.nstages;
        const size_t n_basis = s + 1;
        const size_t m = m_slice.node;
        const size_t m_ode = m_node_ode;
        const size_t n_sub = m_slice.nSub();
        const double inv_L = 1.0 / m_L;

        double nodes[n_basis];
        nodes[0] = 0.0;
        for (size_t j = 0; j < s; j++) {
            nodes[j + 1] = m_slice.c_c[j];
        }

        // Precompute barycentric denominators for the spatial GL nodes {0, c_1, ..., c_s}
        double inv_den[n_basis];
        for (size_t j = 0; j < n_basis; j++) {
            double den = 1.0;
            for (size_t l = 0; l < n_basis; l++) {
                if (l != j) {
                    den *= (nodes[j] - nodes[l]);
                }
            }
            inv_den[j] = 1.0 / den;
        }

        double w[n_basis];
        for (size_t q = 0; q < nxeval; q++) {
            const double xi = xeval[q] * inv_L;
            double *dst = &y_phys_out[q * m_ode];
            if (xi <= 0.0) {
                for (size_t d = 0; d < m_ode; d++) {
                    dst[d] = Y_comoving[m_phys_indices[d]];
                }
                continue;
            }
            if (xi >= 1.0) {
                const double *end_blk = &Y_comoving[n_sub * n_basis * m];
                for (size_t d = 0; d < m_ode; d++) {
                    dst[d] = end_blk[m_phys_indices[d]];
                }
                continue;
            }

            const size_t k = find_grid_interval(m_slice.t, m_slice.nnodes, xi);
            const double theta = (xi - m_slice.t[k]) / m_slice.h[k];

            for (size_t j = 0; j < n_basis; j++) {
                double prod = inv_den[j];
                for (size_t l = 0; l < n_basis; l++) {
                    if (l != j) {
                        prod *= (theta - nodes[l]);
                    }
                }
                w[j] = prod;
            }

            const double *src_blk = &Y_comoving[k * n_basis * m];
            for (size_t d = 0; d < m_ode; d++) {
                const int idx = m_phys_indices[d];
                double val = w[0] * src_blk[idx];
                for (size_t j = 1; j < n_basis; j++) {
                    val += w[j] * src_blk[j * m + idx];
                }
                dst[d] = val;
            }
        }
    }

    RadauDGSimResult RadauDGSimulator::run(const double tf, const size_t nteval, const double *teval, const size_t nxeval, const double *xeval, double *yeval, RunObserver *observer)
    {
        OpenBLASThreadContext __openblas_context(1);
        omp_set_max_active_levels(1);

        RadauDGSimResult res;
        res.min_nnodes_used = m_slice.nnodes;
        res.max_nnodes_used = m_slice.nnodes;
        res.nnodes_final = m_slice.nnodes;

        const double t_start = omp_get_wtime();
        const bool saving_checkpoints = (nteval > 0 && teval != nullptr && yeval != nullptr && nxeval > 0 && xeval != nullptr);
        size_t i_next = 0;

        // Evaluate initial state at any t <= 0 checkpoints
        if (saving_checkpoints) {
            while (i_next < nteval && teval[i_next] <= 0.0) {
                evalPhysical(m_y_prev, nxeval, xeval, &yeval[i_next * nxeval * m_node_ode]);
                i_next++;
            }
        }

        if (tf <= 0.0) {
            if (saving_checkpoints) {
                while (i_next < nteval) {
                    evalPhysical(m_y_prev, nxeval, xeval, &yeval[i_next * nxeval * m_node_ode]);
                    i_next++;
                }
            }
            res.final_time = 0.0;
            res.wall_seconds = omp_get_wtime() - t_start;
            return res;
        }

        const Modulating::RadauDGMethod &rm = Modulating::get_radau_dg(m_st);
        const double loop_time = m_L / std::abs(m_c);
        const double dt_min = std::min(1e-7, 1e-6 * tf);
        const double auto_dt_max = std::max(dt_min, std::min(tf, 0.25 * loop_time));
        const double dt_max = (m_cfg.max_dt > 0.0) ? std::max(dt_min, std::min(tf, m_cfg.max_dt)) : auto_dt_max;
        const double err_order_exp = -1.0 / (double)(m_st + 1);

        // Progress bar (matches DIRK/IIF2 UX when not quiet/verbose)
        using namespace indicators;
        int prog = 0;
        const bool show_pbar = (!m_cfg.quiet) && (!m_cfg.verbose) && (observer == nullptr);
        ProgressBar pbar{ option::BarWidth{ 50 }, option::Start{ "|" }, option::Fill{ "█" }, option::Lead{ "█" }, option::Remainder{ "-" }, option::End{ "|" }, option::PrefixText{ "[simulating] " }, option::ShowPercentage(true), option::ShowElapsedTime(true), option::ShowRemainingTime(true) };
        if (show_pbar) {
            pbar.print_progress();
        }

        // Optional live animation setup (matches drxd.h binary protocol)
        int animation_thread_code = INT_MAX;
        std::thread *animation_thread = nullptr;
        FILE *animation_file = nullptr;
        double *anim_buf = nullptr;
        if (m_cfg.animate && nxeval > 0 && xeval != nullptr) {
            std::filesystem::create_directories(".cache");
            animation_file = fopen(".cache/animation.dat", "wb");
            fflush(animation_file);
            anim_buf = (double *)malloc(nxeval * m_node_ode * sizeof(double));
            animation_thread = new std::thread([&] { animation_thread_code = run_python_script(TWIST::Python::animate::get_script(), {}); });

            evalPhysical(m_y_prev, nxeval, xeval, anim_buf);
            fseek(animation_file, 0, SEEK_SET);
            double d_nx = (double)nxeval;
            double dnode = (double)m_node_ode;
            fwrite(&d_nx, 1, sizeof(double), animation_file);
            fwrite(&dnode, 1, sizeof(double), animation_file);
            fwrite(xeval, 1, nxeval * sizeof(double), animation_file);
            fwrite(anim_buf, 1, nxeval * m_node_ode * sizeof(double), animation_file);
            fflush(animation_file);
            std::this_thread::sleep_for(std::chrono::duration<double>(1.0));
        }

        signal(SIGINT, &radau_dg_sim_sigint_handler);
        radau_dg_sim_sigint_received = 0;

        double t_curr = 0.0;
        double dt = std::clamp(std::min(1e-2, 0.01 * loop_time), dt_min, dt_max);
        int mid_remesh_this_step = 0;
        int steps_since_remesh = 0;
        double w_t[Modulating::MAX_RADAU_STAGES + 1];

        while (t_curr < tf && ((!observer && !radau_dg_sim_sigint_received) || (observer && !observer->shouldStop()))) {
            if (t_curr + dt > tf) {
                dt = tf - t_curr;
            }
            if (dt <= 0.0) {
                break;
            }

            memcpy(m_y0, m_y_prev, m_n_space * sizeof(double));

            int niters = 0;
            int nfacts = 0;
            const bool ok = solveStep(dt, niters, nfacts);
            res.total_newton_iters += niters;
            res.total_factorizations += nfacts;

            if (!ok) {
                res.steps_rejected++;
                dt *= 0.5;
                if (dt < dt_min) {
                    if (m_cfg.verbose) {
                        fmt::println(COLOR_YELLOW "[radau-dg-sim] dt ({:.3e}) fell below dt_min ({:.3e}); stopping." COLOR_RESET, dt, dt_min);
                    }
                    break;
                }
                continue;
            }

            // Stiffly-filtered Radau temporal error estimate on physical variables.
            // If Newton exited immediately at iteration 0 (exact steady state), all stages equal Y_{n,0}
            // so the temporal error is identically zero and m_condenser may not have been factored yet.
            const size_t ns = m_n_space;
            const double *y_end = &m_y_stages[(m_st - 1) * ns];
            double err_t = 0.0;
            if (niters > 0) {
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
            }

            if (err_t > 1.0 && dt > 1.1 * dt_min) {
                res.steps_rejected++;
                const double fac = std::clamp(0.9 * std::pow(err_t, err_order_exp), 0.2, 0.5);
                dt = std::max(dt_min, fac * dt);
                continue;
            }

            // Mid-step spatial AMR guard (at most once per step) if front sharpened far beyond geps
            double theta = 0.0, err_exp = 0.0, err_space = 0.0;
            if (m_cfg.allow_adapt && mid_remesh_this_step == 0 && m_slice.nnodes < m_max_nodes) {
                computeSpatialErrorAndMonitor(m_y_stages, m_mon_F, m_mon_vmax, theta, err_exp, err_space);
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

            // Accept step [t_curr, t_next]
            const double t_next = t_curr + dt;
            res.steps_accepted++;
            mid_remesh_this_step = 0;
            steps_since_remesh++;

            // Dense output sampling for all teval points in (t_curr, t_next]
            if (saving_checkpoints) {
                const double t_tol = 1e-12 * std::max(dt, 1.0);
                while (i_next < nteval && teval[i_next] <= t_next + t_tol) {
                    const double t_q = teval[i_next];
                    const double tau = std::clamp((t_q - t_curr) / dt, 0.0, 1.0);
                    Modulating::radau_dense_weights(m_st, tau, w_t);
                    for (size_t i = 0; i < ns; i++) {
                        double val = w_t[0] * m_y0[i];
                        for (size_t l = 0; l < m_st; l++) {
                            val += w_t[l + 1] * m_y_stages[l * ns + i];
                        }
                        m_mass_tmp[i] = val;
                    }
                    evalPhysical(m_mass_tmp, nxeval, xeval, &yeval[i_next * nxeval * m_node_ode]);
                    i_next++;
                }
            }

            memcpy(m_y_prev, y_end, ns * sizeof(double));
            t_curr = t_next;

            // Progress update
            if (observer) {
                const int prog_new = std::min(100, (int)(100.0 * (t_curr / tf)));
                if (prog_new > prog) {
                    ProgressEvent pe;
                    pe.fraction = std::min(1.0, t_curr / tf);
                    pe.current_step = res.steps_accepted;
                    pe.nnodes = m_slice.nnodes;
                    pe.status_text = fmt::format("Simulating t = {:.3f} / {:.3f} (step {}, nodes = {})", t_curr, tf, res.steps_accepted, m_slice.nnodes);
                    observer->onProgress(pe);
                    prog = prog_new;
                }
            }
            else if (show_pbar) {
                const int prog_new = std::min(100, (int)(100.0 * (t_curr / tf)));
                if (prog_new > prog) {
                    pbar.set_progress(prog_new);
                    prog = prog_new;
                }
            }
            else if (m_cfg.verbose) {
                fmt::println("[radau-dg-sim] step={:4d} t={:10.4f}/{:.4f} dt={:.3e} nx={:3d} nit={:2d} err_t={:.2e} err_x={:.2e}", res.steps_accepted, t_curr, tf, dt, m_slice.nnodes, niters, err_t, err_space);
            }

            // Live animation frame update
            if (m_cfg.animate && animation_file && (animation_thread_code == INT_MAX)) {
                evalPhysical(m_y_prev, nxeval, xeval, anim_buf);
                fseek(animation_file, 0, SEEK_SET);
                double d_nx = (double)nxeval;
                double dnode = (double)m_node_ode;
                fwrite(&d_nx, 1, sizeof(double), animation_file);
                fwrite(&dnode, 1, sizeof(double), animation_file);
                fwrite(xeval, 1, nxeval * sizeof(double), animation_file);
                fwrite(anim_buf, 1, nxeval * m_node_ode * sizeof(double), animation_file);
                fflush(animation_file);
            }

            // Post-step spatial AMR (refinement and coarsening) with upwind DG transfer
            if (m_cfg.allow_adapt) {
                computeSpatialErrorAndMonitor(m_y_stages, m_mon_F, m_mon_vmax, theta, err_exp, err_space);
                const bool needs_refine = (err_space > 1.5 * m_cfg.geps) && ((m_slice.nnodes < m_max_nodes && steps_since_remesh >= 2) || (m_slice.nnodes >= m_max_nodes && err_space > 5.0 * m_cfg.geps && steps_since_remesh >= 5));
                const bool needs_coarsen = (err_space < 0.05 * m_cfg.geps) && (m_slice.nnodes > m_min_nodes) && (steps_since_remesh >= 5);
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
            double fac = (err_t > 1e-16) ? (0.9 * std::pow(err_t, err_order_exp)) : 5.0;
            fac = std::clamp(fac, 0.2, 5.0);
            dt = std::clamp(fac * dt, dt_min, dt_max);
        }

        const bool was_stopped = observer ? observer->shouldStop() : (radau_dg_sim_sigint_received != 0);
        // Fill any remaining final checkpoint due to floating-point rounding at t_curr == tf
        if (saving_checkpoints && !was_stopped) {
            while (i_next < nteval) {
                evalPhysical(m_y_prev, nxeval, xeval, &yeval[i_next * nxeval * m_node_ode]);
                i_next++;
            }
        }

        if (show_pbar && prog < 100 && !was_stopped) {
            pbar.set_progress(100);
        }

        if (was_stopped) {
            res.interrupted = true;
        }
        if (!observer) {
            radau_dg_sim_sigint_received = 0;
            signal(SIGINT, SIG_DFL);
        }

        if (animation_thread) {
            animation_thread->join();
            delete animation_thread;
        }
        if (animation_file) {
            fclose(animation_file);
        }
        if (anim_buf) {
            free(anim_buf);
        }

        res.final_time = t_curr;
        res.wall_seconds = omp_get_wtime() - t_start;
        res.nnodes_final = m_slice.nnodes;
        return res;
    }
} // namespace TWIST
