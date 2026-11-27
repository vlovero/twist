#include "local/local_limit_cycle.h"
#include "GL/gl.h"
#include "cli/colors.h"
#include "continuation.h"
#include "krylov/periodic_krylov_schur.h"
#include "linalg.h"
#include "numpy_like.h"
#include "preprocess/lsoda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/core.h>
#include <limits>
#include <optional>
#include <signal.h>
#include <stdexcept>
#include <vector>

namespace TWIST::Local
{
    static volatile sig_atomic_t lc_sigint_received = 0;

    static void lc_sigint_handler(int)
    {
        lc_sigint_received = 1;
    }

    namespace
    {
        // Active instance pointer for the thin C function-pointer trampolines required by DEV::Matrix.
        const LimitCycleContinuer *g_active_lc_solver = nullptr;

        struct ScopedActiveLC
        {
            const LimitCycleContinuer *prev = nullptr;
            explicit ScopedActiveLC(const LimitCycleContinuer *cur)
            {
                prev = g_active_lc_solver;
                g_active_lc_solver = cur;
            }
            ~ScopedActiveLC()
            {
                g_active_lc_solver = prev;
            }
        };

        // Computes df/du scaled by period T = p_ext[np].
        void lc_fjac_trampoline(const RP(double) y, const RP(double) p_ext, RP(double) out_rowmajor)
        {
            const LimitCycleContinuer *ctx = g_active_lc_solver;
            const ptrdiff_t n = ctx->m_nsys;
            const double T = p_ext[ctx->m_np];
            ctx->m_sys->evalFjac(y, p_ext, out_rowmajor);
            for (ptrdiff_t i = 0; i < n * n; i++) {
                out_rowmajor[i] *= T;
            }
        }

        // Computes d(T*f)/dp_masked in row-major order [nsys x nparam].
        // pmask[c] == np selects T (so derivative is f(y, p)), otherwise pmask[c] selects ODE param (T * df/dp).
        void lc_pjac_trampoline(const RP(double) y, const RP(double) p_ext, const RP(int) pmask, const int nparam, RP(double) out_rowmajor)
        {
            const LimitCycleContinuer *ctx = g_active_lc_solver;
            const ptrdiff_t n = ctx->m_nsys;
            const ptrdiff_t np = ctx->m_np;
            const double T = p_ext[np];

            int ode_idx[2] = { -1, -1 };
            int ode_col[2] = { -1, -1 };
            int n_ode = 0;
            int T_col = -1;

            for (int c = 0; c < nparam; c++) {
                if (pmask[c] == (int)np) {
                    T_col = c;
                }
                else {
                    ode_idx[n_ode] = pmask[c];
                    ode_col[n_ode] = c;
                    n_ode++;
                }
            }

            if (n_ode == nparam) {
                ctx->m_sys->evalPjac(y, p_ext, ode_idx, n_ode, out_rowmajor);
                for (ptrdiff_t i = 0; i < n * nparam; i++) {
                    out_rowmajor[i] *= T;
                }
                return;
            }

            double tmp_f[n];
            double tmp_p[n * 2];
            if (T_col >= 0) {
                ctx->m_sys->evalFunc(y, p_ext, tmp_f);
            }
            if (n_ode > 0) {
                ctx->m_sys->evalPjac(y, p_ext, ode_idx, n_ode, tmp_p);
            }

            for (ptrdiff_t r = 0; r < n; r++) {
                if (T_col >= 0) {
                    out_rowmajor[r * nparam + T_col] = tmp_f[r];
                }
                for (int k = 0; k < n_ode; k++) {
                    out_rowmajor[r * nparam + ode_col[k]] = T * tmp_p[r * n_ode + k];
                }
            }
        }

        inline double safe_norminf(const double *x, const ptrdiff_t n)
        {
            double mx = 0.0;
            for (ptrdiff_t i = 0; i < n; i++) {
                const double v = std::abs(x[i]);
                if (!std::isfinite(v)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                if (v > mx) {
                    mx = v;
                }
            }
            return mx;
        }

        inline double point_rel_osc_amp(const LimitCyclePoint &pt)
        {
            if (pt.nsys <= 0 || pt.y_min == nullptr || pt.y_max == nullptr) {
                return 0.0;
            }
            double max_span = 0.0;
            double max_scale = 1.0;
            for (ptrdiff_t r = 0; r < pt.nsys; r++) {
                max_span = std::max(max_span, pt.y_max[r] - pt.y_min[r]);
                max_scale = std::max(max_scale, std::max(std::abs(pt.y_max[r]), std::abs(pt.y_min[r])));
            }
            return max_span / max_scale;
        }

        inline ptrdiff_t floquet_schur_work_size(const ptrdiff_t p, const ptrdiff_t n)
        {
            const ptrdiff_t a = 4 * p * n * n + 32 * n;
            const ptrdiff_t b = 32 * p * p + 64 * p;
            return ((a > b) ? a : b) + 1024;
        }

        // Brent's 1D root finder on scalar functor fn(s).
        template <typename Fn>
        double brent_root_1d(Fn &&fn, double a, double b, double fa, double fb, const double tol)
        {
            if (std::abs(fa) <= 1e-13) {
                return a;
            }
            if (std::abs(fb) <= 1e-13) {
                return b;
            }

            double c = a;
            double fc = fa;
            double d = b - a;
            double e = d;
            const double eps = std::numeric_limits<double>::epsilon();

            for (int iter = 0; iter < 50; iter++) {
                if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
                    c = a;
                    fc = fa;
                    d = b - a;
                    e = d;
                }
                if (std::abs(fc) < std::abs(fb)) {
                    a = b;
                    b = c;
                    c = a;
                    fa = fb;
                    fb = fc;
                    fc = fa;
                }
                const double tol1 = 2.0 * eps * std::abs(b) + 0.5 * tol;
                const double xm = 0.5 * (c - b);
                if (std::abs(xm) <= tol1 || std::abs(fb) <= 1e-12) {
                    return b;
                }
                if (std::abs(e) >= tol1 && std::abs(fa) > std::abs(fb)) {
                    const double s = fb / fa;
                    double p_step, q_step;
                    if (a == c) {
                        p_step = 2.0 * xm * s;
                        q_step = 1.0 - s;
                    }
                    else {
                        const double q1 = fa / fc;
                        const double r1 = fb / fc;
                        p_step = s * (2.0 * xm * q1 * (q1 - r1) - (b - a) * (r1 - 1.0));
                        q_step = (q1 - 1.0) * (r1 - 1.0) * (s - 1.0);
                    }
                    if (p_step > 0.0) {
                        q_step = -q_step;
                    }
                    p_step = std::abs(p_step);
                    const double min1 = 3.0 * xm * q_step - std::abs(tol1 * q_step);
                    const double min2 = std::abs(e * q_step);
                    if (2.0 * p_step < std::min(min1, min2)) {
                        e = d;
                        d = p_step / q_step;
                    }
                    else {
                        d = xm;
                        e = d;
                    }
                }
                else {
                    d = xm;
                    e = d;
                }
                a = b;
                fa = fb;
                b += (std::abs(d) > tol1) ? d : std::copysign(tol1, xm);
                fb = fn(b);
                if (!std::isfinite(fb)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
            }
            return std::isfinite(b) ? b : std::numeric_limits<double>::quiet_NaN();
        }
    } // namespace

    LimitCycleContinuer::~LimitCycleContinuer()
    {
        freeAll();
    }

    void LimitCycleContinuer::init(const LocalODESystem &sys, const int ncol)
    {
        freeAll();
        if (sys.m_nsys < 2) {
            throw std::runtime_error("Limit-cycle continuation requires at least a 2-dimensional ODE system");
        }
        m_sys = &sys;
        m_nsys = sys.m_nsys;
        m_np = sys.m_np;
        m_pindex = sys.m_pindex;
        m_nstages = std::max(1, std::min(16, ncol));

        m_pmask1[0] = (int)m_np;
        m_pmask2[0] = (int)m_np;
        m_pmask2[1] = m_pindex;

        m_p_ext = (double *)calloc((size_t)(m_np + 1), sizeof(double));
        if (sys.m_p_init != nullptr) {
            memcpy(m_p_ext, sys.m_p_init, (size_t)m_np * sizeof(double));
        }

        m_mu_real = (double *)calloc((size_t)m_nsys, sizeof(double));
        m_mu_imag = (double *)calloc((size_t)m_nsys, sizeof(double));
        m_floq_AR = (double *)calloc((size_t)(m_nsys * m_nsys), sizeof(double));
        m_floq_ipiv = (int *)calloc((size_t)m_nsys, sizeof(int));
        m_floq_select = (int *)calloc((size_t)m_nsys, sizeof(int));

        m_bc2.makePeriodic(m_nsys, 2);
        m_bc1.makePeriodic(m_nsys, 1);
        m_bc0.makePeriodic(m_nsys, 0);
    }

    void LimitCycleContinuer::freeGridBuffers()
    {
        free(m_t);
        free(m_h);
        free(m_curr);
        free(m_prev);
        free(m_trial);
        free(m_tangent);
        free(m_tang_old);
        free(m_ypold);
        free(m_yp_work);
        free(m_V);
        free(m_rhs);
        free(m_dx);
        free(m_phase_dir);
        free(m_floq_M);
        free(m_floq_Z);
        free(m_floq_M_ptrs);
        free(m_floq_Z_ptrs);
        free(m_adapt_F);
        free(m_adapt_v);

        m_t = nullptr;
        m_h = nullptr;
        m_curr = nullptr;
        m_prev = nullptr;
        m_trial = nullptr;
        m_tangent = nullptr;
        m_tang_old = nullptr;
        m_ypold = nullptr;
        m_yp_work = nullptr;
        m_V = nullptr;
        m_rhs = nullptr;
        m_dx = nullptr;
        m_phase_dir = nullptr;
        m_floq_M = nullptr;
        m_floq_Z = nullptr;
        m_floq_M_ptrs = nullptr;
        m_floq_Z_ptrs = nullptr;
        m_adapt_F = nullptr;
        m_adapt_v = nullptr;
        m_nnodes = 0;
        m_nblocks = 0;
        m_npts_y = 0;
    }

    void LimitCycleContinuer::freeAll()
    {
        freeGridBuffers();
        free(m_p_ext);
        free(m_mu_real);
        free(m_mu_imag);
        free(m_floq_AR);
        free(m_floq_schur_work);
        free(m_floq_ipiv);
        free(m_floq_select);

        m_p_ext = nullptr;
        m_mu_real = nullptr;
        m_mu_imag = nullptr;
        m_floq_AR = nullptr;
        m_floq_schur_work = nullptr;
        m_floq_schur_cap = 0;
        m_floq_ipiv = nullptr;
        m_floq_select = nullptr;
        m_sys = nullptr;
    }

    void LimitCycleContinuer::allocateGrid(const ptrdiff_t nnodes)
    {
        const ptrdiff_t valid_nodes = std::max((ptrdiff_t)3, nnodes);
        if (m_t != nullptr && m_nnodes == valid_nodes) {
            return;
        }
        freeGridBuffers();

        m_nnodes = valid_nodes;
        m_nblocks = m_nnodes - 1;
        m_npts_y = (m_nblocks * (m_nstages + 1) + 1) * m_nsys;
        const ptrdiff_t N2 = m_npts_y + 2;

        m_t = (double *)calloc((size_t)m_nnodes, sizeof(double));
        m_h = (double *)calloc((size_t)m_nblocks, sizeof(double));
        m_curr = (double *)calloc((size_t)N2, sizeof(double));
        m_prev = (double *)calloc((size_t)N2, sizeof(double));
        m_trial = (double *)calloc((size_t)N2, sizeof(double));
        m_tangent = (double *)calloc((size_t)N2, sizeof(double));
        m_tang_old = (double *)calloc((size_t)N2, sizeof(double));
        m_ypold = (double *)calloc((size_t)m_npts_y, sizeof(double));
        m_yp_work = (double *)calloc((size_t)m_npts_y, sizeof(double));
        m_V = (double *)calloc((size_t)(N2 * 2), sizeof(double));
        m_rhs = (double *)calloc((size_t)N2, sizeof(double));
        m_dx = (double *)calloc((size_t)N2, sizeof(double));
        m_phase_dir = (double *)calloc((size_t)m_npts_y, sizeof(double));

        const ptrdiff_t mm_sz = m_nblocks * m_nsys * m_nsys;
        m_floq_M = (double *)calloc((size_t)mm_sz, sizeof(double));
        m_floq_Z = (double *)calloc((size_t)mm_sz, sizeof(double));
        m_floq_M_ptrs = (double **)calloc((size_t)m_nblocks, sizeof(double *));
        m_floq_Z_ptrs = (double **)calloc((size_t)m_nblocks, sizeof(double *));
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            m_floq_M_ptrs[k] = &m_floq_M[k * m_nsys * m_nsys];
            m_floq_Z_ptrs[k] = &m_floq_Z[k * m_nsys * m_nsys];
        }

        const ptrdiff_t needed_schur = floquet_schur_work_size(m_nblocks, m_nsys);
        if (needed_schur > m_floq_schur_cap) {
            m_floq_schur_work = (double *)realloc(m_floq_schur_work, (size_t)needed_schur * sizeof(double));
            m_floq_schur_cap = needed_schur;
        }

        m_adapt_F = (double *)calloc((size_t)(m_nnodes + 2), sizeof(double));
        m_adapt_v = (double *)calloc((size_t)(m_nnodes + 2), sizeof(double));
    }

    double LimitCycleContinuer::l2DotY(const double *u, const double *v) const
    {
        const double *b_rk = std::get<2>(GL_methods[m_nstages]);
        const ptrdiff_t bsize = m_nsys * (m_nstages + 1);
        double acc = 0.0;

        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const double hk = m_h[k];
            const ptrdiff_t base = k * bsize;
            for (ptrdiff_t i = 0; i < m_nstages; i++) {
                const double w = hk * b_rk[i];
                const ptrdiff_t off = base + (i + 1) * m_nsys;
                for (ptrdiff_t r = 0; r < m_nsys; r++) {
                    acc += w * u[off + r] * v[off + r];
                }
            }
        }
        return acc;
    }

    double LimitCycleContinuer::l2NormY(const double *u) const
    {
        const double v = l2DotY(u, u);
        return v > 0.0 ? std::sqrt(v) : 0.0;
    }

    double LimitCycleContinuer::fullDot(const double *u, const double *v) const
    {
        return l2DotY(u, v) + u[m_npts_y] * v[m_npts_y] + u[m_npts_y + 1] * v[m_npts_y + 1];
    }

    double LimitCycleContinuer::fullNorm(const double *u) const
    {
        const double v = fullDot(u, u);
        return v > 0.0 ? std::sqrt(v) : 0.0;
    }

    void LimitCycleContinuer::normalizeFull(double *v) const
    {
        const double nrm = fullNorm(v);
        if (nrm > 0.0) {
            const double inv = 1.0 / nrm;
            for (ptrdiff_t i = 0; i < m_npts_y + 2; i++) {
                v[i] *= inv;
            }
        }
    }

    void LimitCycleContinuer::buildPhaseDir(const double *yp_ref)
    {
        const double nrm = l2NormY(yp_ref);
        if (nrm > 1e-14) {
            const double inv = 1.0 / nrm;
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                m_phase_dir[i] = yp_ref[i] * inv;
            }
        }
        else {
            memset(m_phase_dir, 0, (size_t)m_npts_y * sizeof(double));
        }
    }

    void LimitCycleContinuer::buildConstraintRow2(const double *row0_dir, const double *row1_y, const double row1_T, const double row1_alpha)
    {
        const double *b_rk = std::get<2>(GL_methods[m_nstages]);
        const ptrdiff_t bsize = m_nsys * (m_nstages + 1);
        const ptrdiff_t N2 = m_npts_y + 2;
        memset(m_V, 0, (size_t)(N2 * 2) * sizeof(double));

        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const double hk = m_h[k];
            const ptrdiff_t base = k * bsize;
            for (ptrdiff_t i = 0; i < m_nstages; i++) {
                const double w = hk * b_rk[i];
                const ptrdiff_t off = base + (i + 1) * m_nsys;
                for (ptrdiff_t r = 0; r < m_nsys; r++) {
                    const ptrdiff_t col = off + r;
                    m_V[col * 2 + 0] = (row0_dir != nullptr) ? (w * row0_dir[col]) : 0.0;
                    m_V[col * 2 + 1] = (row1_y != nullptr) ? (w * row1_y[col]) : 0.0;
                }
            }
        }
        m_V[m_npts_y * 2 + 0] = 0.0;
        m_V[(m_npts_y + 1) * 2 + 0] = 0.0;
        m_V[m_npts_y * 2 + 1] = row1_T;
        m_V[(m_npts_y + 1) * 2 + 1] = row1_alpha;
    }

    void LimitCycleContinuer::buildConstraintRow1(const double *row0_dir)
    {
        const double *b_rk = std::get<2>(GL_methods[m_nstages]);
        const ptrdiff_t bsize = m_nsys * (m_nstages + 1);
        const ptrdiff_t N1 = m_npts_y + 1;
        memset(m_V, 0, (size_t)N1 * sizeof(double));

        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const double hk = m_h[k];
            const ptrdiff_t base = k * bsize;
            for (ptrdiff_t i = 0; i < m_nstages; i++) {
                const double w = hk * b_rk[i];
                const ptrdiff_t off = base + (i + 1) * m_nsys;
                for (ptrdiff_t r = 0; r < m_nsys; r++) {
                    const ptrdiff_t col = off + r;
                    m_V[col] = (row0_dir != nullptr) ? (w * row0_dir[col]) : 0.0;
                }
            }
        }
        m_V[m_npts_y] = 0.0;
    }

    void LimitCycleContinuer::evalYPAll(const double *X, double *yp_out) const
    {
        const ptrdiff_t n_pts = m_nblocks * (m_nstages + 1) + 1;
        const double T = X[m_npts_y];
        double p_loc[m_np];
        memcpy(p_loc, m_p_ext, (size_t)m_np * sizeof(double));
        p_loc[m_pindex] = X[m_npts_y + 1];

        for (ptrdiff_t j = 0; j < n_pts; j++) {
            double *dst = &yp_out[j * m_nsys];
            m_sys->evalFunc(&X[j * m_nsys], p_loc, dst);
            for (ptrdiff_t r = 0; r < m_nsys; r++) {
                dst[r] *= T;
            }
        }
    }

    void LimitCycleContinuer::evalCollocationResidual(const double *X, double *res_out, double *yp_out) const
    {
        const double *A_rk = std::get<1>(GL_methods[m_nstages]);
        const double *b_rk = std::get<2>(GL_methods[m_nstages]);
        const ptrdiff_t m = m_nsys;
        const ptrdiff_t s = m_nstages;
        const ptrdiff_t bsize = m * (s + 1);
        const double T = X[m_npts_y];

        double p_loc[m_np];
        memcpy(p_loc, m_p_ext, (size_t)m_np * sizeof(double));
        p_loc[m_pindex] = X[m_npts_y + 1];

        // Evaluate T * f at every node and stage
        const ptrdiff_t n_pts = m_nblocks * (s + 1) + 1;
        for (ptrdiff_t idx = 0; idx < n_pts; idx++) {
            double *dst = &yp_out[idx * m];
            m_sys->evalFunc(&X[idx * m], p_loc, dst);
            for (ptrdiff_t r = 0; r < m; r++) {
                dst[r] *= T;
            }
        }

        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const double hk = m_h[k];
            const ptrdiff_t sk = k * bsize;
            const ptrdiff_t sk1 = (k + 1) * bsize;
            const double *yk = &X[sk];
            const double *yk1 = &X[sk1];
            double *Fk = &res_out[sk];

            for (ptrdiff_t l = 0; l < m; l++) {
                Fk[l] = yk[l] - yk1[l];
            }
            for (ptrdiff_t i = 0; i < s; i++) {
                const double *Sk_i = &yp_out[sk + (i + 1) * m];
                const double fac = hk * b_rk[i];
                for (ptrdiff_t l = 0; l < m; l++) {
                    Fk[l] += fac * Sk_i[l];
                }
            }

            for (ptrdiff_t i = 0; i < s; i++) {
                const ptrdiff_t off_i = sk + (i + 1) * m;
                const double *yk_i = &X[off_i];
                double *Hk_i = &res_out[off_i];
                for (ptrdiff_t l = 0; l < m; l++) {
                    Hk_i[l] = yk[l] - yk_i[l];
                }
                for (ptrdiff_t j = 0; j < s; j++) {
                    const double *Sk_j = &yp_out[sk + (j + 1) * m];
                    const double fac = hk * A_rk[i * s + j];
                    for (ptrdiff_t l = 0; l < m; l++) {
                        Hk_i[l] += fac * Sk_j[l];
                    }
                }
            }
        }

        // Periodic boundary condition y(0) - y(1) = 0 (matches makePeriodic: BC0=+I, BC1=-I)
        double *bc_res = &res_out[m_nblocks * bsize];
        const double *y0 = X;
        const double *yend = &X[m_nblocks * bsize];
        for (ptrdiff_t l = 0; l < m; l++) {
            bc_res[l] = y0[l] - yend[l];
        }
    }

    void LimitCycleContinuer::denseOutputAt(
        const double *tau,
        const ptrdiff_t ntau,
        const double *Y,
        const double *yp,
        const double *t_grid,
        const double *h_grid,
        const ptrdiff_t nnodes,
        const ptrdiff_t nstages,
        double *out) const
    {
        const double *P_rk = std::get<4>(GL_methods[nstages]);
        double q[16];
        double z[16];

        for (ptrdiff_t i = 0; i < ntau; i++) {
            double xi = std::fmod(tau[i], 1.0);
            if (xi < 0.0) {
                xi += 1.0;
            }
            // Wrap exact boundary 1.0 cleanly into final subinterval unless evaluating node 0
            ptrdiff_t idx;
            if (tau[i] >= 1.0 - 1e-15 && std::abs(tau[i] - 1.0) < 1e-12) {
                idx = nnodes - 2;
                xi = 1.0;
            }
            else {
                const ptrdiff_t pos = std::upper_bound(t_grid, t_grid + (nnodes - 1), xi) - t_grid;
                idx = std::max((ptrdiff_t)0, std::min(nnodes - 2, pos - 1));
            }

            const ptrdiff_t stride = m_nsys * (nstages + 1) * idx;
            const double hi = h_grid[idx];
            const double theta = (xi - t_grid[idx]) / hi;
            const double *K = yp + stride + m_nsys;

            double acc = 1.0;
            for (ptrdiff_t j = 0; j < nstages; j++) {
                acc *= theta;
                z[j] = acc;
            }
            memcpy(&out[i * m_nsys], &Y[stride], (size_t)m_nsys * sizeof(double));
            DEV::linalg::gemv<double>("T", (int)nstages, (int)nstages, 1.0, P_rk, (int)nstages, z, 1, 0.0, q, 1);
            DEV::linalg::gemv<double>("N", (int)m_nsys, (int)nstages, hi, K, (int)m_nsys, q, 1, 1.0, &out[i * m_nsys], 1);
        }
    }

    bool LimitCycleContinuer::computeTangent(const bool init_guess, const double *pref_dir)
    {
        ScopedActiveLC guard(this);
        const ptrdiff_t N2 = m_npts_y + 2;

        m_p_ext[m_np] = m_curr[m_npts_y];
        m_p_ext[m_pindex] = m_curr[m_npts_y + 1];

        buildPhaseDir(m_ypold);

        auto try_solve_with = [&](const double *d_y, const double d_T, const double d_a) -> bool {
            buildConstraintRow2(m_phase_dir, d_y, d_T, d_a);
            m_mat2.update(lc_fjac_trampoline, lc_pjac_trampoline, m_nnodes, m_nsys, m_nstages, 2, 1.0, m_h, m_curr, m_p_ext, m_pmask2, m_V, &m_bc2);
            m_mat2.factor();
            memset(m_rhs, 0, (size_t)N2 * sizeof(double));
            m_rhs[N2 - 1] = 1.0;
            m_mat2.solve(m_rhs, m_dx);

            const double nrm = fullNorm(m_dx);
            if (!std::isfinite(nrm) || nrm < 1e-14 || nrm > 1e8) {
                return false;
            }
            memcpy(m_tangent, m_dx, (size_t)N2 * sizeof(double));
            normalizeFull(m_tangent);
            return true;
        };

        bool ok = false;
        if (pref_dir != nullptr) {
            ok = try_solve_with(pref_dir, pref_dir[m_npts_y], pref_dir[m_npts_y + 1]);
            if (ok && fullDot(m_tangent, pref_dir) < 0.0) {
                for (ptrdiff_t i = 0; i < N2; i++) {
                    m_tangent[i] = -m_tangent[i];
                }
            }
        }
        else if (!init_guess && fullNorm(m_tangent) > 1e-12) {
            ok = try_solve_with(m_tangent, m_tangent[m_npts_y], m_tangent[m_npts_y + 1]);
            if (ok && fullDot(m_tangent, m_tang_old) < 0.0 && fullNorm(m_tang_old) > 1e-12) {
                for (ptrdiff_t i = 0; i < N2; i++) {
                    m_tangent[i] = -m_tangent[i];
                }
            }
        }
        else {
            ok = try_solve_with(nullptr, 0.0, 1.0);
            if (!ok) {
                ok = try_solve_with(nullptr, 1.0, 0.0);
            }
        }
        return ok;
    }

    bool LimitCycleContinuer::newtonSolveFixedAlpha(const double *Y_ref, const double *yp_ref, const double tol, const int max_iter)
    {
        ScopedActiveLC guard(this);
        const ptrdiff_t N1 = m_npts_y + 1;
        const double eff_tol = (tol > 0.0) ? tol : 1e-9;

        buildPhaseDir(yp_ref);
        memcpy(m_trial, m_curr, (size_t)(m_npts_y + 2) * sizeof(double));

        for (int iter = 0; iter < max_iter; iter++) {
            m_p_ext[m_np] = m_trial[m_npts_y];
            m_p_ext[m_pindex] = m_trial[m_npts_y + 1];

            evalCollocationResidual(m_trial, m_rhs, m_yp_work);

            // Phase row
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                m_dx[i] = m_trial[i] - Y_ref[i];
            }
            m_rhs[m_npts_y] = l2DotY(m_dx, m_phase_dir);

            const double res_inf = safe_norminf(m_rhs, N1);
            if (!std::isfinite(res_inf)) {
                return false;
            }
            if (res_inf < eff_tol && std::isfinite(safe_norminf(m_trial, N1)) && m_trial[m_npts_y] > 0.0) {
                memcpy(m_curr, m_trial, (size_t)(m_npts_y + 2) * sizeof(double));
                return true;
            }

            buildConstraintRow1(m_phase_dir);
            m_mat1.update(lc_fjac_trampoline, lc_pjac_trampoline, m_nnodes, m_nsys, m_nstages, 1, 1.0, m_h, m_trial, m_p_ext, m_pmask1, m_V, &m_bc1);
            m_mat1.factor();
            m_mat1.solve(m_rhs, m_dx);

            const double dx_inf = safe_norminf(m_dx, N1);
            if (!std::isfinite(dx_inf) || dx_inf > 1e6) {
                return false;
            }

            double step_scale = 1.0;
            while (step_scale >= 0.125 && (m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                step_scale *= 0.5;
            }
            if ((m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                return false;
            }

            for (ptrdiff_t i = 0; i < N1; i++) {
                m_trial[i] -= step_scale * m_dx[i];
            }
            if (step_scale * dx_inf < eff_tol && res_inf < 1e-5 && std::isfinite(safe_norminf(m_trial, N1))) {
                memcpy(m_curr, m_trial, (size_t)(m_npts_y + 2) * sizeof(double));
                return true;
            }
        }
        return false;
    }

    bool LimitCycleContinuer::newtonSolveAmpLock(const double *Y_center, const double *amp_dir, const double amp_target, const double *yp_ref, const double tol, const int max_iter)
    {
        ScopedActiveLC guard(this);
        const ptrdiff_t N2 = m_npts_y + 2;
        const double eff_tol = (tol > 0.0) ? tol : 1e-9;

        buildPhaseDir(yp_ref);
        memcpy(m_trial, m_curr, (size_t)N2 * sizeof(double));

        for (int iter = 0; iter < max_iter; iter++) {
            m_p_ext[m_np] = m_trial[m_npts_y];
            m_p_ext[m_pindex] = m_trial[m_npts_y + 1];

            evalCollocationResidual(m_trial, m_rhs, m_yp_work);

            // Row 0: phase condition; Row 1: amplitude lock <Y - Y_center, amp_dir> = amp_target
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                m_dx[i] = m_trial[i] - Y_center[i];
            }
            m_rhs[m_npts_y] = l2DotY(m_dx, m_phase_dir);
            m_rhs[m_npts_y + 1] = l2DotY(m_dx, amp_dir) - amp_target;

            const double res_inf = safe_norminf(m_rhs, N2);
            if (!std::isfinite(res_inf)) {
                return false;
            }
            if (res_inf < eff_tol && std::isfinite(safe_norminf(m_trial, N2)) && m_trial[m_npts_y] > 0.0) {
                memcpy(m_curr, m_trial, (size_t)N2 * sizeof(double));
                return true;
            }

            buildConstraintRow2(m_phase_dir, amp_dir, 0.0, 0.0);
            m_mat2.update(lc_fjac_trampoline, lc_pjac_trampoline, m_nnodes, m_nsys, m_nstages, 2, 1.0, m_h, m_trial, m_p_ext, m_pmask2, m_V, &m_bc2);
            m_mat2.factor();
            m_mat2.solve(m_rhs, m_dx);

            const double dx_inf = safe_norminf(m_dx, N2);
            if (!std::isfinite(dx_inf) || dx_inf > 1e6) {
                return false;
            }

            double step_scale = 1.0;
            while (step_scale >= 0.125 && (m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                step_scale *= 0.5;
            }
            if ((m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                return false;
            }

            for (ptrdiff_t i = 0; i < N2; i++) {
                m_trial[i] -= step_scale * m_dx[i];
            }
            if (step_scale * dx_inf < eff_tol && res_inf < 1e-5 && std::isfinite(safe_norminf(m_trial, N2))) {
                memcpy(m_curr, m_trial, (size_t)N2 * sizeof(double));
                return true;
            }
        }
        return false;
    }

    bool LimitCycleContinuer::newtonStepArclength(const double *base_X, const double *tang_dir, const double ds, const double tol, const int max_iter, int *out_niters)
    {
        ScopedActiveLC guard(this);
        const ptrdiff_t N2 = m_npts_y + 2;
        const double eff_tol = (tol > 0.0) ? tol : 1e-9;

        buildPhaseDir(m_ypold);
        for (ptrdiff_t i = 0; i < N2; i++) {
            m_trial[i] = base_X[i] + ds * tang_dir[i];
        }
        if (m_trial[m_npts_y] <= 1e-10) {
            return false;
        }

        double prev_res = std::numeric_limits<double>::infinity();
        for (int iter = 0; iter < max_iter; iter++) {
            m_p_ext[m_np] = m_trial[m_npts_y];
            m_p_ext[m_pindex] = m_trial[m_npts_y + 1];

            evalCollocationResidual(m_trial, m_rhs, m_yp_work);

            // Row 0: phase condition <Y - base_Y, phase_dir> = 0
            // Row 1: pseudo-arclength <X - base_X, tang_dir> - ds = 0
            for (ptrdiff_t i = 0; i < N2; i++) {
                m_dx[i] = m_trial[i] - base_X[i];
            }
            m_rhs[m_npts_y] = l2DotY(m_dx, m_phase_dir);
            m_rhs[m_npts_y + 1] = fullDot(m_dx, tang_dir) - ds;

            const double res_inf = safe_norminf(m_rhs, N2);
            if (!std::isfinite(res_inf)) {
                return false;
            }
            if (res_inf < eff_tol && std::isfinite(safe_norminf(m_trial, N2)) && m_trial[m_npts_y] > 0.0) {
                if (out_niters != nullptr) {
                    *out_niters = iter;
                }
                memcpy(m_curr, m_trial, (size_t)N2 * sizeof(double));
                return true;
            }

            // Bail early if clearly diverging
            if (iter > 4 && res_inf > 1e3 && res_inf > 10.0 * prev_res) {
                return false;
            }
            prev_res = res_inf;

            buildConstraintRow2(m_phase_dir, tang_dir, tang_dir[m_npts_y], tang_dir[m_npts_y + 1]);
            m_mat2.update(lc_fjac_trampoline, lc_pjac_trampoline, m_nnodes, m_nsys, m_nstages, 2, 1.0, m_h, m_trial, m_p_ext, m_pmask2, m_V, &m_bc2);
            m_mat2.factor();
            m_mat2.solve(m_rhs, m_dx);

            const double dx_inf = safe_norminf(m_dx, N2);
            if (!std::isfinite(dx_inf) || dx_inf > 1e6) {
                return false;
            }

            double step_scale = 1.0;
            while (step_scale >= 0.125 && (m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                step_scale *= 0.5;
            }
            if ((m_trial[m_npts_y] - step_scale * m_dx[m_npts_y]) <= 1e-9) {
                return false;
            }

            for (ptrdiff_t i = 0; i < N2; i++) {
                m_trial[i] -= step_scale * m_dx[i];
            }

            if (step_scale * dx_inf < eff_tol && res_inf < 1e-5 && std::isfinite(safe_norminf(m_trial, N2))) {
                if (out_niters != nullptr) {
                    *out_niters = iter + 1;
                }
                memcpy(m_curr, m_trial, (size_t)N2 * sizeof(double));
                return true;
            }
        }
        return false;
    }

    bool LimitCycleContinuer::adaptMesh(const LocalContinuationConfig &cfg, const bool force, const bool small_change)
    {
        if (!cfg.allow_adapt && !force) {
            return false;
        }
        const _method_t &method = GL_methods[m_nstages];
        const double *c_rk = std::get<3>(method);
        const double *P_rk = std::get<4>(method);
        const double leading_error_scale = std::get<5>(method)[0];
        const double fac = std::tgamma((double)(m_nstages + 2));
        const double err_exp = 1.0 / (double)(m_nstages + 1);
        const double eps = (cfg.geps > 0.0) ? cfg.geps : 1e-9;

        evalYPAll(m_curr, m_yp_work);

        m_adapt_F[0] = 0.0;
        double r_max = 0.0;
        double r_sum = 0.0;
        double *tmp = (double *)alloca((size_t)m_nsys * sizeof(double));
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const double *Sk = &m_yp_work[m_nsys * (m_nstages + 1) * k + m_nsys];
            DEV::linalg::gemv<double>("N", (int)m_nsys, (int)m_nstages, 1.0, Sk, (int)m_nsys, &P_rk[m_nstages - 1], (int)m_nstages, 0.0, tmp, 1);
            const double dnorm = ::norm2(tmp, (size_t)m_nsys);
            double vk = m_h[k] * fac * dnorm;
            vk = std::pow(std::max(vk, 1e-30), err_exp);
            m_adapt_v[k] = vk;
            m_adapt_F[k + 1] = m_adapt_F[k] + vk;

            const double rk = m_h[k] * std::pow((leading_error_scale / eps) * vk, err_exp);
            r_max = std::max(r_max, rk);
            r_sum += rk;
        }

        const double theta = m_adapt_F[m_nblocks];
        if (!std::isfinite(theta) || theta <= 1e-18) {
            return false;
        }
        for (ptrdiff_t i = 0; i <= m_nblocks; i++) {
            m_adapt_F[i] /= theta;
        }

        ptrdiff_t nnodes_opt = (ptrdiff_t)(theta * std::pow(leading_error_scale / eps, err_exp)) + 1;
        const ptrdiff_t r2_int = (ptrdiff_t)r_sum + 1;
        nnodes_opt = std::min(nnodes_opt, std::max(nnodes_opt, r2_int) / 2) + 1;
        nnodes_opt = (ptrdiff_t)std::ceil((double)nnodes_opt * 1.15);
        if (small_change) {
            nnodes_opt = std::min(nnodes_opt, (ptrdiff_t)(1.25 * (double)m_nnodes));
            nnodes_opt = std::max(nnodes_opt, (ptrdiff_t)(0.80 * (double)m_nnodes));
        }
        nnodes_opt = std::max((ptrdiff_t)cfg.min_nodes, nnodes_opt);
        nnodes_opt = std::min((ptrdiff_t)cfg.max_nodes, nnodes_opt);
        nnodes_opt = std::max((ptrdiff_t)3, nnodes_opt);

        const double mean_r = r_sum / (double)m_nblocks;
        const bool skew_high = (mean_r > 0.0) && (r_max / mean_r > 2.5);
        const bool node_change_sig = std::abs(nnodes_opt - m_nnodes) >= std::max((ptrdiff_t)2, m_nnodes / 6);
        if (!force && !skew_high && !node_change_sig && r_max < 2.0) {
            return false;
        }

        // Compute optimal grid nodes via inverse CDF interpolation
        double *t_opt = (double *)malloc((size_t)nnodes_opt * sizeof(double));
        double *h_opt = (double *)malloc((size_t)(nnodes_opt - 1) * sizeof(double));
        double *u_grid = (double *)malloc((size_t)nnodes_opt * sizeof(double));
        for (ptrdiff_t i = 0; i < nnodes_opt; i++) {
            u_grid[i] = (double)i / (double)(nnodes_opt - 1);
        }
        interp(t_opt, (size_t)nnodes_opt, u_grid, m_adapt_F, m_t, (size_t)m_nnodes, 1);
        t_opt[0] = 0.0;
        t_opt[nnodes_opt - 1] = 1.0;
        for (ptrdiff_t i = 0; i < nnodes_opt - 1; i++) {
            h_opt[i] = t_opt[i + 1] - t_opt[i];
            if (h_opt[i] <= 1e-12) {
                // Fallback to uniform blend if degenerate interval appears
                free(t_opt);
                free(h_opt);
                free(u_grid);
                return false;
            }
        }
        free(u_grid);

        const ptrdiff_t new_nblocks = nnodes_opt - 1;
        const ptrdiff_t new_npts = (new_nblocks * (m_nstages + 1) + 1);
        const ptrdiff_t new_npts_y = new_npts * m_nsys;
        const ptrdiff_t new_N2 = new_npts_y + 2;

        double *tau_old = (double *)malloc((size_t)(m_npts_y / m_nsys) * sizeof(double));
        double *tau_new = (double *)malloc((size_t)new_npts * sizeof(double));
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const ptrdiff_t base = k * (m_nstages + 1);
            tau_old[base] = m_t[k];
            for (ptrdiff_t s = 0; s < m_nstages; s++) {
                tau_old[base + 1 + s] = m_t[k] + c_rk[s] * m_h[k];
            }
        }
        tau_old[m_nblocks * (m_nstages + 1)] = 1.0;

        for (ptrdiff_t k = 0; k < new_nblocks; k++) {
            const ptrdiff_t base = k * (m_nstages + 1);
            tau_new[base] = t_opt[k];
            for (ptrdiff_t s = 0; s < m_nstages; s++) {
                tau_new[base + 1 + s] = t_opt[k] + c_rk[s] * h_opt[k];
            }
        }
        tau_new[new_nblocks * (m_nstages + 1)] = 1.0;

        // Dense GL interpolation for state vectors; piecewise linear interp for tangent
        double *curr_new = (double *)calloc((size_t)new_N2, sizeof(double));
        double *tang_new = (double *)calloc((size_t)new_N2, sizeof(double));
        double *tang_old_new = (double *)calloc((size_t)new_N2, sizeof(double));
        double *ypold_new = (double *)calloc((size_t)new_npts_y, sizeof(double));

        denseOutputAt(tau_new, new_npts, m_curr, m_yp_work, m_t, m_h, m_nnodes, m_nstages, curr_new);
        curr_new[new_npts_y] = m_curr[m_npts_y];
        curr_new[new_npts_y + 1] = m_curr[m_npts_y + 1];

        evalYPAll(m_prev, m_yp_work);
        double *prev_new = (double *)calloc((size_t)new_N2, sizeof(double));
        denseOutputAt(tau_new, new_npts, m_prev, m_ypold, m_t, m_h, m_nnodes, m_nstages, prev_new);
        prev_new[new_npts_y] = m_prev[m_npts_y];
        prev_new[new_npts_y + 1] = m_prev[m_npts_y + 1];

        interp(tang_new, (size_t)new_npts, tau_new, tau_old, m_tangent, (size_t)(m_npts_y / m_nsys), (size_t)m_nsys);
        tang_new[new_npts_y] = m_tangent[m_npts_y];
        tang_new[new_npts_y + 1] = m_tangent[m_npts_y + 1];

        interp(tang_old_new, (size_t)new_npts, tau_new, tau_old, m_tang_old, (size_t)(m_npts_y / m_nsys), (size_t)m_nsys);
        tang_old_new[new_npts_y] = m_tang_old[m_npts_y];
        tang_old_new[new_npts_y + 1] = m_tang_old[m_npts_y + 1];

        // Save backups in case polishing fails completely
        const ptrdiff_t old_nnodes = m_nnodes;
        const ptrdiff_t old_N2 = m_npts_y + 2;
        double *bak_t = (double *)malloc((size_t)old_nnodes * sizeof(double));
        double *bak_h = (double *)malloc((size_t)(old_nnodes - 1) * sizeof(double));
        double *bak_curr = (double *)malloc((size_t)old_N2 * sizeof(double));
        double *bak_prev = (double *)malloc((size_t)old_N2 * sizeof(double));
        double *bak_tang = (double *)malloc((size_t)old_N2 * sizeof(double));
        double *bak_tang_old = (double *)malloc((size_t)old_N2 * sizeof(double));
        double *bak_ypold = (double *)malloc((size_t)m_npts_y * sizeof(double));
        memcpy(bak_t, m_t, (size_t)old_nnodes * sizeof(double));
        memcpy(bak_h, m_h, (size_t)(old_nnodes - 1) * sizeof(double));
        memcpy(bak_curr, m_curr, (size_t)old_N2 * sizeof(double));
        memcpy(bak_prev, m_prev, (size_t)old_N2 * sizeof(double));
        memcpy(bak_tang, m_tangent, (size_t)old_N2 * sizeof(double));
        memcpy(bak_tang_old, m_tang_old, (size_t)old_N2 * sizeof(double));
        memcpy(bak_ypold, m_ypold, (size_t)m_npts_y * sizeof(double));

        // Switch to new grid
        allocateGrid(nnodes_opt);
        memcpy(m_t, t_opt, (size_t)nnodes_opt * sizeof(double));
        memcpy(m_h, h_opt, (size_t)new_nblocks * sizeof(double));
        memcpy(m_curr, curr_new, (size_t)new_N2 * sizeof(double));
        memcpy(m_prev, prev_new, (size_t)new_N2 * sizeof(double));
        memcpy(m_tangent, tang_new, (size_t)new_N2 * sizeof(double));
        memcpy(m_tang_old, tang_old_new, (size_t)new_N2 * sizeof(double));

        evalYPAll(m_curr, m_ypold);
        normalizeFull(m_tangent);
        normalizeFull(m_tang_old);

        free(t_opt);
        free(h_opt);
        free(tau_old);
        free(tau_new);
        free(curr_new);
        free(prev_new);
        free(tang_new);
        free(tang_old_new);
        free(ypold_new);

        // Polish solution on the new mesh.
        // Try fixed-alpha (nparam = 1) first; if near an LPC fold, fall back to orthogonal hyperplane (ds = 0, nparam = 2).
        bool polished = newtonSolveFixedAlpha(m_curr, m_ypold, cfg.newton_tol, cfg.max_newton_iter);
        if (!polished) {
            memcpy(m_trial, m_curr, (size_t)new_N2 * sizeof(double));
            polished = newtonStepArclength(m_trial, m_tangent, 0.0, cfg.newton_tol, cfg.max_newton_iter);
        }

        if (!polished) {
            // Roll back gracefully to old mesh
            allocateGrid(old_nnodes);
            memcpy(m_t, bak_t, (size_t)old_nnodes * sizeof(double));
            memcpy(m_h, bak_h, (size_t)(old_nnodes - 1) * sizeof(double));
            memcpy(m_curr, bak_curr, (size_t)old_N2 * sizeof(double));
            memcpy(m_prev, bak_prev, (size_t)old_N2 * sizeof(double));
            memcpy(m_tangent, bak_tang, (size_t)old_N2 * sizeof(double));
            memcpy(m_tang_old, bak_tang_old, (size_t)old_N2 * sizeof(double));
            memcpy(m_ypold, bak_ypold, (size_t)m_npts_y * sizeof(double));

            free(bak_t);
            free(bak_h);
            free(bak_curr);
            free(bak_prev);
            free(bak_tang);
            free(bak_tang_old);
            free(bak_ypold);
            return false;
        }

        evalYPAll(m_curr, m_ypold);
        computeTangent(false, m_tangent);
        memcpy(m_prev, m_curr, (size_t)new_N2 * sizeof(double));
        memcpy(m_tang_old, m_tangent, (size_t)new_N2 * sizeof(double));

        free(bak_t);
        free(bak_h);
        free(bak_curr);
        free(bak_prev);
        free(bak_tang);
        free(bak_tang_old);
        free(bak_ypold);
        return true;
    }

    bool LimitCycleContinuer::computeFloquet(double *out_trivial_err, int *out_n_unstable, int *out_n_unstable_complex)
    {
        ScopedActiveLC guard(this);
        const ptrdiff_t m = m_nsys;
        const ptrdiff_t p = m_nblocks;

        m_p_ext[m_np] = m_curr[m_npts_y];
        m_p_ext[m_pindex] = m_curr[m_npts_y + 1];

        m_mat0.update(lc_fjac_trampoline, nullptr, m_nnodes, m, m_nstages, 0, 1.0, m_h, m_curr, m_p_ext, nullptr, nullptr, &m_bc0);
        m_mat0.factor();

        for (ptrdiff_t k = 0; k < p; k++) {
            const auto &part = m_mat0.m_partitions[k];
            const ptrdiff_t ldA = part.ldA();
            const double *AL = part.ALs();
            const double *AR = part.ARs();
            double *Mk = m_floq_M_ptrs[k];

            for (ptrdiff_t col = 0; col < m; col++) {
                for (ptrdiff_t row = 0; row < m; row++) {
                    m_floq_AR[col * m + row] = AR[col * ldA + row];
                    Mk[col * m + row] = -AL[col * ldA + row];
                }
            }

            int info = 0;
            ::dgetrf((int)m, (int)m, m_floq_AR, (int)m, m_floq_ipiv, &info);
            if (info != 0) {
                return false;
            }
            ::dgetrs("N", (int)m, (int)m, m_floq_AR, (int)m, m_floq_ipiv, Mk, (int)m, &info);
            if (info != 0) {
                return false;
            }
        }

        Krylov::periodic_real_schur((size_t)p, (size_t)m, m_floq_M_ptrs, m_floq_Z_ptrs, m_mu_real, m_mu_imag, m_floq_schur_work);

        // Identify the single trivial Floquet multiplier closest to +1 + 0i
        ptrdiff_t triv_idx = 0;
        double min_dist = std::numeric_limits<double>::infinity();
        for (ptrdiff_t j = 0; j < m; j++) {
            const double d = std::hypot(m_mu_real[j] - 1.0, m_mu_imag[j]);
            if (d < min_dist) {
                min_dist = d;
                triv_idx = j;
            }
        }

        int n_unst = 0;
        int n_unst_cx = 0;
        for (ptrdiff_t j = 0; j < m; j++) {
            if (j == triv_idx) {
                continue;
            }
            const double mod = std::hypot(m_mu_real[j], m_mu_imag[j]);
            if (mod > 1.0) {
                n_unst++;
                if (std::abs(m_mu_imag[j]) > 1e-8) {
                    n_unst_cx++;
                }
            }
        }

        m_trivial_err = min_dist;
        m_n_unstable = n_unst;
        m_n_unstable_complex = n_unst_cx;
        m_has_floquet = true;
        evaluateTestFunctions();

        if (out_trivial_err != nullptr) {
            *out_trivial_err = m_trivial_err;
        }
        if (out_n_unstable != nullptr) {
            *out_n_unstable = m_n_unstable;
        }
        if (out_n_unstable_complex != nullptr) {
            *out_n_unstable_complex = m_n_unstable_complex;
        }
        return true;
    }

    void LimitCycleContinuer::evaluateTestFunctions()
    {
        if (!m_has_floquet) {
            m_psi_pd = 1.0;
            m_psi_ns = 1.0;
            return;
        }

        // Exclude single trivial multiplier closest to +1
        ptrdiff_t triv_idx = 0;
        double min_dist = std::numeric_limits<double>::infinity();
        for (ptrdiff_t j = 0; j < m_nsys; j++) {
            const double d = std::hypot(m_mu_real[j] - 1.0, m_mu_imag[j]);
            if (d < min_dist) {
                min_dist = d;
                triv_idx = j;
            }
        }

        // Normalized PD test function: flips sign iff a real non-trivial multiplier crosses -1.
        // Complex conjugate pairs contribute positive factors ((1+a)^2 + b^2)/max(1, |mu|)^2 > 0.
        double psi_pd = 1.0;
        for (ptrdiff_t j = 0; j < m_nsys; j++) {
            if (j == triv_idx) {
                continue;
            }
            if (m_mu_imag[j] > 1e-10) {
                const double mod = std::max(1.0, std::hypot(m_mu_real[j], m_mu_imag[j]));
                const double d2 = (1.0 + m_mu_real[j]) * (1.0 + m_mu_real[j]) + m_mu_imag[j] * m_mu_imag[j];
                psi_pd *= (d2 / (mod * mod));
            }
            else if (m_mu_imag[j] < -1e-10) {
                continue;
            }
            else {
                const double denom = std::max(1.0, std::abs(m_mu_real[j]));
                psi_pd *= (1.0 + m_mu_real[j]) / denom;
            }
        }

        // Normalized NS test function over complex conjugate pairs (mu_imag > 1e-8)
        double psi_ns = 1.0;
        bool has_complex = false;
        for (ptrdiff_t j = 0; j < m_nsys; j++) {
            if (j == triv_idx) {
                continue;
            }
            if (m_mu_imag[j] > 1e-8) {
                has_complex = true;
                const double mod = std::hypot(m_mu_real[j], m_mu_imag[j]);
                psi_ns *= (mod - 1.0) / std::max(1.0, mod);
            }
        }

        m_psi_pd = psi_pd;
        m_psi_ns = has_complex ? psi_ns : 1.0;
    }

    bool LimitCycleContinuer::extractPDEigenfunction(double *out_phi_pd)
    {
        if (!computeFloquet()) {
            return false;
        }

        ptrdiff_t pd_idx = -1;
        double min_pd_dist = std::numeric_limits<double>::infinity();
        for (ptrdiff_t j = 0; j < m_nsys; j++) {
            const double d = std::hypot(m_mu_real[j] + 1.0, m_mu_imag[j]);
            if (d < min_pd_dist) {
                min_pd_dist = d;
                pd_idx = j;
            }
        }
        if (pd_idx < 0 || min_pd_dist > 0.25) {
            return false;
        }

        memset(m_floq_select, 0, (size_t)m_nsys * sizeof(int));
        m_floq_select[pd_idx] = 1;
        const size_t k_sel = Krylov::periodic_schur_reorder(
            (size_t)m_nblocks,
            (size_t)m_nsys,
            m_floq_M_ptrs,
            m_floq_Z_ptrs,
            m_floq_select,
            m_mu_real,
            m_mu_imag,
            m_floq_schur_work
        );
        if (k_sel == 0) {
            return false;
        }

        const ptrdiff_t m = m_nsys;
        const ptrdiff_t bsize = m * (m_nstages + 1);
        memset(out_phi_pd, 0, (size_t)m_npts_y * sizeof(double));
        memset(m_rhs, 0, (size_t)m_npts_y * sizeof(double));

        // Node states along [0, 1]: M_new[k](0, 0) maps Z[k](:, 0) -> Z[k+1](:, 0)
        // Guard cumulative factor against underflow/overflow by normalizing periodically or rescaling at end.
        double scale = 1.0;
        for (ptrdiff_t r = 0; r < m; r++) {
            out_phi_pd[r] = m_floq_Z_ptrs[0][r];
        }
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            scale *= m_floq_M_ptrs[k][0];
            if (k + 1 < m_nblocks) {
                for (ptrdiff_t r = 0; r < m; r++) {
                    out_phi_pd[(k + 1) * bsize + r] = scale * m_floq_Z_ptrs[k + 1][r];
                }
            }
            else {
                // At tau = 1, phi(1) = -phi(0) for anti-periodic Floquet mode
                for (ptrdiff_t r = 0; r < m; r++) {
                    out_phi_pd[m_nblocks * bsize + r] = scale * m_floq_Z_ptrs[0][r];
                }
            }
        }

        // Backsubstitute interior collocation stages on every subinterval with homogeneous RHS = 0
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            m_mat0.m_partitions[k].backsubstitute(out_phi_pd, m_rhs, m_npts_y, k);
        }

        const double nrm = l2NormY(out_phi_pd);
        if (!std::isfinite(nrm) || nrm <= 1e-14) {
            return false;
        }
        const double inv = 1.0 / nrm;
        for (ptrdiff_t i = 0; i < m_npts_y; i++) {
            out_phi_pd[i] *= inv;
        }
        return true;
    }

    bool LimitCycleContinuer::stepAtFixedArclength(const LimitCyclePoint &base_pt, const double ds_target, const double tol, const int max_iter)
    {
        if (base_pt.nnodes != m_nnodes || base_pt.nstages != m_nstages) {
            return false;
        }
        const ptrdiff_t N2 = m_npts_y + 2;
        memcpy(m_t, base_pt.t, (size_t)m_nnodes * sizeof(double));
        memcpy(m_h, base_pt.h, (size_t)m_nblocks * sizeof(double));
        memcpy(m_prev, base_pt.state_curr, (size_t)m_npts_y * sizeof(double));
        m_prev[m_npts_y] = base_pt.T;
        m_prev[m_npts_y + 1] = base_pt.p[m_pindex];
        memcpy(m_ypold, base_pt.ypold, (size_t)m_npts_y * sizeof(double));
        memcpy(m_tangent, base_pt.tangent, (size_t)N2 * sizeof(double));
        memcpy(m_tang_old, base_pt.tangent, (size_t)N2 * sizeof(double));

        return newtonStepArclength(m_prev, base_pt.tangent, ds_target, tol, max_iter);
    }

    bool LimitCycleContinuer::locateBifurcationByBrent(
        const LimitCyclePoint &pt_a,
        const LimitCyclePoint &pt_b,
        const double ds_step,
        const int bif_kind,
        const LocalContinuationConfig &cfg,
        LimitCyclePoint &out_pt)
    {
        // bif_kind: 0 = LPC (tangent alpha component == 0), 1 = PD (psi_pd == 0), 2 = NS (psi_ns == 0)
        if (pt_a.nnodes != pt_b.nnodes || pt_a.nnodes != m_nnodes) {
            return false;
        }
        const ptrdiff_t N2 = m_npts_y + 2;
        const double brent_tol = std::max(1e-11, 1e-6 * std::abs(ds_step));
        const double n_tol = (cfg.newton_tol > 0.0) ? cfg.newton_tol : 1e-9;

        auto eval_test = [&](const double s_frac) -> double {
            const double ds_try = s_frac * ds_step;
            if (!stepAtFixedArclength(pt_a, ds_try, n_tol, cfg.max_newton_iter)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            evalYPAll(m_curr, m_yp_work);
            memcpy(m_ypold, m_yp_work, (size_t)m_npts_y * sizeof(double));
            if (bif_kind == 0) {
                if (!computeTangent(false, pt_a.tangent) || !std::isfinite(m_tangent[m_npts_y + 1])) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                return m_tangent[m_npts_y + 1];
            }
            if (!computeFloquet()) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return (bif_kind == 1) ? m_psi_pd : m_psi_ns;
        };

        double fa = 0.0;
        double fb = 0.0;
        if (bif_kind == 0) {
            fa = pt_a.tangent[N2 - 1];
            fb = pt_b.tangent[N2 - 1];
        }
        else {
            fa = eval_test(0.0);
            fb = eval_test(1.0);
        }

        if (!std::isfinite(fa) || !std::isfinite(fb) || fa * fb > 0.0) {
            return false;
        }

        const double s_star = brent_root_1d(eval_test, 0.0, 1.0, fa, fb, brent_tol);
        if (!std::isfinite(s_star)) {
            return false;
        }

        if (!stepAtFixedArclength(pt_a, s_star * ds_step, n_tol, cfg.max_newton_iter)) {
            return false;
        }
        evalYPAll(m_curr, m_ypold);
        if (!computeTangent(false, pt_a.tangent)) {
            return false;
        }
        computeFloquet();

        LocalBifType st = LocalBifType::regular;
        bool need_pd_mode = false;
        if (bif_kind == 0) {
            st = LocalBifType::foldPeriodic;
        }
        else if (bif_kind == 1) {
            st = LocalBifType::periodDoubling;
            need_pd_mode = true;
        }
        else {
            st = LocalBifType::neimarkSacker;
        }

        exportPoint(out_pt, st, need_pd_mode);
        if (!std::isfinite(out_pt.T) || !std::isfinite(out_pt.p[m_pindex]) || out_pt.T <= 0.0) {
            return false;
        }
        return true;
    }

    bool LimitCycleContinuer::initFromHopf(const EquilibriumPoint &hb_pt, const LocalContinuationConfig &cfg)
    {
        if (hb_pt.omega <= 1e-12) {
            return false;
        }

        const _method_t &method = GL_methods[m_nstages];
        const double *c_rk = std::get<3>(method);

        allocateGrid(std::max(15, cfg.nnodes));
        for (ptrdiff_t i = 0; i < m_nnodes; i++) {
            m_t[i] = (double)i / (double)m_nblocks;
        }
        for (ptrdiff_t i = 0; i < m_nblocks; i++) {
            m_h[i] = m_t[i + 1] - m_t[i];
        }

        memcpy(m_p_ext, hb_pt.p, (size_t)m_np * sizeof(double));
        const double alpha0 = hb_pt.p[m_pindex];
        const double T0 = (2.0 * M_PI) / hb_pt.omega;

        // Extract normalized complex eigenvector q = qr + i * qi such that f_u q = i * omega * q
        double qr[m_nsys];
        double qi[m_nsys];
        if (hb_pt.has_hopf_info && hb_pt.q_real != nullptr && hb_pt.q_imag != nullptr) {
            memcpy(qr, hb_pt.q_real, (size_t)m_nsys * sizeof(double));
            memcpy(qi, hb_pt.q_imag, (size_t)m_nsys * sizeof(double));
        }
        else {
            double J[m_nsys * m_nsys];
            double wr[m_nsys];
            double wi[m_nsys];
            double vr[m_nsys * m_nsys];
            double vl[m_nsys];
            double work[8 * m_nsys];
            m_sys->evalFjac(hb_pt.y, hb_pt.p, J);
            ::dlatrn(m_nsys, J, m_nsys);
            int info = 0;
            ::dgeev("N", "V", (int)m_nsys, J, (int)m_nsys, wr, wi, vl, 1, vr, (int)m_nsys, work, (int)(8 * m_nsys), &info);
            if (info != 0) {
                return false;
            }
            ptrdiff_t best = 0;
            double best_err = std::numeric_limits<double>::infinity();
            for (ptrdiff_t j = 0; j < m_nsys; j++) {
                const double err = std::abs(wr[j]) + std::abs(wi[j] - hb_pt.omega);
                if (err < best_err) {
                    best_err = err;
                    best = j;
                }
            }
            for (ptrdiff_t r = 0; r < m_nsys; r++) {
                qr[r] = vr[best * m_nsys + r];
                qi[r] = (best + 1 < m_nsys && wi[best] > 0.0) ? vr[(best + 1) * m_nsys + r] : 0.0;
            }
        }

        double qnrm = 0.0;
        for (ptrdiff_t r = 0; r < m_nsys; r++) {
            qnrm += qr[r] * qr[r] + qi[r] * qi[r];
        }
        qnrm = std::sqrt(qnrm);
        if (qnrm <= 1e-14) {
            return false;
        }
        for (ptrdiff_t r = 0; r < m_nsys; r++) {
            qr[r] /= qnrm;
            qi[r] /= qnrm;
        }

        double *Y_center = (double *)malloc((size_t)m_npts_y * sizeof(double));
        double *amp_dir = (double *)malloc((size_t)m_npts_y * sizeof(double));
        double *phase_ref = (double *)malloc((size_t)m_npts_y * sizeof(double));

        auto fill_tau = [&](const ptrdiff_t slot, const double tau) {
            const double c = std::cos(2.0 * M_PI * tau);
            const double s = std::sin(2.0 * M_PI * tau);
            for (ptrdiff_t r = 0; r < m_nsys; r++) {
                Y_center[slot * m_nsys + r] = hb_pt.y[r];
                amp_dir[slot * m_nsys + r] = qr[r] * c - qi[r] * s;
                phase_ref[slot * m_nsys + r] = -qr[r] * s - qi[r] * c;
            }
        };

        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const ptrdiff_t base = k * (m_nstages + 1);
            fill_tau(base, m_t[k]);
            for (ptrdiff_t j = 0; j < m_nstages; j++) {
                fill_tau(base + 1 + j, m_t[k] + c_rk[j] * m_h[k]);
            }
        }
        fill_tau(m_nblocks * (m_nstages + 1), 1.0);

        // Normalize amp_dir in L2
        const double amp_nrm0 = l2NormY(amp_dir);
        if (amp_nrm0 > 1e-14) {
            const double inv = 1.0 / amp_nrm0;
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                amp_dir[i] *= inv;
            }
        }

        const double scale_ref = std::max(1.0, ::norm2(hb_pt.y, (size_t)m_nsys));
        double amp = cfg.hopf_amp * scale_ref;
        bool ok = false;
        const ptrdiff_t N2 = m_npts_y + 2;

        for (int attempt = 0; attempt < 4; attempt++) {
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                m_curr[i] = Y_center[i] + amp * amp_dir[i];
            }
            m_curr[m_npts_y] = T0;
            m_curr[m_npts_y + 1] = alpha0;

            ok = newtonSolveAmpLock(Y_center, amp_dir, amp, phase_ref, cfg.newton_tol, cfg.max_newton_iter);
            if (ok) {
                break;
            }
            amp *= 0.5;
        }

        if (!ok) {
            free(Y_center);
            free(amp_dir);
            free(phase_ref);
            return false;
        }

        // Orient initial tangent strictly outward (increasing oscillation amplitude)
        evalYPAll(m_curr, m_ypold);
        double *pref_tang = (double *)calloc((size_t)N2, sizeof(double));
        for (ptrdiff_t i = 0; i < m_npts_y; i++) {
            pref_tang[i] = amp_dir[i];
        }
        ok = computeTangent(true, pref_tang);
        if (ok && l2DotY(m_tangent, amp_dir) < 0.0) {
            for (ptrdiff_t i = 0; i < N2; i++) {
                m_tangent[i] = -m_tangent[i];
            }
        }

        memcpy(m_prev, m_curr, (size_t)N2 * sizeof(double));
        memcpy(m_tang_old, m_tangent, (size_t)N2 * sizeof(double));

        free(pref_tang);
        free(Y_center);
        free(amp_dir);
        free(phase_ref);

        if (cfg.compute_floquet) {
            computeFloquet();
        }
        return ok;
    }

    bool LimitCycleContinuer::initFromPD(const LimitCyclePoint &pd_pt, const LocalContinuationConfig &cfg)
    {
        if (!pd_pt.has_pd_info || pd_pt.phi_pd == nullptr || pd_pt.nstages != m_nstages) {
            return false;
        }

        const ptrdiff_t nblk_old = pd_pt.nnodes - 1;
        const ptrdiff_t nblk_new = 2 * nblk_old;
        const ptrdiff_t nnodes_new = nblk_new + 1;

        allocateGrid(nnodes_new);
        for (ptrdiff_t k = 0; k < nblk_old; k++) {
            m_t[k] = 0.5 * pd_pt.t[k];
            m_t[nblk_old + k] = 0.5 + 0.5 * pd_pt.t[k];
        }
        m_t[nnodes_new - 1] = 1.0;
        for (ptrdiff_t k = 0; k < nblk_new; k++) {
            m_h[k] = m_t[k + 1] - m_t[k];
        }

        memcpy(m_p_ext, pd_pt.p, (size_t)m_np * sizeof(double));

        double *Y_dbl = (double *)malloc((size_t)m_npts_y * sizeof(double));
        double *phi_dbl = (double *)malloc((size_t)m_npts_y * sizeof(double));
        double *yp_dbl = (double *)malloc((size_t)m_npts_y * sizeof(double));

        const ptrdiff_t half_y = nblk_old * (m_nstages + 1) * m_nsys;
        // First half [0, 0.5]: Y_0(2*tau), +phi_pd(2*tau)
        memcpy(Y_dbl, pd_pt.state_curr, (size_t)half_y * sizeof(double));
        memcpy(phi_dbl, pd_pt.phi_pd, (size_t)half_y * sizeof(double));
        // Second half [0.5, 1.0]: Y_0(2*tau - 1), -phi_pd(2*tau - 1)
        memcpy(&Y_dbl[half_y], pd_pt.state_curr, (size_t)(half_y + m_nsys) * sizeof(double));
        for (ptrdiff_t i = 0; i < half_y + m_nsys; i++) {
            phi_dbl[half_y + i] = -pd_pt.phi_pd[i];
        }

        // Normalize phi_dbl in L2
        const double phi_nrm = l2NormY(phi_dbl);
        if (phi_nrm <= 1e-14) {
            free(Y_dbl);
            free(phi_dbl);
            free(yp_dbl);
            return false;
        }
        const double inv = 1.0 / phi_nrm;
        for (ptrdiff_t i = 0; i < m_npts_y; i++) {
            phi_dbl[i] *= inv;
        }

        const ptrdiff_t N2 = m_npts_y + 2;
        m_curr[m_npts_y] = 2.0 * pd_pt.T;
        m_curr[m_npts_y + 1] = pd_pt.p[m_pindex];
        memcpy(m_curr, Y_dbl, (size_t)m_npts_y * sizeof(double));
        evalYPAll(m_curr, yp_dbl);

        double eps_pd = std::max(cfg.hopf_amp, 2.0e-2 * std::max(1.0, pd_pt.norm_l2));
        bool ok = false;
        for (int attempt = 0; attempt < 4; attempt++) {
            for (ptrdiff_t i = 0; i < m_npts_y; i++) {
                m_curr[i] = Y_dbl[i] + eps_pd * phi_dbl[i];
            }
            m_curr[m_npts_y] = 2.0 * pd_pt.T;
            m_curr[m_npts_y + 1] = pd_pt.p[m_pindex];

            ok = newtonSolveAmpLock(Y_dbl, phi_dbl, eps_pd, yp_dbl, cfg.newton_tol, cfg.max_newton_iter);
            if (ok) {
                break;
            }
            eps_pd *= 0.5;
        }

        if (!ok) {
            free(Y_dbl);
            free(phi_dbl);
            free(yp_dbl);
            return false;
        }

        evalYPAll(m_curr, m_ypold);
        double *pref_tang = (double *)calloc((size_t)N2, sizeof(double));
        for (ptrdiff_t i = 0; i < m_npts_y; i++) {
            pref_tang[i] = phi_dbl[i];
        }
        ok = computeTangent(true, pref_tang);
        if (ok && l2DotY(m_tangent, phi_dbl) < 0.0) {
            for (ptrdiff_t i = 0; i < N2; i++) {
                m_tangent[i] = -m_tangent[i];
            }
        }

        memcpy(m_prev, m_curr, (size_t)N2 * sizeof(double));
        memcpy(m_tang_old, m_tangent, (size_t)N2 * sizeof(double));

        free(pref_tang);
        free(Y_dbl);
        free(phi_dbl);
        free(yp_dbl);

        if (cfg.allow_adapt && nnodes_new > (ptrdiff_t)cfg.max_nodes) {
            adaptMesh(cfg, true, false);
        }
        if (cfg.compute_floquet) {
            computeFloquet();
        }
        return ok;
    }

    bool LimitCycleContinuer::initFromLimitCyclePoint(const LimitCyclePoint &pt, const LocalContinuationConfig &cfg)
    {
        if (pt.nsys != m_nsys || pt.np != m_np || pt.nnodes < 3) {
            return false;
        }

        const _method_t &method = GL_methods[m_nstages];
        const double *c_rk = std::get<3>(method);
        memcpy(m_p_ext, pt.p, (size_t)m_np * sizeof(double));

        if (pt.nstages == m_nstages) {
            allocateGrid(pt.nnodes);
            memcpy(m_t, pt.t, (size_t)m_nnodes * sizeof(double));
            memcpy(m_h, pt.h, (size_t)m_nblocks * sizeof(double));
            memcpy(m_curr, pt.state_curr, (size_t)m_npts_y * sizeof(double));
            m_curr[m_npts_y] = pt.T;
            m_curr[m_npts_y + 1] = pt.p[m_pindex];
            evalYPAll(m_curr, m_ypold);

            if (pt.tangent != nullptr && fullNorm(pt.tangent) > 1e-12) {
                memcpy(m_tangent, pt.tangent, (size_t)(m_npts_y + 2) * sizeof(double));
                normalizeFull(m_tangent);
                computeTangent(false, m_tangent);
            }
            else {
                computeTangent(true, nullptr);
            }
        }
        else {
            // Resample from stored GL polynomial onto requested (nnodes, ncol)
            allocateGrid(pt.nnodes);
            memcpy(m_t, pt.t, (size_t)m_nnodes * sizeof(double));
            memcpy(m_h, pt.h, (size_t)m_nblocks * sizeof(double));

            const ptrdiff_t npts = m_npts_y / m_nsys;
            double *tau = (double *)malloc((size_t)npts * sizeof(double));
            for (ptrdiff_t k = 0; k < m_nblocks; k++) {
                const ptrdiff_t base = k * (m_nstages + 1);
                tau[base] = m_t[k];
                for (ptrdiff_t s = 0; s < m_nstages; s++) {
                    tau[base + 1 + s] = m_t[k] + c_rk[s] * m_h[k];
                }
            }
            tau[m_nblocks * (m_nstages + 1)] = 1.0;

            denseOutputAt(tau, npts, pt.state_curr, pt.ypold, pt.t, pt.h, pt.nnodes, pt.nstages, m_curr);
            free(tau);

            m_curr[m_npts_y] = pt.T;
            m_curr[m_npts_y + 1] = pt.p[m_pindex];
            evalYPAll(m_curr, m_ypold);
            if (!newtonSolveFixedAlpha(m_curr, m_ypold, cfg.newton_tol, cfg.max_newton_iter)) {
                return false;
            }
            evalYPAll(m_curr, m_ypold);
            computeTangent(true, nullptr);
        }

        memcpy(m_prev, m_curr, (size_t)(m_npts_y + 2) * sizeof(double));
        memcpy(m_tang_old, m_tangent, (size_t)(m_npts_y + 2) * sizeof(double));
        if (cfg.compute_floquet) {
            computeFloquet();
        }
        return true;
    }

    bool LimitCycleContinuer::initFromSimulation(const LocalContinuationConfig &cfg, const double sim_time, const double transient_time, const double *y0_override)
    {
        const double *y0_src = (y0_override != nullptr) ? y0_override : m_sys->m_y_init;
        if (y0_src == nullptr) {
            return false;
        }

        double p_loc[m_np];
        memcpy(p_loc, m_p_ext, (size_t)m_np * sizeof(double));

        auto f_lsoda = [&](double, double *z, double *dz, const void *) {
            m_sys->evalFunc(z, p_loc, dz);
        };

        double max_norms[m_nsys + 1];
        memset(max_norms, 0, sizeof(double) * (size_t)(m_nsys + 1));
        max_norms[0] = std::numeric_limits<double>::infinity();

        double y_work_start[m_nsys];
        memcpy(y_work_start, y0_src, (size_t)m_nsys * sizeof(double));

        // Phase 1: burn off initial transient
        if (transient_time > 0.0) {
            const size_t n_trans = 200;
            std::vector<double> t_trans = linspace(0.0, transient_time, n_trans);
            double *Y_trans = (double *)malloc(n_trans * (size_t)m_nsys * sizeof(double));
            const auto res1 = lsoda::integrate<double>(f_lsoda, y_work_start, t_trans.data(), Y_trans, 0.0, std::min(1.0, transient_time / 50.0), 0.0, 1e-8, 1e-8, (size_t)m_nsys, n_trans, max_norms, nullptr);
            if (res1.k > 0) {
                memcpy(y_work_start, &Y_trans[(res1.k - 1) * (size_t)m_nsys], (size_t)m_nsys * sizeof(double));
            }
            free(Y_trans);
        }

        // Phase 2: sample attractor finely over [0, sim_time]
        const size_t n_sim = 4000;
        std::vector<double> t_sim = linspace(0.0, sim_time, n_sim);
        double *Y_sim = (double *)malloc(n_sim * (size_t)m_nsys * sizeof(double));
        const auto res2 = lsoda::integrate<double>(f_lsoda, y_work_start, t_sim.data(), Y_sim, 0.0, std::min(0.5, sim_time / 200.0), 0.0, 1e-9, 1e-9, (size_t)m_nsys, n_sim, max_norms, nullptr);
        const size_t n_valid = std::min(n_sim, res2.k);
        if (n_valid < 40) {
            free(Y_sim);
            return false;
        }

        // Find state coordinate with largest oscillation amplitude over the second half
        const size_t i_start = n_valid / 3;
        ptrdiff_t ic = 0;
        double best_span = 0.0;
        double best_mid = 0.0;
        for (ptrdiff_t r = 0; r < m_nsys; r++) {
            double mn = Y_sim[i_start * (size_t)m_nsys + (size_t)r];
            double mx = mn;
            for (size_t i = i_start + 1; i < n_valid; i++) {
                const double v = Y_sim[i * (size_t)m_nsys + (size_t)r];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            const double span = mx - mn;
            if (span > best_span) {
                best_span = span;
                best_mid = 0.5 * (mx + mn);
                ic = r;
            }
        }

        if (best_span < 1e-7) {
            free(Y_sim);
            return false;
        }

        // Locate upward Poincare crossings of Y[:, ic] == best_mid
        std::vector<double> crossings;
        for (size_t i = 0; i + 1 < n_valid; i++) {
            const double y0 = Y_sim[i * (size_t)m_nsys + (size_t)ic] - best_mid;
            const double y1 = Y_sim[(i + 1) * (size_t)m_nsys + (size_t)ic] - best_mid;
            if (y0 < 0.0 && y1 >= 0.0) {
                const double frac = -y0 / std::max(1e-18, y1 - y0);
                crossings.push_back(t_sim[i] + frac * (t_sim[i + 1] - t_sim[i]));
            }
        }

        if (crossings.size() < 2) {
            free(Y_sim);
            return false;
        }

        const double t_a = crossings[crossings.size() - 2];
        const double t_b = crossings[crossings.size() - 1];
        const double T_est = t_b - t_a;
        if (T_est <= cfg.min_period || T_est >= cfg.max_period) {
            free(Y_sim);
            return false;
        }

        // Interpolate the extracted single cycle onto initial GL collocation mesh
        const _method_t &method = GL_methods[m_nstages];
        const double *c_rk = std::get<3>(method);
        allocateGrid(std::max(25, cfg.nnodes));
        for (ptrdiff_t i = 0; i < m_nnodes; i++) {
            m_t[i] = (double)i / (double)m_nblocks;
        }
        for (ptrdiff_t i = 0; i < m_nblocks; i++) {
            m_h[i] = m_t[i + 1] - m_t[i];
        }

        const ptrdiff_t npts = m_npts_y / m_nsys;
        double *t_query = (double *)malloc((size_t)npts * sizeof(double));
        for (ptrdiff_t k = 0; k < m_nblocks; k++) {
            const ptrdiff_t base = k * (m_nstages + 1);
            t_query[base] = t_a + T_est * m_t[k];
            for (ptrdiff_t s = 0; s < m_nstages; s++) {
                t_query[base + 1 + s] = t_a + T_est * (m_t[k] + c_rk[s] * m_h[k]);
            }
        }
        t_query[m_nblocks * (m_nstages + 1)] = t_b;

        interp(m_curr, (size_t)npts, t_query, t_sim.data(), Y_sim, n_valid, (size_t)m_nsys);
        free(t_query);
        free(Y_sim);

        m_curr[m_npts_y] = T_est;
        m_curr[m_npts_y + 1] = p_loc[m_pindex];

        evalYPAll(m_curr, m_ypold);
        if (!newtonSolveFixedAlpha(m_curr, m_ypold, cfg.newton_tol, std::max(cfg.max_newton_iter, 40))) {
            return false;
        }
        evalYPAll(m_curr, m_ypold);
        memcpy(m_prev, m_curr, (size_t)(m_npts_y + 2) * sizeof(double));

        if (!computeTangent(true, nullptr)) {
            return false;
        }
        memcpy(m_tang_old, m_tangent, (size_t)(m_npts_y + 2) * sizeof(double));

        if (cfg.allow_adapt) {
            adaptMesh(cfg, true, false);
        }
        if (cfg.compute_floquet) {
            computeFloquet();
        }
        return true;
    }

    void LimitCycleContinuer::exportPoint(LimitCyclePoint &out_pt, const LocalBifType stype, const bool with_pd_mode)
    {
        out_pt.allocate(m_nsys, m_np, m_nstages, m_nnodes, m_has_floquet ? m_nsys : 0, with_pd_mode);
        memcpy(out_pt.t, m_t, (size_t)m_nnodes * sizeof(double));
        memcpy(out_pt.h, m_h, (size_t)m_nblocks * sizeof(double));
        memcpy(out_pt.state_curr, m_curr, (size_t)m_npts_y * sizeof(double));
        evalYPAll(m_curr, m_yp_work);
        memcpy(out_pt.ypold, m_yp_work, (size_t)m_npts_y * sizeof(double));
        memcpy(out_pt.tangent, m_tangent, (size_t)(m_npts_y + 2) * sizeof(double));
        memcpy(out_pt.p, m_p_ext, (size_t)m_np * sizeof(double));
        out_pt.p[m_pindex] = m_curr[m_npts_y + 1];
        out_pt.T = m_curr[m_npts_y];
        out_pt.norm_l2 = l2NormY(m_curr);

        // Componentwise min/max over all collocation points & nodes
        for (ptrdiff_t r = 0; r < m_nsys; r++) {
            out_pt.y_min[r] = m_curr[r];
            out_pt.y_max[r] = m_curr[r];
        }
        const ptrdiff_t npts = m_npts_y / m_nsys;
        for (ptrdiff_t j = 1; j < npts; j++) {
            for (ptrdiff_t r = 0; r < m_nsys; r++) {
                const double v = m_curr[j * m_nsys + r];
                if (v < out_pt.y_min[r]) out_pt.y_min[r] = v;
                if (v > out_pt.y_max[r]) out_pt.y_max[r] = v;
            }
        }

        out_pt.trivial_err = m_trivial_err;
        out_pt.n_unstable = m_n_unstable;
        out_pt.stype = stype;

        if (m_has_floquet && out_pt.mu_real != nullptr && out_pt.mu_imag != nullptr) {
            memcpy(out_pt.mu_real, m_mu_real, (size_t)m_nsys * sizeof(double));
            memcpy(out_pt.mu_imag, m_mu_imag, (size_t)m_nsys * sizeof(double));
        }

        if (with_pd_mode && out_pt.phi_pd != nullptr) {
            if (!extractPDEigenfunction(out_pt.phi_pd)) {
                out_pt.has_pd_info = false;
            }
        }
    }

    void LimitCycleContinuer::continueBranch(
        const LocalContinuationConfig &cfg,
        LimitCycleBranch &out_branch,
        const bool allow_reverse,
        const bool show_progress)
    {
        out_branch.clear();
        out_branch.nstages = m_nstages;

        if (cfg.compute_floquet && !m_has_floquet) {
            computeFloquet();
        }
        m_prev_psi_pd = m_psi_pd;
        m_prev_psi_ns = m_psi_ns;

        LimitCyclePoint cur_pt;
        exportPoint(cur_pt, LocalBifType::regular, false);

        // Helper for tracing a single signed tangent direction from cur_pt
        auto trace_one_direction = [&](const LimitCyclePoint &seed_pt, const double ds_sign, LimitCycleBranch &branch_dst) {
            initFromLimitCyclePoint(seed_pt, cfg);
            for (ptrdiff_t i = 0; i < m_npts_y + 2; i++) {
                m_tangent[i] *= ds_sign;
                m_tang_old[i] = m_tangent[i];
            }
            if (cfg.compute_floquet) {
                computeFloquet();
            }
            m_prev_psi_pd = m_psi_pd;
            m_prev_psi_ns = m_psi_ns;

            LimitCyclePoint prev_pt;
            exportPoint(prev_pt, LocalBifType::regular, false);
            branch_dst.pushBack(prev_pt);

            double ds = std::abs(cfg.ds) > 0.0 ? std::abs(cfg.ds) : 0.05;
            ds = std::max(cfg.dsmin, std::min(cfg.dsmax, ds));
            int consecutive_fail = 0;

            std::optional<LocationBar> bar;
            if (show_progress && !cfg.verbose) {
                bar.emplace(cfg.parmin, cfg.parmax);
            }
            auto prev_sigint = signal(SIGINT, &lc_sigint_handler);
            lc_sigint_received = 0;

            for (int step_idx = 0; (step_idx < cfg.max_steps) && !lc_sigint_received; step_idx++) {
                // Safe fold boundary clamping using parameter tangent component
                const double alpha_prev = prev_pt.p[m_pindex];
                const double v_alpha = m_tangent[m_npts_y + 1];
                double ds_try = ds;
                bool hit_bound = false;

                const double alpha_pred = alpha_prev + ds_try * v_alpha;
                if (alpha_pred < cfg.parmin && v_alpha < -1e-12) {
                    ds_try = (cfg.parmin - alpha_prev) / v_alpha;
                    hit_bound = true;
                }
                else if (alpha_pred > cfg.parmax && v_alpha > 1e-12) {
                    ds_try = (cfg.parmax - alpha_prev) / v_alpha;
                    hit_bound = true;
                }

                // Period positivity clamping
                const double T_prev = prev_pt.T;
                const double v_T = m_tangent[m_npts_y];
                if (T_prev + ds_try * v_T < cfg.min_period && v_T < -1e-12) {
                    ds_try = std::min(ds_try, 0.5 * (T_prev - cfg.min_period) / (-v_T));
                }

                if (ds_try < cfg.dsmin) {
                    break;
                }

                int niters = 0;
                const ptrdiff_t N2 = m_npts_y + 2;
                memcpy(m_prev, prev_pt.state_curr, (size_t)m_npts_y * sizeof(double));
                m_prev[m_npts_y] = prev_pt.T;
                m_prev[m_npts_y + 1] = prev_pt.p[m_pindex];
                memcpy(m_ypold, prev_pt.ypold, (size_t)m_npts_y * sizeof(double));

                const bool ok = newtonStepArclength(m_prev, m_tangent, ds_try, cfg.newton_tol, cfg.max_newton_iter, &niters);
                if (!ok) {
                    consecutive_fail++;
                    ds *= 0.5;
                    if (ds < cfg.dsmin || consecutive_fail > 18) {
                        break;
                    }
                    continue;
                }
                consecutive_fail = 0;

                const double T_curr = m_curr[m_npts_y];
                const double alpha_curr = m_curr[m_npts_y + 1];
                if (!std::isfinite(T_curr) || !std::isfinite(alpha_curr)) {
                    consecutive_fail++;
                    ds *= 0.5;
                    if (ds < cfg.dsmin || consecutive_fail > 18) {
                        break;
                    }
                    continue;
                }
                if (T_curr > cfg.max_period || T_curr < cfg.min_period) {
                    if (show_progress) {
                        fmt::println("\n** breaking because period T = {:.4g} left bounds [{:.2g}, {:.2g}] **", T_curr, cfg.min_period, cfg.max_period);
                    }
                    break;
                }

                // Detect basin-jump / collapse onto equilibrium BEFORE overwriting m_tangent & m_ypold
                {
                    const ptrdiff_t npts = m_npts_y / m_nsys;
                    double max_span = 0.0;
                    double max_scale = 1.0;
                    for (ptrdiff_t r = 0; r < m_nsys; r++) {
                        double mn = m_curr[r];
                        double mx = mn;
                        for (ptrdiff_t j = 1; j < npts; j++) {
                            const double v = m_curr[j * m_nsys + r];
                            if (v < mn) mn = v;
                            if (v > mx) mx = v;
                        }
                        max_span = std::max(max_span, mx - mn);
                        max_scale = std::max(max_scale, std::max(std::abs(mn), std::abs(mx)));
                    }
                    const double curr_rel_amp = max_span / max_scale;
                    if (step_idx > 2 && curr_rel_amp < 1e-6) {
                        if (point_rel_osc_amp(prev_pt) > 0.02 && ds_try > std::max(cfg.dsmin * 10.0, 1e-3)) {
                            consecutive_fail++;
                            ds = 0.25 * ds_try;
                            if (ds < cfg.dsmin || consecutive_fail > 18) {
                                break;
                            }
                            continue;
                        }
                        if (show_progress) {
                            fmt::println("\n  " COLOR_GREEN "[LC -> HB]" COLOR_RESET " {} = {: .6e}  (T = {:.4f}, amplitude -> 0)",
                                m_sys->m_parameter_name, alpha_curr, T_curr);
                        }
                        break;
                    }
                }
                consecutive_fail = 0;

                evalYPAll(m_curr, m_ypold);
                memcpy(m_tang_old, m_tangent, (size_t)N2 * sizeof(double));
                if (!computeTangent(false, m_tang_old)) {
                    break;
                }

                const int prev_unst_cx = m_n_unstable_complex;
                if (cfg.compute_floquet) {
                    computeFloquet();
                }

                LimitCyclePoint next_pt;
                exportPoint(next_pt, LocalBifType::regular, false);

                // Detect & locate codim-1 limit-cycle bifurcations cleanly BEFORE adapting mesh (so prev & next share grid)
                const bool lpc_cross = (prev_pt.tangent[N2 - 1] * next_pt.tangent[N2 - 1] < 0.0);
                const bool pd_cross = cfg.compute_floquet && (m_prev_psi_pd * m_psi_pd <= 0.0) &&
                                      (std::abs(m_prev_psi_pd) > 1e-12 || std::abs(m_psi_pd) > 1e-12);
                const bool ns_cross = cfg.compute_floquet && (m_n_unstable_complex != prev_unst_cx) &&
                                      (m_prev_psi_ns * m_psi_ns <= 0.0) &&
                                      (m_psi_ns < 0.99 || m_prev_psi_ns < 0.99);

                auto try_insert_bif = [&](const int bif_kind, const double ds_actual) {
                    LimitCyclePoint bif_pt;
                    if (locateBifurcationByBrent(prev_pt, next_pt, ds_actual, bif_kind, cfg, bif_pt)) {
                        branch_dst.pushBack(bif_pt);
                        if (show_progress) {
                            fmt::println("\n  " COLOR_GREEN "[{}]" COLOR_RESET " {} = {: .6e}  (T = {:.5f}, triv = {:.2e})",
                                bif_type_short(bif_pt.stype), m_sys->m_parameter_name,
                                bif_pt.p[m_pindex], bif_pt.T, bif_pt.trivial_err);
                        }
                    }
                };

                if (lpc_cross) {
                    try_insert_bif(0, ds_try);
                }
                if (pd_cross) {
                    try_insert_bif(1, ds_try);
                }
                if (ns_cross) {
                    try_insert_bif(2, ds_try);
                }

                // Restore curr state after possible Brent probes, then commit next_pt
                if (lpc_cross || pd_cross || ns_cross) {
                    initFromLimitCyclePoint(next_pt, cfg);
                    if (cfg.compute_floquet) {
                        computeFloquet();
                    }
                }

                branch_dst.pushBack(next_pt);
                m_prev_psi_pd = m_psi_pd;
                m_prev_psi_ns = m_psi_ns;

                if (bar) {
                    bar->update(alpha_curr, fmt::format(" | {: .6e} | {:4d} | {:.3e} | T={:.3e} | unst={:d} |", alpha_curr, (int)m_nnodes, std::abs(ds), T_curr, m_n_unstable));
                }
                else if (show_progress && cfg.verbose) {
                    fmt::println("  step {:4d}: {}={: .6e}  T={: .6e}  N={:3d}  unst={:d}  triv={:.2e}",
                        (int)branch_dst.count - 1, m_sys->m_parameter_name, alpha_curr, T_curr, (int)m_nnodes, m_n_unstable, m_trivial_err);
                }

                // Check bounds
                if (hit_bound || alpha_curr <= cfg.parmin + 1e-12 || alpha_curr >= cfg.parmax - 1e-12) {
                    break;
                }

                // Step-size control based on Newton iterations
                if (niters <= 3) {
                    ds = std::min(cfg.dsmax, ds * 1.25);
                }
                else if (niters >= 8) {
                    ds = std::max(cfg.dsmin, ds * 0.7);
                }

                // Adaptive mesh refinement after step & bifurcation checks
                if (cfg.allow_adapt) {
                    if (adaptMesh(cfg, false, true)) {
                        if (cfg.compute_floquet) {
                            computeFloquet();
                        }
                        exportPoint(prev_pt, LocalBifType::regular, false);
                        m_prev_psi_pd = m_psi_pd;
                        m_prev_psi_ns = m_psi_ns;
                        continue;
                    }
                }

                prev_pt = std::move(next_pt);
            }

            if (show_progress) {
                puts("");
            }
            if (lc_sigint_received && show_progress) {
                fmt::println(COLOR_YELLOW "\n The limit-cycle continuation loop has been interrupted by ctrl+C" COLOR_RESET);
            }
            lc_sigint_received = 0;
            signal(SIGINT, prev_sigint);
        };

        if (!allow_reverse) {
            trace_one_direction(cur_pt, 1.0, out_branch);
            return;
        }

        LimitCycleBranch b_back, b_fwd;
        trace_one_direction(cur_pt, -1.0, b_back);
        b_back.reverseInPlace();
        trace_one_direction(cur_pt, +1.0, b_fwd);

        out_branch.appendBranch(b_back, false);
        out_branch.appendBranch(b_fwd, true);
    }
} // namespace TWIST::Local
