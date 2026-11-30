#include "local/local_equilibrium.h"
#include "cli/colors.h"
#include "continuation.h"
#include "fmt/core.h"
#include "linalg.h"
#include "shared.h"
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

extern "C" {
    void zgesv_(const int *n, const int *nrhs, std::complex<double> *a, const int *lda, int *ipiv, std::complex<double> *b, const int *ldb, int *info);
}

namespace TWIST::Local
{
    static volatile sig_atomic_t eq_sigint_received = 0;

    static void eq_sigint_handler(int)
    {
        eq_sigint_received = 1;
    }

    static double dot_vec(const ptrdiff_t n, const double *__restrict a, const double *__restrict b)
    {
        double acc = 0.0;
        for (ptrdiff_t i = 0; i < n; i++) {
            acc += a[i] * b[i];
        }
        return acc;
    }

    static double norm2_vec(const ptrdiff_t n, const double *__restrict a)
    {
        return std::sqrt(dot_vec(n, a, a));
    }

    static int lu_det_sign(const ptrdiff_t n, const double *M, const int *ipiv)
    {
        int sgn = 1;
        for (ptrdiff_t i = 0; i < n; i++) {
            if (ipiv[i] != (int)(i + 1)) {
                sgn = -sgn;
            }
            const double d = M[i * n + i];
            if (d < 0.0) {
                sgn = -sgn;
            }
            else if (d == 0.0) {
                return 0;
            }
        }
        return sgn;
    }

    EquilibriumContinuer::~EquilibriumContinuer()
    {
        freeBuffers();
    }

    void EquilibriumContinuer::freeBuffers()
    {
        if (m_curr) {
            free(m_curr);
            m_curr = nullptr;
        }
        if (m_ipiv) {
            free(m_ipiv);
            m_ipiv = nullptr;
        }
        m_prev = nullptr;
        m_trial = nullptr;
        m_tangent = nullptr;
        m_tang_old = nullptr;
        m_p = nullptr;
        m_wr = nullptr;
        m_wi = nullptr;
        m_vl = nullptr;
        m_vr = nullptr;
        m_work = nullptr;
        m_work_size = 0;
        m_nsys = 0;
        m_np = 0;
        m_sys = nullptr;
    }

    void EquilibriumContinuer::init(const LocalODESystem &sys)
    {
        freeBuffers();
        m_sys = &sys;
        m_nsys = sys.m_nsys;
        m_np = sys.m_np;
        m_pindex = sys.m_pindex;
        m_pmask[0] = m_pindex;

        const int m = (int)m_nsys;
        const int n_aug = m + 1;
        const int n_h = 3 * m + 2;
        int info = 0;
        double q_dgeev = 0.0;
        double q_dgesdd = 0.0;

        dgeev("V", "V", m, nullptr, m, nullptr, nullptr, nullptr, m, nullptr, m, &q_dgeev, -1, &info);
        dgesdd("A", m, n_aug, nullptr, m, nullptr, nullptr, m, nullptr, n_aug, &q_dgesdd, -1, nullptr, &info);
        m_dgeev_lwork = std::max<ptrdiff_t>((ptrdiff_t)q_dgeev, 4 * m);
        m_dgesdd_lwork = std::max<ptrdiff_t>((ptrdiff_t)q_dgesdd, 8 * n_aug);

        // Compute generous flat scratch size for all operations (Newton, SVD, dgeev, refine, lyapunov)
        const ptrdiff_t n_state_slots = 5 * (ptrdiff_t)n_aug + m_np + 2 * m + 2 * m * m;
        const ptrdiff_t scratch_needed = std::max<ptrdiff_t>({ (ptrdiff_t)n_h * (ptrdiff_t)n_h + 6 * (ptrdiff_t)n_h + 4 * m * m + 16 * m, m * m + m_dgeev_lwork, m * n_aug + m + m * m + n_aug * n_aug + m_dgesdd_lwork, 10 * m * m + 36 * m });
        m_work_size = scratch_needed;

        m_curr = (double *)calloc((size_t)(n_state_slots + m_work_size), sizeof(double));
        m_prev = m_curr + n_aug;
        m_trial = m_prev + n_aug;
        m_tangent = m_trial + n_aug;
        m_tang_old = m_tangent + n_aug;
        m_p = m_tang_old + n_aug;
        m_wr = m_p + m_np;
        m_wi = m_wr + m;
        m_vl = m_wi + m;
        m_vr = m_vl + m * m;
        m_work = m_vr + m * m;

        m_ipiv = (int *)calloc((size_t)(8 * std::max<int>(n_h, n_aug)), sizeof(int));

        if (sys.m_y_init && sys.m_p_init) {
            setState(sys.m_y_init, sys.m_p_init);
        }
    }

    void EquilibriumContinuer::setState(const double *y, const double *p)
    {
        memcpy(m_p, p, (size_t)m_np * sizeof(double));
        memcpy(m_curr, y, (size_t)m_nsys * sizeof(double));
        m_curr[m_nsys] = m_p[m_pindex];
        memcpy(m_prev, m_curr, (size_t)(m_nsys + 1) * sizeof(double));
    }

    void EquilibriumContinuer::setTangent(const double *tangent)
    {
        memcpy(m_tangent, tangent, (size_t)(m_nsys + 1) * sizeof(double));
        const double nrm = norm2_vec(m_nsys + 1, m_tangent);
        if (nrm > 0.0) {
            for (ptrdiff_t i = 0; i < m_nsys + 1; i++) {
                m_tangent[i] /= nrm;
            }
        }
    }

    void EquilibriumContinuer::flipTangent()
    {
        for (ptrdiff_t i = 0; i < m_nsys + 1; i++) {
            m_tangent[i] = -m_tangent[i];
        }
    }

    bool EquilibriumContinuer::refineEquilibrium(const double tol, const int max_iter)
    {
        const int m = (int)m_nsys;
        const int n_sq = m * m;
        const double ftol = (tol > 0.0) ? tol : (std::numeric_limits<double>::epsilon() * std::max(16, m) * 4.0);
        const double xtol = ftol * std::max(1.0, norm2_vec(m, m_curr));
        const double min_damp = std::pow(0.5, 15);

        double *fx = m_work;
        double *fxb = fx + m;
        double *xb = fxb + m;
        double *dx = xb + m;
        double *dxb = dx + m;
        double *Jx = dxb + m;
        double *Jx2 = Jx + n_sq;
        double *U = Jx2 + n_sq;
        double *S = U + n_sq;
        double *VT = S + m;
        double *tmp = VT + n_sq;
        double *sdd_work = tmp + m;

        m_p[m_pindex] = m_curr[m];
        m_sys->evalFunc(m_curr, m_p, fx);
        double norm_fx = norm2_vec(m, fx);
        if (!std::isfinite(norm_fx)) {
            return false;
        }
        if (norm_fx < ftol) {
            memcpy(m_prev, m_curr, (size_t)(m + 1) * sizeof(double));
            return true;
        }

        double damp = 1.0;
        for (int iter = 0; iter < max_iter; iter++) {
            m_sys->evalFjac(m_curr, m_p, Jx);
            dlatrn(m, Jx, m);
            memcpy(Jx2, Jx, (size_t)n_sq * sizeof(double));

            const double threshold = norm2_vec(n_sq, Jx) * std::numeric_limits<double>::epsilon();
            int info = 0;
            dgetrf(m, m, Jx, m, m_ipiv, &info);

            double dmin = std::numeric_limits<double>::infinity();
            double dmax = 0.0;
            for (int k = 0; k < m; k++) {
                const double val = std::abs(Jx[k * m + k]);
                dmin = std::min(dmin, val);
                dmax = std::max(dmax, val);
            }
            const bool use_svd = (info != 0) || (dmax == 0.0) || ((dmin / dmax) < threshold);

            memcpy(dx, fx, (size_t)m * sizeof(double));
            if (!use_svd) {
                dgetrs("N", m, 1, Jx, m, m_ipiv, dx, m, &info);
            }
            else {
                dgesdd("S", m, m, Jx2, m, S, U, m, VT, m, sdd_work, (int)m_dgesdd_lwork, m_ipiv, &info);
                dgemv("T", m, m, 1.0, U, m, fx, 1, 0.0, tmp, 1);
                for (int k = 0; k < m; k++) {
                    tmp[k] = (S[k] > threshold) ? (tmp[k] / S[k]) : 0.0;
                }
                dgemv("T", m, m, 1.0, VT, m, tmp, 1, 0.0, dx, 1);
            }

            const double norm_dx = norm2_vec(m, dx);
            if (!std::isfinite(norm_dx)) {
                return false;
            }
            if (norm_dx < xtol && norm_fx < ftol * 100.0) {
                memcpy(m_prev, m_curr, (size_t)(m + 1) * sizeof(double));
                return true;
            }

            damp = std::min(2.0 * damp, 1.0);
            bool accepted = false;
            double norm_fxb = norm_fx;
            while (damp > min_damp) {
                for (int k = 0; k < m; k++) {
                    xb[k] = m_curr[k] - damp * dx[k];
                }
                m_sys->evalFunc(xb, m_p, fxb);
                norm_fxb = norm2_vec(m, fxb);
                if (!std::isfinite(norm_fxb)) {
                    damp *= 0.5;
                    continue;
                }

                memcpy(dxb, fxb, (size_t)m * sizeof(double));
                if (!use_svd) {
                    dgetrs("N", m, 1, Jx, m, m_ipiv, dxb, m, &info);
                }
                else {
                    dgemv("T", m, m, 1.0, U, m, fxb, 1, 0.0, tmp, 1);
                    for (int k = 0; k < m; k++) {
                        tmp[k] = (S[k] > threshold) ? (tmp[k] / S[k]) : 0.0;
                    }
                    dgemv("T", m, m, 1.0, VT, m, tmp, 1, 0.0, dxb, 1);
                }
                const double norm_dxb = norm2_vec(m, dxb);
                if ((norm_dxb <= (1.0 - 0.5 * damp) * norm_dx) || (norm_fxb < 0.5 * norm_fx)) {
                    accepted = true;
                    break;
                }
                damp *= 0.5;
            }

            if (!accepted) {
                return false;
            }

            memcpy(m_curr, xb, (size_t)m * sizeof(double));
            memcpy(fx, fxb, (size_t)m * sizeof(double));
            norm_fx = norm_fxb;

            if ((norm_fx < ftol) || (damp * norm_dx < xtol)) {
                memcpy(m_prev, m_curr, (size_t)(m + 1) * sizeof(double));
                return true;
            }
        }
        return norm_fx < 1e-8;
    }

    void EquilibriumContinuer::computeSpectrum(int *out_n_unstable, int *out_n_unst_complex)
    {
        const int m = (int)m_nsys;
        double *A = m_work;
        double *ev_work = A + m * m;
        int info = 0;

        m_p[m_pindex] = m_curr[m];
        m_sys->evalFjac(m_curr, m_p, A);
        dlatrn(m, A, m);
        dgeev("V", "V", m, A, m, m_wr, m_wi, m_vl, m, m_vr, m, ev_work, (int)m_dgeev_lwork, &info);

        int n_unst = 0;
        int n_unst_cplx = 0;
        for (int i = 0; i < m; i++) {
            if (m_wr[i] > 0.0) {
                n_unst++;
                if (m_wi[i] > 1e-10) {
                    n_unst_cplx++;
                }
            }
        }
        if (out_n_unstable) {
            *out_n_unstable = n_unst;
        }
        if (out_n_unst_complex) {
            *out_n_unst_complex = n_unst_cplx;
        }
    }

    bool EquilibriumContinuer::computeTangent(const bool init_from_svd)
    {
        const int m = (int)m_nsys;
        const int n_aug = m + 1;
        int info = 0;

        m_p[m_pindex] = m_curr[m];

        if (init_from_svd) {
            // Compute exact 1D nullspace of [J | fp] (m x (m+1)) via SVD
            double *J_rect = m_work;           // m * (m + 1) column-major
            double *J_sq = J_rect + m * n_aug; // unused temp, just layout
            double *S = J_sq;
            double *U = S + m;
            double *VT = U + m * m;
            double *sdd_work = VT + n_aug * n_aug;

            m_sys->evalFjac(m_curr, m_p, J_rect);
            dlatrn(m, J_rect, m);
            m_sys->evalPjac(m_curr, m_p, m_pmask, 1, &J_rect[m * m]);

            dgesdd("A", m, n_aug, J_rect, m, S, U, m, VT, n_aug, sdd_work, (int)m_dgesdd_lwork, m_ipiv, &info);
            if (info != 0) {
                return false;
            }
            // Last row of VT is the nullspace vector (VT has ld = n_aug)
            for (int j = 0; j < n_aug; j++) {
                m_tangent[j] = VT[j * n_aug + m];
            }
            const double nrm = norm2_vec(n_aug, m_tangent);
            if (nrm <= 0.0) {
                return false;
            }
            for (int j = 0; j < n_aug; j++) {
                m_tangent[j] /= nrm;
            }

            // Deterministic orientation: positive parameter component if non-tiny,
            // else first significant state component positive
            if (std::abs(m_tangent[m]) > 1e-10) {
                if (m_tangent[m] < 0.0) {
                    flipTangent();
                }
            }
            else {
                for (int j = 0; j < n_aug; j++) {
                    if (std::abs(m_tangent[j]) > 1e-10) {
                        if (m_tangent[j] < 0.0) {
                            flipTangent();
                        }
                        break;
                    }
                }
            }

            // Also compute initial det_sign of bordered matrix [J, fp; v^T]
            double *M = m_work;
            double *rhs = M + n_aug * n_aug;
            (void)rhs;
            m_sys->evalFjac(m_curr, m_p, M);
            dlatrn(m, M, m);
            // Repack m x m column-major into n_aug x n_aug column-major
            for (int c = m - 1; c >= 0; c--) {
                memmove(&M[c * n_aug], &M[c * m], (size_t)m * sizeof(double));
            }
            m_sys->evalPjac(m_curr, m_p, m_pmask, 1, &M[m * n_aug]);
            for (int c = 0; c < n_aug; c++) {
                M[c * n_aug + m] = m_tangent[c];
            }
            dgetrf(n_aug, n_aug, M, n_aug, m_ipiv, &info);
            m_det_sign = lu_det_sign(n_aug, M, m_ipiv);
            return true;
        }

        // Subsequent steps: solve bordered system [J, fp; v_old^T] * v_new = e_{m+1}
        double *J_tmp = m_work;
        double *M = J_tmp + m * m;
        double *rhs = M + n_aug * n_aug;

        m_sys->evalFjac(m_curr, m_p, J_tmp);
        dlatrn(m, J_tmp, m);
        dlacpy("A", m, m, J_tmp, m, M, n_aug);
        m_sys->evalPjac(m_curr, m_p, m_pmask, 1, &M[m * n_aug]);
        for (int c = 0; c < n_aug; c++) {
            M[c * n_aug + m] = m_tang_old[c];
        }

        memset(rhs, 0, (size_t)m * sizeof(double));
        rhs[m] = 1.0;

        dgetrf(n_aug, n_aug, M, n_aug, m_ipiv, &info);
        if (info != 0) {
            return false;
        }
        m_det_sign = lu_det_sign(n_aug, M, m_ipiv);

        dgetrs("N", n_aug, 1, M, n_aug, m_ipiv, rhs, n_aug, &info);
        if (info != 0) {
            return false;
        }
        const double nrm = norm2_vec(n_aug, rhs);
        if (!(nrm > 0.0) || !std::isfinite(nrm)) {
            return false;
        }
        for (int j = 0; j < n_aug; j++) {
            m_tangent[j] = rhs[j] / nrm;
        }
        if (dot_vec(n_aug, m_tangent, m_tang_old) < 0.0) {
            flipTangent();
        }
        return true;
    }

    bool EquilibriumContinuer::step(const double ds, const double tol, const int max_iter, int *out_niters)
    {
        const int m = (int)m_nsys;
        const int n_aug = m + 1;
        const double min_damp = std::pow(0.5, 12);

        double *J_tmp = m_work;
        double *M = J_tmp + m * m;
        double *r = M + n_aug * n_aug;
        double *r1 = r + n_aug;
        double *dx = r1 + n_aug;
        double *dxb = dx + n_aug;

        memcpy(m_prev, m_curr, (size_t)n_aug * sizeof(double));
        memcpy(m_tang_old, m_tangent, (size_t)n_aug * sizeof(double));

        // Predictor along fixed m_tang_old
        for (int i = 0; i < n_aug; i++) {
            m_curr[i] = m_prev[i] + ds * m_tang_old[i];
        }
        m_p[m_pindex] = m_curr[m];

        const double norm0 = std::max(1.0, norm2_vec(n_aug, m_curr));
        const double ftol = (tol > 0.0) ? tol : 1e-10;
        const double xtol = std::max(1.0, norm0) * 1e-10;

        auto eval_aug_residual = [&](const double *z, double *out_r) {
            m_p[m_pindex] = z[m];
            m_sys->evalFunc(z, m_p, out_r);
            double arc = 0.0;
            for (int i = 0; i < n_aug; i++) {
                arc += (z[i] - m_prev[i]) * m_tang_old[i];
            }
            out_r[m] = arc - ds;
        };

        auto factor_aug_jac = [&](const double *z, int &info) {
            m_p[m_pindex] = z[m];
            m_sys->evalFjac(z, m_p, J_tmp);
            dlatrn(m, J_tmp, m);
            dlacpy("A", m, m, J_tmp, m, M, n_aug);
            m_sys->evalPjac(z, m_p, m_pmask, 1, &M[m * n_aug]);
            for (int c = 0; c < n_aug; c++) {
                M[c * n_aug + m] = m_tang_old[c];
            }
            dgetrf(n_aug, n_aug, M, n_aug, m_ipiv, &info);
        };

        eval_aug_residual(m_curr, r);
        double norm_r = norm2_vec(n_aug, r);
        if (!std::isfinite(norm_r)) {
            memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
            m_p[m_pindex] = m_curr[m];
            return false;
        }
        if (norm_r < ftol) {
            if (out_niters) {
                *out_niters = 0;
            }
            computeTangent(false);
            computeSpectrum();
            return true;
        }

        double damp = 1.0;
        for (int niter = 0; niter < max_iter; niter++) {
            int info = 0;
            factor_aug_jac(m_curr, info);
            if (info != 0) {
                memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
                m_p[m_pindex] = m_curr[m];
                return false;
            }
            memcpy(dx, r, (size_t)n_aug * sizeof(double));
            dgetrs("N", n_aug, 1, M, n_aug, m_ipiv, dx, n_aug, &info);
            const double norm_dx = norm2_vec(n_aug, dx);
            if (!std::isfinite(norm_dx)) {
                memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
                m_p[m_pindex] = m_curr[m];
                return false;
            }

            damp = std::min(2.0 * damp, 1.0);
            bool accepted = false;
            double norm_r1 = norm_r;
            while (damp > min_damp) {
                for (int i = 0; i < n_aug; i++) {
                    m_trial[i] = m_curr[i] - damp * dx[i];
                }
                eval_aug_residual(m_trial, r1);
                norm_r1 = norm2_vec(n_aug, r1);
                if (!std::isfinite(norm_r1)) {
                    damp *= 0.5;
                    continue;
                }
                memcpy(dxb, r1, (size_t)n_aug * sizeof(double));
                dgetrs("N", n_aug, 1, M, n_aug, m_ipiv, dxb, n_aug, &info);
                const double norm_dxb = norm2_vec(n_aug, dxb);
                if ((norm_r1 < ftol) || (norm_dxb <= (1.0 - 0.5 * damp) * norm_dx) || (norm_r1 < 0.5 * norm_r)) {
                    accepted = true;
                    break;
                }
                damp *= 0.5;
            }

            if (!accepted) {
                memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
                m_p[m_pindex] = m_curr[m];
                return false;
            }

            memcpy(m_curr, m_trial, (size_t)n_aug * sizeof(double));
            memcpy(r, r1, (size_t)n_aug * sizeof(double));
            norm_r = norm_r1;
            m_p[m_pindex] = m_curr[m];

            if ((norm_r < ftol) || (damp * norm_dx < xtol)) {
                if (out_niters) {
                    *out_niters = niter + 1;
                }
                if (!computeTangent(false)) {
                    memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
                    m_p[m_pindex] = m_curr[m];
                    return false;
                }
                computeSpectrum();
                return true;
            }
        }

        memcpy(m_curr, m_prev, (size_t)n_aug * sizeof(double));
        m_p[m_pindex] = m_curr[m];
        return false;
    }

    // -------------------------------------------------------------------------
    // Extended-System Bifurcation Refinement (ported from ../twat with fixes)
    // -------------------------------------------------------------------------

    bool EquilibriumContinuer::refineLimitPoint()
    {
        const int m = (int)m_nsys;
        const int naug = m + 1;
        int info = 0;

        // Pick real eigenvector with smallest |wr|
        int min_idx = 0;
        double min_val = std::numeric_limits<double>::max();
        for (int i = 0; i < m; i++) {
            if (std::abs(m_wi[i]) < 1e-8 && std::abs(m_wr[i]) < min_val) {
                min_val = std::abs(m_wr[i]);
                min_idx = i;
            }
        }

        double *v0 = m_work;
        double *w0 = v0 + m;
        double *v1 = w0 + m;
        double *w1 = v1 + m;
        double *f = w1 + m;
        double *fp = f + m;
        double *gy = fp + m;
        double *y_eps = gy + m;
        double *J = y_eps + m;
        double *J_tmp = J + m * m;
        double *Maug = J_tmp + m * m;
        double *MaugT = Maug + naug * naug;
        double *Mnewton = MaugT + naug * naug;
        double *rhs1 = Mnewton + naug * naug;
        double *rhs2 = rhs1 + naug;
        double *rhs = rhs2 + naug;
        int *ipivT = m_ipiv + naug;
        int *ipivN = ipivT + naug;

        for (int i = 0; i < m; i++) {
            v0[i] = m_vr[min_idx * m + i];
            w0[i] = m_vl[min_idx * m + i];
        }

        double y_save[m];
        memcpy(y_save, m_curr, (size_t)m * sizeof(double));
        const double p_save = m_curr[m];
        double &p_val = m_p[m_pindex];

        for (int iter = 0; iter < 25; iter++) {
            p_val = m_curr[m];
            m_sys->evalFunc(m_curr, m_p, f);
            m_sys->evalFjac(m_curr, m_p, J);
            dlatrn(m, J, m);

            memset(Maug, 0, (size_t)(naug * naug) * sizeof(double));
            for (int c = 0; c < m; c++) {
                for (int r = 0; r < m; r++) {
                    Maug[c * naug + r] = J[c * m + r];
                }
                Maug[c * naug + m] = w0[c];
                Maug[m * naug + c] = v0[c];
            }
            for (int c = 0; c < naug; c++) {
                for (int r = 0; r < naug; r++) {
                    MaugT[c * naug + r] = Maug[r * naug + c];
                }
            }

            memset(rhs1, 0, (size_t)naug * sizeof(double));
            rhs1[m] = 1.0;
            dgetrf(naug, naug, Maug, naug, m_ipiv, &info);
            if (info != 0) {
                break;
            }
            dgetrs("N", naug, 1, Maug, naug, m_ipiv, rhs1, naug, &info);
            const double g = rhs1[m];
            memcpy(v1, rhs1, (size_t)m * sizeof(double));

            memset(rhs2, 0, (size_t)naug * sizeof(double));
            rhs2[m] = 1.0;
            dgetrf(naug, naug, MaugT, naug, ipivT, &info);
            if (info != 0) {
                break;
            }
            dgetrs("N", naug, 1, MaugT, naug, ipivT, rhs2, naug, &info);
            memcpy(w1, rhs2, (size_t)m * sizeof(double));

            // Central FD for d/dy (w1^T J v1)
            const double eps = 1e-6;
            for (int i = 0; i < m; i++) {
                y_eps[i] = m_curr[i] + eps * v1[i];
            }
            m_sys->evalFjac(y_eps, m_p, J_tmp);
            dlatrn(m, J_tmp, m);
            for (int i = 0; i < m; i++) {
                y_eps[i] = m_curr[i] - eps * v1[i];
            }
            // Store J_minus in Maug temporarily
            m_sys->evalFjac(y_eps, m_p, Maug);
            dlatrn(m, Maug, m);

            memset(gy, 0, (size_t)m * sizeof(double));
            for (int c = 0; c < m; c++) {
                for (int r = 0; r < m; r++) {
                    gy[c] += -w1[r] * (J_tmp[c * m + r] - Maug[c * m + r]) / (2.0 * eps);
                }
            }

            p_val += eps;
            m_sys->evalFjac(m_curr, m_p, J_tmp);
            dlatrn(m, J_tmp, m);
            p_val -= 2.0 * eps;
            m_sys->evalFjac(m_curr, m_p, Maug);
            dlatrn(m, Maug, m);
            p_val += eps;

            double gp = 0.0;
            for (int r = 0; r < m; r++) {
                double row_dot = 0.0;
                for (int c = 0; c < m; c++) {
                    row_dot += ((J_tmp[c * m + r] - Maug[c * m + r]) / (2.0 * eps)) * v1[c];
                }
                gp += -w1[r] * row_dot;
            }

            m_sys->evalPjac(m_curr, m_p, m_pmask, 1, fp);

            for (int c = 0; c < m; c++) {
                for (int r = 0; r < m; r++) {
                    Mnewton[c * naug + r] = J[c * m + r];
                }
                Mnewton[c * naug + m] = gy[c];
                Mnewton[m * naug + c] = fp[c];
            }
            Mnewton[m * naug + m] = gp;

            for (int i = 0; i < m; i++) {
                rhs[i] = -f[i];
            }
            rhs[m] = -g;

            dgetrf(naug, naug, Mnewton, naug, ipivN, &info);
            if (info != 0) {
                break;
            }
            dgetrs("N", naug, 1, Mnewton, naug, ipivN, rhs, naug, &info);

            double norm_step = 0.0;
            for (int i = 0; i < m; i++) {
                m_curr[i] += rhs[i];
                norm_step += rhs[i] * rhs[i];
            }
            m_curr[m] += rhs[m];
            p_val = m_curr[m];
            norm_step = std::sqrt(norm_step + rhs[m] * rhs[m]);
            if (!std::isfinite(norm_step)) {
                break;
            }

            if (norm_step < 1e-10 && std::abs(g) < 1e-10 && norm2_vec(m, f) < 1e-10) {
                memcpy(m_prev, m_curr, (size_t)naug * sizeof(double));
                computeSpectrum();
                return true;
            }
        }

        memcpy(m_curr, y_save, (size_t)m * sizeof(double));
        m_curr[m] = p_save;
        m_p[m_pindex] = p_save;
        return false;
    }

    bool EquilibriumContinuer::refineBranchPoint()
    {
        const int m = (int)m_nsys;
        const int n_ws = 2 * m + 1;
        int info = 0;

        int min_idx = 0;
        double min_val = std::numeric_limits<double>::max();
        for (int i = 0; i < m; i++) {
            if (std::abs(m_wi[i]) < 1e-8 && std::abs(m_wr[i]) < min_val) {
                min_val = std::abs(m_wr[i]);
                min_idx = i;
            }
        }

        double *v0 = m_work;
        double *phi = v0 + m;
        double *f = phi + m;
        double *fp = f + m;
        double *J = fp + m;
        double *J_p = J + m * m;
        double *J_m = J_p + m * m;
        double *M_ws = J_m + m * m;
        double *rhs = M_ws + n_ws * n_ws;

        for (int i = 0; i < m; i++) {
            v0[i] = m_vr[min_idx * m + i];
            phi[i] = v0[i];
        }

        double y_save[m];
        memcpy(y_save, m_curr, (size_t)m * sizeof(double));
        const double p_save = m_curr[m];
        double &p_val = m_p[m_pindex];

        for (int iter = 0; iter < 25; iter++) {
            p_val = m_curr[m];
            m_sys->evalFunc(m_curr, m_p, f);
            m_sys->evalFjac(m_curr, m_p, J);
            dlatrn(m, J, m);
            m_sys->evalPjac(m_curr, m_p, m_pmask, 1, fp);

            memset(M_ws, 0, (size_t)(n_ws * n_ws) * sizeof(double));
            for (int c = 0; c < m; c++) {
                for (int r = 0; r < m; r++) {
                    M_ws[c * n_ws + r] = J[c * m + r];
                    M_ws[(m + c) * n_ws + (m + r)] = J[c * m + r];
                }
                M_ws[(2 * m) * n_ws + c] = fp[c];
                M_ws[(m + c) * n_ws + (2 * m)] = v0[c];
            }

            const double eps = 1e-6;
            for (int k = 0; k < m; k++) {
                const double old_k = m_curr[k];
                m_curr[k] = old_k + eps;
                m_sys->evalFjac(m_curr, m_p, J_p);
                dlatrn(m, J_p, m);
                m_curr[k] = old_k - eps;
                m_sys->evalFjac(m_curr, m_p, J_m);
                dlatrn(m, J_m, m);
                m_curr[k] = old_k;

                for (int r = 0; r < m; r++) {
                    double val = 0.0;
                    for (int c = 0; c < m; c++) {
                        val += ((J_p[c * m + r] - J_m[c * m + r]) / (2.0 * eps)) * phi[c];
                    }
                    M_ws[k * n_ws + (m + r)] = val;
                }
            }

            p_val += eps;
            m_sys->evalFjac(m_curr, m_p, J_p);
            dlatrn(m, J_p, m);
            p_val -= 2.0 * eps;
            m_sys->evalFjac(m_curr, m_p, J_m);
            dlatrn(m, J_m, m);
            p_val += eps;
            for (int r = 0; r < m; r++) {
                double val = 0.0;
                for (int c = 0; c < m; c++) {
                    val += ((J_p[c * m + r] - J_m[c * m + r]) / (2.0 * eps)) * phi[c];
                }
                M_ws[(2 * m) * n_ws + (m + r)] = val;
            }

            double v0_phi = 0.0;
            for (int r = 0; r < m; r++) {
                rhs[r] = -f[r];
                double jphi = 0.0;
                for (int c = 0; c < m; c++) {
                    jphi += J[c * m + r] * phi[c];
                }
                rhs[m + r] = -jphi;
                v0_phi += v0[r] * phi[r];
            }
            rhs[2 * m] = -(v0_phi - 1.0);

            dgetrf(n_ws, n_ws, M_ws, n_ws, m_ipiv, &info);
            if (info != 0) {
                break;
            }
            dgetrs("N", n_ws, 1, M_ws, n_ws, m_ipiv, rhs, n_ws, &info);

            double norm_dx = 0.0;
            for (int i = 0; i < m; i++) {
                m_curr[i] += rhs[i];
                phi[i] += rhs[m + i];
                norm_dx += rhs[i] * rhs[i];
            }
            m_curr[m] += rhs[2 * m];
            p_val = m_curr[m];
            norm_dx = std::sqrt(norm_dx + rhs[2 * m] * rhs[2 * m]);
            if (!std::isfinite(norm_dx)) {
                break;
            }

            if (norm_dx < 1e-10) {
                memcpy(m_prev, m_curr, (size_t)(m + 1) * sizeof(double));
                computeSpectrum();
                return true;
            }
        }

        memcpy(m_curr, y_save, (size_t)m * sizeof(double));
        m_curr[m] = p_save;
        m_p[m_pindex] = p_save;
        return false;
    }

    bool EquilibriumContinuer::refineHopfPoint()
    {
        const int m = (int)m_nsys;
        const int n_h = 3 * m + 2;
        int info = 0;

        int min_idx = -1;
        double min_val = std::numeric_limits<double>::max();
        for (int i = 0; i < m; i++) {
            if ((m_wi[i] > 1e-10) && (std::abs(m_wr[i]) < min_val)) {
                min_val = std::abs(m_wr[i]);
                min_idx = i;
            }
        }
        if (min_idx == -1) {
            return false;
        }

        double *v_re = m_work;
        double *v_im = v_re + m;
        double *v0_re = v_im + m;
        double *v0_im = v0_re + m;
        double *f = v0_im + m;
        double *fp = f + m;
        double *J = fp + m;
        double *J_p = J + m * m;
        double *J_m = J_p + m * m;
        double *M_h = J_m + m * m;
        double *rhs = M_h + n_h * n_h;

        double omega = m_wi[min_idx];
        double norm_sq = 0.0;
        for (int i = 0; i < m; i++) {
            v_re[i] = m_vr[min_idx * m + i];
            v_im[i] = m_vr[(min_idx + 1) * m + i];
            norm_sq += v_re[i] * v_re[i] + v_im[i] * v_im[i];
        }
        if (!(norm_sq > 0.0)) {
            return false;
        }
        const double nfac = 1.0 / std::sqrt(norm_sq);
        for (int i = 0; i < m; i++) {
            v_re[i] *= nfac;
            v_im[i] *= nfac;
            v0_re[i] = v_re[i];
            v0_im[i] = v_im[i];
        }

        double y_save[m];
        memcpy(y_save, m_curr, (size_t)m * sizeof(double));
        const double p_save = m_curr[m];
        double &p_val = m_p[m_pindex];

        for (int iter = 0; iter < 25; iter++) {
            p_val = m_curr[m];
            m_sys->evalFunc(m_curr, m_p, f);
            m_sys->evalFjac(m_curr, m_p, J);
            dlatrn(m, J, m);
            m_sys->evalPjac(m_curr, m_p, m_pmask, 1, fp);

            memset(M_h, 0, (size_t)(n_h * n_h) * sizeof(double));
            for (int c = 0; c < m; c++) {
                for (int r = 0; r < m; r++) {
                    const double j_val = J[c * m + r];
                    M_h[c * n_h + r] = j_val;
                    M_h[(m + c) * n_h + (m + r)] = j_val;
                    M_h[(2 * m + c) * n_h + (2 * m + r)] = j_val;
                }
                M_h[(3 * m + 1) * n_h + c] = fp[c];

                M_h[(2 * m + c) * n_h + (m + c)] = omega;
                M_h[(m + c) * n_h + (2 * m + c)] = -omega;

                M_h[(3 * m) * n_h + (m + c)] = v_im[c];
                M_h[(3 * m) * n_h + (2 * m + c)] = -v_re[c];

                M_h[(m + c) * n_h + (3 * m)] = v0_re[c];
                M_h[(2 * m + c) * n_h + (3 * m)] = v0_im[c];

                M_h[(m + c) * n_h + (3 * m + 1)] = v0_im[c];
                M_h[(2 * m + c) * n_h + (3 * m + 1)] = -v0_re[c];
            }

            const double eps = 1e-6;
            for (int k = 0; k < m; k++) {
                const double old_k = m_curr[k];
                m_curr[k] = old_k + eps;
                m_sys->evalFjac(m_curr, m_p, J_p);
                dlatrn(m, J_p, m);
                m_curr[k] = old_k - eps;
                m_sys->evalFjac(m_curr, m_p, J_m);
                dlatrn(m, J_m, m);
                m_curr[k] = old_k;

                for (int r = 0; r < m; r++) {
                    double j_vre = 0.0, j_vim = 0.0;
                    for (int c = 0; c < m; c++) {
                        const double dJ = (J_p[c * m + r] - J_m[c * m + r]) / (2.0 * eps);
                        j_vre += dJ * v_re[c];
                        j_vim += dJ * v_im[c];
                    }
                    M_h[k * n_h + (m + r)] = j_vre;
                    M_h[k * n_h + (2 * m + r)] = j_vim;
                }
            }

            p_val += eps;
            m_sys->evalFjac(m_curr, m_p, J_p);
            dlatrn(m, J_p, m);
            p_val -= 2.0 * eps;
            m_sys->evalFjac(m_curr, m_p, J_m);
            dlatrn(m, J_m, m);
            p_val += eps;
            for (int r = 0; r < m; r++) {
                double j_vre = 0.0, j_vim = 0.0;
                for (int c = 0; c < m; c++) {
                    const double dJ = (J_p[c * m + r] - J_m[c * m + r]) / (2.0 * eps);
                    j_vre += dJ * v_re[c];
                    j_vim += dJ * v_im[c];
                }
                M_h[(3 * m + 1) * n_h + (m + r)] = j_vre;
                M_h[(3 * m + 1) * n_h + (2 * m + r)] = j_vim;
            }

            double norm_val = 0.0, phase_val = 0.0;
            for (int r = 0; r < m; r++) {
                rhs[r] = -f[r];
                double jv_re = 0.0, jv_im = 0.0;
                for (int c = 0; c < m; c++) {
                    jv_re += J[c * m + r] * v_re[c];
                    jv_im += J[c * m + r] * v_im[c];
                }
                rhs[m + r] = -(jv_re + omega * v_im[r]);
                rhs[2 * m + r] = -(jv_im - omega * v_re[r]);
                norm_val += v0_re[r] * v_re[r] + v0_im[r] * v_im[r];
                phase_val += v0_im[r] * v_re[r] - v0_re[r] * v_im[r];
            }
            rhs[3 * m] = -(norm_val - 1.0);
            rhs[3 * m + 1] = -phase_val;

            dgetrf(n_h, n_h, M_h, n_h, m_ipiv, &info);
            if (info != 0) {
                break;
            }
            dgetrs("N", n_h, 1, M_h, n_h, m_ipiv, rhs, n_h, &info);

            double norm_dx = 0.0;
            for (int i = 0; i < m; i++) {
                m_curr[i] += rhs[i];
                v_re[i] += rhs[m + i];
                v_im[i] += rhs[2 * m + i];
                norm_dx += rhs[i] * rhs[i];
            }
            omega += rhs[3 * m];
            m_curr[m] += rhs[3 * m + 1];
            p_val = m_curr[m];
            norm_dx = std::sqrt(norm_dx + rhs[3 * m] * rhs[3 * m] + rhs[3 * m + 1] * rhs[3 * m + 1]);
            if (!std::isfinite(norm_dx)) {
                break;
            }

            if (norm_dx < 1e-10) {
                memcpy(m_prev, m_curr, (size_t)(m + 1) * sizeof(double));
                computeSpectrum();
                for (int i = 0; i < m; i++) {
                    if ((m_wi[i] > 1e-10) && (std::abs(m_wr[i]) < 1e-9)) {
                        return true;
                    }
                }
                break;
            }
        }

        memcpy(m_curr, y_save, (size_t)m * sizeof(double));
        m_curr[m] = p_save;
        m_p[m_pindex] = p_save;
        return false;
    }

    // -------------------------------------------------------------------------
    // First Lyapunov Coefficient l1 (fixed row->column transpose & conjugation)
    // -------------------------------------------------------------------------

    double EquilibriumContinuer::computeFirstLyapunov(const int ihat_pos)
    {
        using cplx = std::complex<double>;
        const int n = (int)m_nsys;
        const int n_sq = n * n;
        const double h = 1e-5;
        const double omega0 = m_wi[ihat_pos];
        if (omega0 <= 0.0) {
            return 0.0;
        }

        m_p[m_pindex] = m_curr[m_nsys];

        // Partition flat m_work for real and complex scratch
        double *J_p = m_work;
        double *J_m = J_p + n_sq;
        double *A_real = J_m + n_sq;
        double *work_x = A_real + n_sq;
        double *base_plus = work_x + n;
        double *base_minus = base_plus + n;
        double *w_uR = base_minus + n;
        double *w_uI = w_uR + n;
        double *w_vR = w_uI + n;
        double *w_vI = w_vR + n;
        double *w_BRR = w_vI + n;
        double *w_BII = w_BRR + n;
        double *w_BRI = w_BII + n;
        double *w_BIR = w_BRI + n;
        double *C_RRR = w_BIR + n;
        double *C_IRR = C_RRR + n;
        double *C_RII = C_IRR + n;
        double *C_III = C_RII + n;
        double *invA_Bqqbar_real = C_III + n;

        // Complex arrays aligned right after invA_Bqqbar_real (or in remaining work)
        double *cplx_base = invA_Bqqbar_real + n;
        if (((uintptr_t)cplx_base % alignof(cplx)) != 0) {
            cplx_base++;
        }
        cplx *q = (cplx *)cplx_base;
        cplx *q_bar = q + n;
        cplx *p_normed = q_bar + n;
        cplx *B_qqbar = p_normed + n;
        cplx *invA_Bqqbar = B_qqbar + n;
        cplx *B_qq = invA_Bqqbar + n;
        cplx *invM_Bqq = B_qq + n;
        cplx *B_q_invA = invM_Bqq + n;
        cplx *B_qbar_invM = B_q_invA + n;
        cplx *C_val = B_qbar_invM + n;
        cplx *M_comp = C_val + n;

        // Note: dgeev returns fjac-transposed (col-major J) right eigenvectors q and left eigenvectors u
        // satisfying J q = i*w0 q, u^H J = i*w0 u^H
        cplx dot_pq(0.0, 0.0);
        for (int i = 0; i < n; i++) {
            q[i] = cplx(m_vr[ihat_pos * n + i], m_vr[(ihat_pos + 1) * n + i]);
            const cplx p_raw(m_vl[ihat_pos * n + i], m_vl[(ihat_pos + 1) * n + i]);
            dot_pq += std::conj(p_raw) * q[i];
            p_normed[i] = p_raw;
        }
        if (std::abs(dot_pq) < 1e-14) {
            return 0.0;
        }
        // p_normed = p_raw / conj(dot_pq) ensures <p_normed, q> = sum conj(p_normed) * q = 1
        const cplx inv_conj_dot = 1.0 / std::conj(dot_pq);
        for (int i = 0; i < n; i++) {
            p_normed[i] *= inv_conj_dot;
            q_bar[i] = std::conj(q[i]);
            w_uR[i] = q[i].real();
            w_uI[i] = q[i].imag();
        }

        auto eval_B_real = [&](const double *base_x, const double *u, const double *v, double *out) {
            for (int i = 0; i < n; i++) {
                work_x[i] = base_x[i] + h * v[i];
            }
            m_sys->evalFjac(work_x, m_p, J_p);
            for (int i = 0; i < n; i++) {
                work_x[i] = base_x[i] - h * v[i];
            }
            m_sys->evalFjac(work_x, m_p, J_m);
            // Note: evalFjac outputs row-major J, so trans="T" computes J * u in column-major BLAS!
            dgemv("T", n, n, 1.0, J_p, n, u, 1, 0.0, out, 1);
            dgemv("T", n, n, -1.0, J_m, n, u, 1, 1.0, out, 1);
            const double inv2h = 0.5 / h;
            for (int i = 0; i < n; i++) {
                out[i] *= inv2h;
            }
        };

        auto eval_B_cplx = [&](const double *base_x, const cplx *u, const cplx *v, cplx *out) {
            double uR[n], uI[n], vR[n], vI[n];
            for (int i = 0; i < n; i++) {
                uR[i] = u[i].real();
                uI[i] = u[i].imag();
                vR[i] = v[i].real();
                vI[i] = v[i].imag();
            }
            eval_B_real(base_x, uR, vR, w_BRR);
            eval_B_real(base_x, uI, vI, w_BII);
            eval_B_real(base_x, uR, vI, w_BRI);
            eval_B_real(base_x, uI, vR, w_BIR);
            for (int i = 0; i < n; i++) {
                out[i] = cplx(w_BRR[i] - w_BII[i], w_BRI[i] + w_BIR[i]);
            }
        };

        // Term 1: <p, C(q, q, q_bar)>
        for (int i = 0; i < n; i++) {
            base_plus[i] = m_curr[i] + h * w_uR[i];
            base_minus[i] = m_curr[i] - h * w_uR[i];
        }
        eval_B_real(base_plus, w_uR, w_uR, w_BRR);
        eval_B_real(base_minus, w_uR, w_uR, w_BII);
        for (int i = 0; i < n; i++) {
            C_RRR[i] = (w_BRR[i] - w_BII[i]) / (2.0 * h);
        }

        eval_B_real(base_plus, w_uI, w_uR, w_BRR);
        eval_B_real(base_minus, w_uI, w_uR, w_BII);
        for (int i = 0; i < n; i++) {
            C_IRR[i] = (w_BRR[i] - w_BII[i]) / (2.0 * h);
        }

        for (int i = 0; i < n; i++) {
            base_plus[i] = m_curr[i] + h * w_uI[i];
            base_minus[i] = m_curr[i] - h * w_uI[i];
        }
        eval_B_real(base_plus, w_uR, w_uI, w_BRR);
        eval_B_real(base_minus, w_uR, w_uI, w_BII);
        for (int i = 0; i < n; i++) {
            C_RII[i] = (w_BRR[i] - w_BII[i]) / (2.0 * h);
        }

        eval_B_real(base_plus, w_uI, w_uI, w_BRR);
        eval_B_real(base_minus, w_uI, w_uI, w_BII);
        for (int i = 0; i < n; i++) {
            C_III[i] = (w_BRR[i] - w_BII[i]) / (2.0 * h);
        }

        cplx term1(0.0, 0.0);
        for (int i = 0; i < n; i++) {
            C_val[i] = cplx(C_RRR[i] + C_RII[i], C_IRR[i] + C_III[i]);
            term1 += std::conj(p_normed[i]) * C_val[i];
        }

        // Term 2: -2 <p, B(q, J^{-1} B(q, q_bar))>
        eval_B_cplx(m_curr, q, q_bar, B_qqbar);
        for (int i = 0; i < n; i++) {
            invA_Bqqbar_real[i] = B_qqbar[i].real();
        }
        m_sys->evalFjac(m_curr, m_p, A_real);
        dlatrn(n, A_real, n); // convert row-major to column-major!
        int info = 0;
        dgetrf(n, n, A_real, n, m_ipiv, &info);
        dgetrs("N", n, 1, A_real, n, m_ipiv, invA_Bqqbar_real, n, &info);
        for (int i = 0; i < n; i++) {
            invA_Bqqbar[i] = cplx(invA_Bqqbar_real[i], 0.0);
        }
        eval_B_cplx(m_curr, q, invA_Bqqbar, B_q_invA);

        cplx term2(0.0, 0.0);
        for (int i = 0; i < n; i++) {
            term2 += std::conj(p_normed[i]) * B_q_invA[i];
        }
        term2 *= -2.0;

        // Term 3: <p, B(q_bar, (2i*w0 I - J)^{-1} B(q, q))>
        eval_B_cplx(m_curr, q, q, B_qq);
        m_sys->evalFjac(m_curr, m_p, A_real);
        dlatrn(n, A_real, n); // column-major J
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                M_comp[c * n + r] = cplx(-A_real[c * n + r], 0.0);
            }
            M_comp[c * n + c] += cplx(0.0, 2.0 * omega0);
            invM_Bqq[c] = B_qq[c];
        }
        const int ione = 1;
        zgesv_(&n, &ione, M_comp, &n, m_ipiv, invM_Bqq, &n, &info);
        eval_B_cplx(m_curr, q_bar, invM_Bqq, B_qbar_invM);

        cplx term3(0.0, 0.0);
        for (int i = 0; i < n; i++) {
            term3 += std::conj(p_normed[i]) * B_qbar_invM[i];
        }

        return (term1 + term2 + term3).real() / (2.0 * omega0);
    }

    bool EquilibriumContinuer::computeHopfNormalForm(EquilibriumPoint &pt)
    {
        const int m = (int)m_nsys;
        int ihat = -1;
        double best_abs_re = std::numeric_limits<double>::max();
        for (int i = 0; i < m; i++) {
            if ((m_wi[i] > 1e-10) && (std::abs(m_wr[i]) < best_abs_re)) {
                best_abs_re = std::abs(m_wr[i]);
                ihat = i;
            }
        }
        if (ihat < 0) {
            return false;
        }
        pt.allocateHopf();
        pt.omega = m_wi[ihat];
        pt.l1 = computeFirstLyapunov(ihat);

        double nrm_sq = 0.0;
        for (int i = 0; i < m; i++) {
            pt.q_real[i] = m_vr[ihat * m + i];
            pt.q_imag[i] = m_vr[(ihat + 1) * m + i];
            nrm_sq += pt.q_real[i] * pt.q_real[i] + pt.q_imag[i] * pt.q_imag[i];
        }
        if (nrm_sq > 0.0) {
            const double inv_n = 1.0 / std::sqrt(nrm_sq);
            for (int i = 0; i < m; i++) {
                pt.q_real[i] *= inv_n;
                pt.q_imag[i] *= inv_n;
            }
        }
        for (int i = 0; i < m; i++) {
            pt.p_real[i] = m_vl[ihat * m + i];
            pt.p_imag[i] = m_vl[(ihat + 1) * m + i];
        }
        return true;
    }

    bool EquilibriumContinuer::computeBPBranchTangent(const EquilibriumPoint &bp_pt, double *out_sec_tangent)
    {
        const int m = (int)m_nsys;
        const int n_aug = m + 1;
        int info = 0;

        setState(bp_pt.y, bp_pt.p);
        const double *primary_tangent = bp_pt.tangent;

        double *J_rect = m_work;
        double *S = J_rect + m * n_aug;
        double *U = S + m;
        double *VT = U + m * m;
        double *sdd_work = VT + n_aug * n_aug;

        m_p[m_pindex] = m_curr[m];
        m_sys->evalFjac(m_curr, m_p, J_rect);
        dlatrn(m, J_rect, m);
        m_sys->evalPjac(m_curr, m_p, m_pmask, 1, &J_rect[m * m]);

        dgesdd("A", m, n_aug, J_rect, m, S, U, m, VT, n_aug, sdd_work, (int)m_dgesdd_lwork, m_ipiv, &info);
        if (info != 0) {
            return false;
        }

        // Last two rows of VT span the 2D tangent plane at a simple BP: rows m-1 and m
        double v1[n_aug], v2[n_aug];
        for (int j = 0; j < n_aug; j++) {
            v1[j] = VT[j * n_aug + (m - 1)];
            v2[j] = VT[j * n_aug + m];
        }
        // Project out primary_tangent from both and pick the one with larger residual norm
        const double d1 = dot_vec(n_aug, v1, primary_tangent);
        const double d2 = dot_vec(n_aug, v2, primary_tangent);
        for (int j = 0; j < n_aug; j++) {
            v1[j] -= d1 * primary_tangent[j];
            v2[j] -= d2 * primary_tangent[j];
        }
        const double n1 = norm2_vec(n_aug, v1);
        const double n2 = norm2_vec(n_aug, v2);
        const double *pick = (n1 >= n2) ? v1 : v2;
        const double npick = std::max(n1, n2);
        if (npick < 1e-8) {
            return false;
        }
        for (int j = 0; j < n_aug; j++) {
            out_sec_tangent[j] = pick[j] / npick;
        }
        return true;
    }

    bool EquilibriumContinuer::stepAtFixedArclength(const EquilibriumPoint &base_pt, const double ds_target, const double tol, const int max_iter)
    {
        setState(base_pt.y, base_pt.p);
        setTangent(base_pt.tangent);
        return step(ds_target, tol, max_iter, nullptr);
    }

    bool EquilibriumContinuer::locateByBrent(const EquilibriumPoint &pt_a, const EquilibriumPoint &pt_b, const double ds_step, const int bif_kind, EquilibriumPoint &out_pt)
    {
        // bif_kind: 0 = LP (tangent[m]), 1 = BP (det_sign), 2 = HB (Re(lambda_cross))
        const int m = (int)m_nsys;
        // For HB, pick target frequency from the complex pair closest to imaginary axis at endpoints
        double omega_target = -1.0;
        if (bif_kind == 2) {
            double best_re = std::numeric_limits<double>::max();
            for (const EquilibriumPoint *ep : { &pt_a, &pt_b }) {
                for (int i = 0; i < m; i++) {
                    if (ep->wi[i] > 1e-10 && std::abs(ep->wr[i]) < best_re) {
                        best_re = std::abs(ep->wr[i]);
                        omega_target = ep->wi[i];
                    }
                }
            }
        }
        auto eval_scalar = [&](const double s_frac, double &val) -> bool {
            if (s_frac <= 0.0) {
                setState(pt_a.y, pt_a.p);
                setTangent(pt_a.tangent);
                computeSpectrum();
            }
            else if (!stepAtFixedArclength(pt_a, s_frac * ds_step, 0.0, 25)) {
                return false;
            }
            if (bif_kind == 0) {
                val = m_tangent[m];
            }
            else if (bif_kind == 1) {
                val = (double)m_det_sign;
            }
            else {
                // Find complex eigenvalue closest to omega_target (or imaginary axis)
                double best = std::numeric_limits<double>::max();
                val = 0.0;
                for (int i = 0; i < m; i++) {
                    if (m_wi[i] > 1e-10) {
                        const double score = (omega_target > 0.0) ? std::abs(m_wi[i] - omega_target) : std::abs(m_wr[i]);
                        if (score < best) {
                            best = score;
                            val = m_wr[i];
                        }
                    }
                }
                if (best == std::numeric_limits<double>::max()) {
                    return false;
                }
            }
            return true;
        };

        double a = 0.0, b = 1.0, fa = 0.0, fb = 0.0;
        if (bif_kind == 0) {
            fa = pt_a.tangent[m];
            fb = pt_b.tangent[m];
        }
        else if (bif_kind == 1) {
            // Evaluate det sign at a and b
            if (!eval_scalar(0.0, fa)) {
                return false;
            }
            if (!eval_scalar(1.0, fb)) {
                return false;
            }
        }
        else {
            if (!eval_scalar(0.0, fa)) {
                return false;
            }
            if (!eval_scalar(1.0, fb)) {
                return false;
            }
        }
        if (fa * fb > 0.0) {
            return false;
        }

        double c_s = a, fc = fa;
        for (int iter = 0; iter < 55; iter++) {
            double s_mid = 0.5 * (a + b);
            if (bif_kind != 1 && std::abs(fb - fa) > 1e-15) {
                const double s_sec = b - fb * (b - a) / (fb - fa);
                if (s_sec > std::min(a, b) + 0.05 * (b - a) && s_sec < std::max(a, b) - 0.05 * (b - a)) {
                    s_mid = s_sec;
                }
            }
            double fm = 0.0;
            if (!eval_scalar(s_mid, fm)) {
                s_mid = 0.5 * (a + b);
                if (!eval_scalar(s_mid, fm)) {
                    return false;
                }
            }
            c_s = s_mid;
            fc = fm;
            if ((bif_kind != 1 && std::abs(fc) < 1e-11) || std::abs(b - a) < 1e-12) {
                break;
            }
            if (fa * fc <= 0.0) {
                b = s_mid;
                fb = fm;
            }
            else {
                a = s_mid;
                fa = fm;
            }
        }
        (void)c_s;

        // Polish at converged point if Hopf or LP
        const LocalBifType st = (bif_kind == 0) ? LocalBifType::saddleNode : ((bif_kind == 1) ? LocalBifType::branchPoint : LocalBifType::hopf);
        exportPoint(out_pt, st);
        if (st == LocalBifType::hopf) {
            computeHopfNormalForm(out_pt);
        }
        return true;
    }

    void EquilibriumContinuer::exportPoint(EquilibriumPoint &out_pt, const LocalBifType stype) const
    {
        out_pt.allocate(m_nsys, m_np, false);
        memcpy(out_pt.y, m_curr, (size_t)m_nsys * sizeof(double));
        memcpy(out_pt.p, m_p, (size_t)m_np * sizeof(double));
        out_pt.p[m_pindex] = m_curr[m_nsys];
        memcpy(out_pt.tangent, m_tangent, (size_t)(m_nsys + 1) * sizeof(double));
        memcpy(out_pt.wr, m_wr, (size_t)m_nsys * sizeof(double));
        memcpy(out_pt.wi, m_wi, (size_t)m_nsys * sizeof(double));
        int n_unst = 0;
        for (ptrdiff_t i = 0; i < m_nsys; i++) {
            if (m_wr[i] > 0.0) {
                n_unst++;
            }
        }
        out_pt.n_unstable = n_unst;
        out_pt.stype = stype;
    }

    static int count_unstable_complex_pairs(const EquilibriumPoint &pt)
    {
        int cnt = 0;
        for (ptrdiff_t i = 0; i < pt.nsys; i++) {
            if ((pt.wi[i] > 1e-10) && (pt.wr[i] > 0.0)) {
                cnt++;
            }
        }
        return cnt;
    }

    static double update_eq_ds(double ds, const double dsmin, const double dsmax, const int niters, const bool failed)
    {
        if (failed) {
            ds *= 0.5;
        }
        else if (niters <= 2) {
            ds *= 1.5;
        }
        else if (niters <= 5) {
            ds *= 1.15;
        }
        else if (niters >= 8) {
            ds *= 0.65;
        }
        const double mag = std::min(dsmax, std::max(dsmin * 0.5, std::abs(ds)));
        return (ds < 0.0 ? -mag : mag);
    }

    void EquilibriumContinuer::continueDirection(const EquilibriumPoint &start_pt, const double ds_init, const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress)
    {
        out_branch.clear();
        setState(start_pt.y, start_pt.p);
        setTangent(start_pt.tangent);
        if (start_pt.stype != LocalBifType::branchPoint && computeTangent(false)) {
            if (dot_vec(m_nsys + 1, m_tangent, start_pt.tangent) < 0.0) {
                flipTangent();
            }
        }
        else {
            setTangent(start_pt.tangent);
        }
        int prev_det_sign = (start_pt.stype == LocalBifType::branchPoint) ? 0 : m_det_sign;
        computeSpectrum();

        EquilibriumPoint pt_prev;
        exportPoint(pt_prev, LocalBifType::regular);
        out_branch.pushBack(pt_prev);

        double ds = ds_init;
        const double dsmin = cfg.dsmin;
        const double dsmax = cfg.dsmax;
        const double parmin = cfg.parmin;
        const double parmax = cfg.parmax;
        const ptrdiff_t m = m_nsys;

        std::optional<LocationBar> bar;
        if (show_progress) {
            bar.emplace(parmin, parmax);
        }
        auto prev_sigint = signal(SIGINT, &eq_sigint_handler);
        eq_sigint_received = 0;

        int n_fails = 0;
        int accepted_steps = 0;
        const int max_total_iters = cfg.max_steps * 4;
        for (int total_iter = 0; (accepted_steps < cfg.max_steps) && (total_iter < max_total_iters) && !eq_sigint_received; total_iter++) {
            const double p_curr = m_curr[m];
            if ((p_curr < parmin - 1e-12) || (p_curr > parmax + 1e-12)) {
                break;
            }
            if (std::abs(ds) < dsmin) {
                break;
            }

            // Safe boundary clamping on local copy ds_eff (never divide by tiny v_alpha at fold!)
            double ds_eff = ds;
            bool hit_boundary = false;
            const double v_alpha = m_tangent[m];
            if (std::abs(v_alpha) > 1e-12) {
                const double p_pred = p_curr + ds_eff * v_alpha;
                if (p_pred < parmin) {
                    ds_eff = (parmin - p_curr) / v_alpha;
                    hit_boundary = true;
                }
                else if (p_pred > parmax) {
                    ds_eff = (parmax - p_curr) / v_alpha;
                    hit_boundary = true;
                }
            }
            if (hit_boundary && std::abs(ds_eff) < 1e-14) {
                break;
            }

            int niters = 0;
            const bool ok = step(ds_eff, cfg.newton_tol, cfg.max_newton_iter, &niters);
            if (!ok) {
                n_fails++;
                ds = update_eq_ds(ds, dsmin, dsmax, cfg.max_newton_iter, true);
                if (n_fails > 25 || std::abs(ds) < dsmin) {
                    break;
                }
                continue;
            }
            n_fails = 0;
            accepted_steps++;

            EquilibriumPoint pt_curr;
            exportPoint(pt_curr, LocalBifType::regular);
            const int curr_det_sign = m_det_sign;

            // Detect bifurcations between pt_prev and pt_curr
            const bool lp_cross = (pt_prev.tangent[m] * pt_curr.tangent[m] < 0.0);
            const bool bp_cross = (prev_det_sign != 0) && (curr_det_sign != 0) && (prev_det_sign != curr_det_sign) && !lp_cross;
            const int uc_prev = count_unstable_complex_pairs(pt_prev);
            const int uc_curr = count_unstable_complex_pairs(pt_curr);
            const bool hb_cross = (uc_prev != uc_curr) && (pt_prev.n_unstable != pt_curr.n_unstable);

            // Save converged state so bifurcation refinement doesn't corrupt continuation state
            double y_saved[m + 1];
            double tang_saved[m + 1];
            double wr_saved[m], wi_saved[m], vl_saved[m * m], vr_saved[m * m];
            memcpy(y_saved, m_curr, (size_t)(m + 1) * sizeof(double));
            memcpy(tang_saved, m_tangent, (size_t)(m + 1) * sizeof(double));
            memcpy(wr_saved, m_wr, (size_t)m * sizeof(double));
            memcpy(wi_saved, m_wi, (size_t)m * sizeof(double));
            memcpy(vl_saved, m_vl, (size_t)(m * m) * sizeof(double));
            memcpy(vr_saved, m_vr, (size_t)(m * m) * sizeof(double));

            struct BifCandidate
            {
                double s_dist;
                EquilibriumPoint pt;
            };
            std::vector<BifCandidate> detected;

            if (lp_cross) {
                EquilibriumPoint lp_pt;
                setState(pt_curr.y, pt_curr.p);
                setTangent(pt_curr.tangent);
                computeSpectrum();
                bool refined = refineLimitPoint();
                if (refined) {
                    computeTangent(false);
                    exportPoint(lp_pt, LocalBifType::saddleNode);
                }
                else {
                    refined = locateByBrent(pt_prev, pt_curr, ds_eff, 0, lp_pt);
                }
                if (refined && lp_pt.p[m_pindex] >= parmin - 1e-9 && lp_pt.p[m_pindex] <= parmax + 1e-9) {
                    const double d = std::abs(lp_pt.p[m_pindex] - pt_prev.p[m_pindex]);
                    detected.push_back({ d, std::move(lp_pt) });
                }
            }
            if (bp_cross) {
                EquilibriumPoint bp_pt;
                setState(pt_curr.y, pt_curr.p);
                setTangent(pt_curr.tangent);
                computeSpectrum();
                bool refined = refineBranchPoint();
                if (refined) {
                    computeTangent(false);
                    exportPoint(bp_pt, LocalBifType::branchPoint);
                }
                else {
                    refined = locateByBrent(pt_prev, pt_curr, ds_eff, 1, bp_pt);
                }
                if (refined && bp_pt.p[m_pindex] >= parmin - 1e-9 && bp_pt.p[m_pindex] <= parmax + 1e-9) {
                    const double d = std::abs(bp_pt.p[m_pindex] - pt_prev.p[m_pindex]);
                    detected.push_back({ d, std::move(bp_pt) });
                }
            }
            if (hb_cross) {
                EquilibriumPoint hb_pt;
                bool refined = locateByBrent(pt_prev, pt_curr, ds_eff, 2, hb_pt);
                if (!refined) {
                    setState(pt_curr.y, pt_curr.p);
                    setTangent(pt_curr.tangent);
                    computeSpectrum();
                    if (refineHopfPoint()) {
                        computeTangent(false);
                        exportPoint(hb_pt, LocalBifType::hopf);
                        computeHopfNormalForm(hb_pt);
                        refined = true;
                    }
                }
                if (refined && hb_pt.p[m_pindex] >= parmin - 1e-9 && hb_pt.p[m_pindex] <= parmax + 1e-9) {
                    const double d = std::abs(hb_pt.p[m_pindex] - pt_prev.p[m_pindex]);
                    detected.push_back({ d, std::move(hb_pt) });
                }
            }

            if (detected.size() > 1) {
                std::sort(detected.begin(), detected.end(), [](const BifCandidate &a, const BifCandidate &b) { return a.s_dist < b.s_dist; });
            }
            for (auto &cand : detected) {
                if (show_progress) {
                    fmt::println("\n  " COLOR_GREEN "[{}]" COLOR_RESET " {} = {:.6e}{}", bif_type_short(cand.pt.stype), m_sys->m_parameter_name, cand.pt.p[m_pindex], cand.pt.has_hopf_info ? fmt::format("  (omega = {:.5f}, l1 = {:+.3e})", cand.pt.omega, cand.pt.l1) : "");
                }
                out_branch.pushBackMove(std::move(cand.pt));
            }

            // Restore continuation state cleanly
            setState(y_saved, pt_curr.p);
            setTangent(tang_saved);
            memcpy(m_wr, wr_saved, (size_t)m * sizeof(double));
            memcpy(m_wi, wi_saved, (size_t)m * sizeof(double));
            memcpy(m_vl, vl_saved, (size_t)(m * m) * sizeof(double));
            memcpy(m_vr, vr_saved, (size_t)(m * m) * sizeof(double));
            m_det_sign = curr_det_sign;

            out_branch.pushBack(pt_curr);
            pt_prev = std::move(pt_curr);
            prev_det_sign = curr_det_sign;

            if (bar) {
                bar->update(m_curr[m], fmt::format(" | {: .6e} | {:4d} | {:.3e} | unst={:d} |", m_curr[m], niters, std::abs(ds), pt_prev.n_unstable));
            }

            if (hit_boundary) {
                break;
            }
            ds = update_eq_ds(ds, dsmin, dsmax, niters, false);
        }

        if (show_progress) {
            puts("");
        }
        if (eq_sigint_received && show_progress) {
            fmt::println(COLOR_YELLOW "\nEquilibrium continuation interrupted by Ctrl+C" COLOR_RESET);
        }
        eq_sigint_received = 0;
        signal(SIGINT, prev_sigint);
    }

    void EquilibriumContinuer::run(const EquilibriumPoint &start_pt, const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress)
    {
        const double ds_mag = (cfg.ds != 0.0) ? std::abs(cfg.ds) : std::max(1e-4, 0.01 * (cfg.parmax - cfg.parmin));
        const bool do_both = (cfg.forward == cfg.backward);

        if (do_both) {
            EquilibriumBranch bwd_branch, fwd_branch;
            if (show_progress) {
                fmt::println(COLOR_CYAN "[eq] {} continuation (backward)..." COLOR_RESET, m_sys->m_parameter_name);
            }
            continueDirection(start_pt, -ds_mag, cfg, bwd_branch, show_progress);
            bwd_branch.reverseInPlace();

            if (show_progress) {
                fmt::println(COLOR_CYAN "[eq] {} continuation (forward)..." COLOR_RESET, m_sys->m_parameter_name);
            }
            continueDirection(start_pt, +ds_mag, cfg, fwd_branch, show_progress);

            out_branch.clear();
            out_branch.appendBranch(bwd_branch, false);
            out_branch.appendBranch(fwd_branch, true);
        }
        else {
            const double ds_signed = cfg.backward ? -ds_mag : +ds_mag;
            if (show_progress) {
                fmt::println(COLOR_CYAN "[eq] {} continuation ({})..." COLOR_RESET, m_sys->m_parameter_name, cfg.backward ? "backward" : "forward");
            }
            continueDirection(start_pt, ds_signed, cfg, out_branch, show_progress);
        }
    }

    void EquilibriumContinuer::runFromStart(const LocalContinuationConfig &cfg, EquilibriumBranch &out_branch, const bool show_progress)
    {
        setState(m_sys->m_y_init, m_sys->m_p_init);
        if (cfg.refine_init) {
            if (!refineEquilibrium(cfg.newton_tol, 50)) {
                throw std::runtime_error("Failed to converge to an initial equilibrium point. Try providing --init-state.");
            }
        }
        if (!computeTangent(true)) {
            throw std::runtime_error("Failed to compute initial tangent at equilibrium point.");
        }
        computeSpectrum();
        EquilibriumPoint start_pt;
        exportPoint(start_pt, LocalBifType::regular);
        run(start_pt, cfg, out_branch, show_progress);
    }
} // namespace TWIST::Local
