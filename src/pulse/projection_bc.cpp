#include "pulse/projection_bc.h"

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "fmt/core.h"
#include "linalg.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace TWIST::Pulse
{
    namespace
    {
        int select_negative_real(double *re, double *)
        {
            return (*re) < 0.0;
        }

        void compute_procrustes_alignment(
            const int m,
            const int k,
            const RP(double) U0,
            const RP(double) Qref,
            RP(double) Q_out,
            RP(double) R_out,
            RP(double) W2T_out,
            RP(double) sigma_out,
            RP(double) M_buf,
            RP(double) W1_buf,
            RP(double) work,
            const int lwork,
            int *iwork)
        {
            // M = U0^T * Qref (k x k col-major)
            dgemm("T", "N", k, k, m, 1.0, U0, m, Qref, m, 0.0, M_buf, k);

            int info = 0;
            dgesdd("A", k, k, M_buf, k, sigma_out, W1_buf, k, W2T_out, k, work, lwork, iwork, &info);
            if (info != 0) {
                throw std::runtime_error(fmt::format("[ProjectionBC] dgesdd failed with info={}", info));
            }

            // R = W1 * W2^T (k x k)
            dgemm("N", "N", k, k, k, 1.0, W1_buf, k, W2T_out, k, 0.0, R_out, k);
            // Q = U0 * R (m x k)
            dgemm("N", "N", m, k, k, 1.0, U0, m, R_out, k, 0.0, Q_out, m);
        }

        void compute_subspace_derivative_block(
            const int m,
            const int k,
            const int m_comp,
            const RP(double) S00,
            const RP(double) Sperp,
            const RP(double) U0,
            const RP(double) Uperp,
            const RP(double) Q,
            const RP(double) Qref,
            const RP(double) R,
            const RP(double) W2T,
            const RP(double) sigma,
            const RP(double) dB_col,
            const RP(double) delta_y,
            const RP(double) dyhat_q,
            RP(double) C_syl,
            RP(double) Y_tilde,
            RP(double) UtQref,
            RP(double) K_gauge,
            RP(double) Omega_hat,
            RP(double) Omega,
            RP(double) dQ,
            RP(double) out_block)
        {
            // C_syl = -Uperp^T * dB * U0  (m_comp x k)
            // First store dB * U0 (m x k) in dQ temporarily
            dgemm("N", "N", m, k, m, 1.0, dB_col, m, U0, m, 0.0, dQ, m);
            dgemm("T", "N", m_comp, k, m, -1.0, Uperp, m, dQ, m, 0.0, C_syl, m_comp);

            double scale = 1.0;
            int info = 0;
            dtrsyl("N", "N", -1, m_comp, k, Sperp, m, S00, m, C_syl, m_comp, &scale, &info);
            if (info != 0) {
                throw std::runtime_error(fmt::format("[ProjectionBC] dtrsyl failed with info={}", info));
            }
            if (scale != 1.0) {
                const double inv_scale = 1.0 / scale;
                const int nk = m_comp * k;
                for (int idx = 0; idx < nk; idx++) {
                    C_syl[idx] *= inv_scale;
                }
            }

            // Y_tilde = Y * R  (m_comp x k)
            dgemm("N", "N", m_comp, k, k, 1.0, C_syl, m_comp, R, k, 0.0, Y_tilde, m_comp);

            // Polar gauge term: K = Y_tilde^T * (Uperp^T * Qref) - (Uperp^T * Qref)^T * Y_tilde
            dgemm("T", "N", m_comp, k, m, 1.0, Uperp, m, Qref, m, 0.0, UtQref, m_comp);
            dgemm("T", "N", k, k, m_comp, 1.0, Y_tilde, m_comp, UtQref, m_comp, 0.0, K_gauge, k);
            for (int c = 0; c < k; c++) {
                for (int r = c + 1; r < k; r++) {
                    const double skew = K_gauge[c * k + r] - K_gauge[r * k + c];
                    K_gauge[c * k + r] = skew;
                    K_gauge[r * k + c] = -skew;
                }
                K_gauge[c * k + c] = 0.0;
            }

            // Omega_hat = W2^T * K_gauge * W2  (note W2T holds W2^T)
            dgemm("N", "N", k, k, k, 1.0, W2T, k, K_gauge, k, 0.0, Omega, k);
            dgemm("N", "T", k, k, k, 1.0, Omega, k, W2T, k, 0.0, Omega_hat, k);
            for (int c = 0; c < k; c++) {
                for (int r = 0; r < k; r++) {
                    const double denom = sigma[r] + sigma[c];
                    Omega_hat[c * k + r] = (denom > 1e-14) ? (Omega_hat[c * k + r] / denom) : 0.0;
                }
            }

            // Omega = W2 * Omega_hat * W2^T
            dgemm("T", "N", k, k, k, 1.0, W2T, k, Omega_hat, k, 0.0, K_gauge, k);
            dgemm("N", "N", k, k, k, 1.0, K_gauge, k, W2T, k, 0.0, Omega, k);

            // dQ = Uperp * Y_tilde + Q * Omega  (m x k)
            dgemm("N", "N", m, k, m_comp, 1.0, Uperp, m, Y_tilde, m_comp, 0.0, dQ, m);
            dgemm("N", "N", m, k, k, 1.0, Q, m, Omega, k, 1.0, dQ, m);

            // out_block = dQ^T * delta_y - Q^T * dyhat_q
            dgemv("T", m, k, 1.0, dQ, m, delta_y, 1, 0.0, out_block, 1);
            if (dyhat_q != nullptr) {
                dgemv("T", m, k, -1.0, Q, m, dyhat_q, 1, 1.0, out_block, 1);
            }
        }
    } // namespace

    ProjectionBCWorkspace::ProjectionBCWorkspace(const ProjectionBCWorkspace &other)
    {
        *this = other;
    }

    ProjectionBCWorkspace &ProjectionBCWorkspace::operator=(const ProjectionBCWorkspace &other)
    {
        if (this == &other) {
            return *this;
        }
        if (other.m_node == 0) {
            release();
            return *this;
        }
        reserve(other.m_node, other.m_max_nparam);
        m_ns = other.m_ns;
        m_nu = other.m_nu;
        m_has_ref = other.m_has_ref;
        m_mu_u = other.m_mu_u;
        m_mu_s = other.m_mu_s;
        m_left_oscillatory = other.m_left_oscillatory;
        m_right_oscillatory = other.m_right_oscillatory;

        const size_t m = m_node;
        const size_t m2 = m * m;
        memcpy(m_A_col, other.m_A_col, m2 * sizeof(double));
        memcpy(m_S, other.m_S, m2 * sizeof(double));
        memcpy(m_U, other.m_U, m2 * sizeof(double));
        memcpy(m_S_u, other.m_S_u, m2 * sizeof(double));
        memcpy(m_U_u, other.m_U_u, m2 * sizeof(double));
        memcpy(m_Qs, other.m_Qs, m2 * sizeof(double));
        memcpy(m_Qu, other.m_Qu, m2 * sizeof(double));
        memcpy(m_Qs_ref, other.m_Qs_ref, m2 * sizeof(double));
        memcpy(m_Qu_ref, other.m_Qu_ref, m2 * sizeof(double));
        memcpy(m_Rs, other.m_Rs, m2 * sizeof(double));
        memcpy(m_Ru, other.m_Ru, m2 * sizeof(double));
        memcpy(m_W2Ts, other.m_W2Ts, m2 * sizeof(double));
        memcpy(m_W2Tu, other.m_W2Tu, m2 * sizeof(double));
        memcpy(m_sigmas, other.m_sigmas, m * sizeof(double));
        memcpy(m_sigmau, other.m_sigmau, m * sizeof(double));
        return *this;
    }

    ProjectionBCWorkspace::~ProjectionBCWorkspace()
    {
        release();
    }

    void ProjectionBCWorkspace::release()
    {
        auto free_ptr = [](auto *&p) {
            if (p != nullptr) {
                free(p);
                p = nullptr;
            }
        };
        free_ptr(m_A_col);
        free_ptr(m_S);
        free_ptr(m_U);
        free_ptr(m_S_u);
        free_ptr(m_U_u);
        free_ptr(m_Qs);
        free_ptr(m_Qu);
        free_ptr(m_Qs_ref);
        free_ptr(m_Qu_ref);
        free_ptr(m_Rs);
        free_ptr(m_Ru);
        free_ptr(m_W2Ts);
        free_ptr(m_W2Tu);
        free_ptr(m_sigmas);
        free_ptr(m_sigmau);
        free_ptr(m_J_lu);
        free_ptr(m_Jp);
        free_ptr(m_dyhat);
        free_ptr(m_dJ_all);
        free_ptr(m_dJ_hess);
        free_ptr(m_dB);
        free_ptr(m_wr);
        free_ptr(m_wi);
        free_ptr(m_wr_u);
        free_ptr(m_wi_u);
        free_ptr(m_diff);
        free_ptr(m_M_svd);
        free_ptr(m_W1_svd);
        free_ptr(m_C_syl);
        free_ptr(m_Y_tilde);
        free_ptr(m_K_gauge);
        free_ptr(m_Omega_hat);
        free_ptr(m_Omega);
        free_ptr(m_UtQref);
        free_ptr(m_dQ);
        free_ptr(m_lapack_work);
        free_ptr(m_ipiv);
        free_ptr(m_bwork);
        free_ptr(m_select);
        free_ptr(m_iwork);

        m_node = 0;
        m_max_nparam = 0;
        m_ns = 0;
        m_nu = 0;
        m_lwork = 0;
        m_liwork = 0;
        m_has_ref = false;
        m_mu_u = 0.0;
        m_mu_s = 0.0;
        m_left_oscillatory = false;
        m_right_oscillatory = false;
    }

    void ProjectionBCWorkspace::reserve(const size_t node, const size_t max_nparam)
    {
        if (node == 0) {
            release();
            return;
        }
        if ((m_node == node) && (m_max_nparam >= max_nparam) && (m_A_col != nullptr)) {
            return;
        }
        release();

        m_node = node;
        m_max_nparam = max_nparam;
        const int m = (int)node;
        const size_t m2 = node * node;

        auto alloc_d = [](size_t n) -> double * {
            return (double *)calloc(n > 0 ? n : 1, sizeof(double));
        };
        auto alloc_i = [](size_t n) -> int * {
            return (int *)calloc(n > 0 ? n : 1, sizeof(int));
        };

        m_A_col = alloc_d(m2);
        m_S = alloc_d(m2);
        m_U = alloc_d(m2);
        m_S_u = alloc_d(m2);
        m_U_u = alloc_d(m2);
        m_Qs = alloc_d(m2);
        m_Qu = alloc_d(m2);
        m_Qs_ref = alloc_d(m2);
        m_Qu_ref = alloc_d(m2);
        m_Rs = alloc_d(m2);
        m_Ru = alloc_d(m2);
        m_W2Ts = alloc_d(m2);
        m_W2Tu = alloc_d(m2);
        m_sigmas = alloc_d(node);
        m_sigmau = alloc_d(node);

        m_J_lu = alloc_d(m2);
        m_Jp = alloc_d(node * max_nparam);
        m_dyhat = alloc_d(node * max_nparam);
        m_dJ_all = alloc_d(m2 * max_nparam);
        m_dJ_hess = alloc_d(m2);
        m_dB = alloc_d(m2);
        m_wr = alloc_d(node);
        m_wi = alloc_d(node);
        m_wr_u = alloc_d(node);
        m_wi_u = alloc_d(node);
        m_diff = alloc_d(node);
        m_M_svd = alloc_d(m2);
        m_W1_svd = alloc_d(m2);
        m_C_syl = alloc_d(m2);
        m_Y_tilde = alloc_d(m2);
        m_K_gauge = alloc_d(m2);
        m_Omega_hat = alloc_d(m2);
        m_Omega = alloc_d(m2);
        m_UtQref = alloc_d(m2);
        m_dQ = alloc_d(m2);

        m_ipiv = alloc_i(node);
        m_bwork = alloc_i(node);
        m_select = alloc_i(node);

        // Query optimal LAPACK workspace sizes once
        double q_dgees = 0.0, q_dtrsen = 0.0, q_dgesdd = 0.0;
        double s_dummy = 0.0, sep_dummy = 0.0;
        int iq_dtrsen = 0, sdim = 0, info = 0;

        dgees("V", "S", select_negative_real, m, m_S, m, &sdim, m_wr, m_wi, m_U, m, &q_dgees, -1, m_bwork, &info);
        dtrsen("N", "V", m_select, m, m_S_u, m, m_U_u, m, m_wr_u, m_wi_u, &sdim, &s_dummy, &sep_dummy, &q_dtrsen, -1, &iq_dtrsen, -1, &info);
        dgesdd("A", m, m, m_M_svd, m, m_sigmas, m_W1_svd, m, m_W2Ts, m, &q_dgesdd, -1, m_ipiv, &info);

        m_lwork = std::max<int>({ (int)q_dgees, (int)q_dtrsen, (int)q_dgesdd, 64 * m });
        m_liwork = std::max<int>({ iq_dtrsen, 8 * m, 1 });
        m_lapack_work = alloc_d((size_t)m_lwork);
        m_iwork = alloc_i((size_t)m_liwork);
    }

    void ProjectionBCWorkspace::resetReference()
    {
        m_has_ref = false;
    }

    void ProjectionBCWorkspace::commitReferenceBases()
    {
        if ((m_node == 0) || (m_ns == 0 && m_nu == 0)) {
            return;
        }
        memcpy(m_Qs_ref, m_Qs, m_node * m_ns * sizeof(double));
        memcpy(m_Qu_ref, m_Qu, m_node * m_nu * sizeof(double));
        m_has_ref = true;
    }

    bool ProjectionBCWorkspace::refineEquilibrium(func_t func, func_t fjac, const double *p, double *yhat, const int max_iter, const double tol)
    {
        const int m = (int)m_node;
        const size_t mu = m_node;
        double *f = m_diff;
        double *cand = m_wr;
        double *fcand = m_wi;

        func(yhat, p, f);
        double norm_f = norm2(f, mu);
        const double target = std::max(tol, 1e-14 * (1.0 + norminf(yhat, mu)));
        if (norm_f <= target) {
            return true;
        }

        for (int iter = 0; iter < max_iter; iter++) {
            fjac(yhat, p, m_J_lu);
            dlatrn(m, m_J_lu, m);
            for (size_t i = 0; i < mu; i++) {
                m_dyhat[i] = -f[i];
            }
            int info = 0;
            dgesv(m, 1, m_J_lu, m, m_ipiv, m_dyhat, m, &info);
            if (info != 0) {
                return false;
            }
            const double norm_step = norm2(m_dyhat, mu);
            if (!std::isfinite(norm_step)) {
                return false;
            }

            double damp = 1.0;
            bool accepted = false;
            for (int ls = 0; ls < 16; ls++) {
                for (size_t i = 0; i < mu; i++) {
                    cand[i] = yhat[i] + damp * m_dyhat[i];
                }
                func(cand, p, fcand);
                const double norm_fcand = norm2(fcand, mu);
                if (std::isfinite(norm_fcand) && (norm_fcand < norm_f || norm_fcand <= target)) {
                    memcpy(yhat, cand, mu * sizeof(double));
                    memcpy(f, fcand, mu * sizeof(double));
                    norm_f = norm_fcand;
                    accepted = true;
                    break;
                }
                damp *= 0.5;
            }
            if (!accepted) {
                return norm_f <= 1e-10;
            }
            if ((norm_f <= target) || (norm_step <= target)) {
                return true;
            }
        }
        return norm_f <= 1e-10;
    }

    bool ProjectionBCWorkspace::tryEvaluateSubspaces(func_t fjac, const double *yhat, const double *p, const double sps, std::string *err_msg)
    {
        const int m = (int)m_node;
        const size_t m2 = m_node * m_node;
        auto fail = [&](const std::string &msg) -> bool {
            if (err_msg != nullptr) {
                *err_msg = msg;
            }
            return false;
        };
        if (sps <= 0.0 || !std::isfinite(sps)) {
            return fail("[ProjectionBC] sps must be strictly positive");
        }
        const double inv_sps = 1.0 / sps;

        // fjac writes row-major A; in memory, row-major A is column-major B = A^T
        fjac(yhat, p, m_A_col);
        for (size_t idx = 0; idx < m2; idx++) {
            if (!std::isfinite(m_A_col[idx])) {
                return fail("[ProjectionBC] non-finite Jacobian at equilibrium");
            }
            m_A_col[idx] *= inv_sps;
        }
        memcpy(m_S, m_A_col, m2 * sizeof(double));

        int sdim = 0;
        int info = 0;
        dgees("V", "S", select_negative_real, m, m_S, m, &sdim, m_wr, m_wi, m_U, m, m_lapack_work, m_lwork, m_bwork, &info);
        if (info != 0) {
            return fail(fmt::format("[ProjectionBC] dgees failed with info={}", info));
        }

        const int ns = sdim;
        const int nu = m - ns;
        if ((ns <= 0) || (nu <= 0)) {
            return fail(fmt::format("[ProjectionBC] equilibrium is not a saddle (ns={}, nu={}, node={})", ns, nu, m));
        }

        double min_abs_re = std::abs(m_wr[0]);
        for (int i = 0; i < m; i++) {
            min_abs_re = std::min(min_abs_re, std::abs(m_wr[i]));
            if ((i < ns) && (m_wr[i] >= 0.0)) {
                return fail(fmt::format("[ProjectionBC] unstable eigenvalue {:.3e} inside stable block", m_wr[i]));
            }
            if ((i >= ns) && (m_wr[i] <= 0.0)) {
                return fail(fmt::format("[ProjectionBC] stable eigenvalue {:.3e} inside unstable block", m_wr[i]));
            }
        }
        if (min_abs_re <= 1e-10) {
            return fail(fmt::format("[ProjectionBC] non-hyperbolic equilibrium (min |Re(lambda)| = {:.3e})", min_abs_re));
        }

        // Extract slowest decay rates and oscillatory tail flags directly from Schur eigenvalues
        double mu_s = -m_wr[0];
        for (int i = 1; i < ns; i++) {
            mu_s = std::min(mu_s, -m_wr[i]);
        }
        double mu_u = m_wr[ns];
        for (int i = ns + 1; i < m; i++) {
            mu_u = std::min(mu_u, m_wr[i]);
        }
        bool right_osc = false;
        for (int i = 0; i < ns; i++) {
            const double abs_re = -m_wr[i];
            if ((abs_re <= 1.05 * mu_s) && (std::abs(m_wi[i]) > 1e-8 * abs_re)) {
                right_osc = true;
                break;
            }
        }
        bool left_osc = false;
        for (int i = ns; i < m; i++) {
            const double abs_re = m_wr[i];
            if ((abs_re <= 1.05 * mu_u) && (std::abs(m_wi[i]) > 1e-8 * abs_re)) {
                left_osc = true;
                break;
            }
        }
        m_mu_u = mu_u;
        m_mu_s = mu_s;
        m_left_oscillatory = left_osc;
        m_right_oscillatory = right_osc;

        // Reorder unstable block (indices ns .. m-1) to front of (S_u, U_u)
        memcpy(m_S_u, m_S, m2 * sizeof(double));
        memcpy(m_U_u, m_U, m2 * sizeof(double));
        for (int i = 0; i < m; i++) {
            m_select[i] = (i >= ns) ? 1 : 0;
        }
        int m_u = 0;
        double s_dummy = 0.0, sep_dummy = 0.0;
        dtrsen("N", "V", m_select, m, m_S_u, m, m_U_u, m, m_wr_u, m_wi_u, &m_u, &s_dummy, &sep_dummy, m_lapack_work, m_lwork, m_iwork, m_liwork, &info);
        if ((info != 0) || (m_u != nu)) {
            return fail(fmt::format("[ProjectionBC] dtrsen failed (info={}, m_u={}, expected nu={})", info, m_u, nu));
        }

        m_ns = (size_t)ns;
        m_nu = (size_t)nu;

        if (!m_has_ref) {
            memcpy(m_Qs, m_U, m_node * m_ns * sizeof(double));
            memcpy(m_Qu, m_U_u, m_node * m_nu * sizeof(double));
            memcpy(m_Qs_ref, m_Qs, m_node * m_ns * sizeof(double));
            memcpy(m_Qu_ref, m_Qu, m_node * m_nu * sizeof(double));
            m_has_ref = true;
        }

        compute_procrustes_alignment(m, ns, m_U, m_Qs_ref, m_Qs, m_Rs, m_W2Ts, m_sigmas, m_M_svd, m_W1_svd, m_lapack_work, m_lwork, m_iwork);
        compute_procrustes_alignment(m, nu, m_U_u, m_Qu_ref, m_Qu, m_Ru, m_W2Tu, m_sigmau, m_M_svd, m_W1_svd, m_lapack_work, m_lwork, m_iwork);
        return true;
    }

    void ProjectionBCWorkspace::evaluateSubspaces(func_t fjac, const double *yhat, const double *p, const double sps)
    {
        std::string err_msg;
        if (!tryEvaluateSubspaces(fjac, yhat, p, sps, &err_msg)) {
            throw std::runtime_error(err_msg);
        }
    }

    void ProjectionBCWorkspace::computeResidualBC(const RP(double) y0, const RP(double) yn, const RP(double) yhat, RP(double) out) const
    {
        const int m = (int)m_node;
        const int ns = (int)m_ns;
        const int nu = (int)m_nu;

        for (int i = 0; i < m; i++) {
            m_diff[i] = y0[i] - yhat[i];
        }
        dgemv("T", m, ns, 1.0, m_Qs, m, m_diff, 1, 0.0, out, 1);

        for (int i = 0; i < m; i++) {
            m_diff[i] = yn[i] - yhat[i];
        }
        dgemv("T", m, nu, 1.0, m_Qu, m, m_diff, 1, 0.0, &out[ns], 1);
    }

    void ProjectionBCWorkspace::computeLinearizationBCp(
        func_t fjac,
        pjac_t pjac,
        fpjac_t fpjac,
        fhess_vec_t fhess_vec,
        const RP(double) y0,
        const RP(double) yn,
        const RP(double) yhat,
        const RP(double) p,
        const int *pmask,
        const int nparam,
        const int sps_idx,
        RP(double) BCp_out,
        RP(double) dyhat_out)
    {
        if (nparam <= 0) {
            return;
        }
        const int m = (int)m_node;
        const int ns = (int)m_ns;
        const int nu = (int)m_nu;
        const size_t m2 = m_node * m_node;
        const double sps = p[sps_idx];
        const double inv_sps = 1.0 / sps;

        // 1. Solve J(yhat; p) * dyhat_q = -f_{p_q}(yhat; p)
        fjac(yhat, p, m_J_lu);
        dlatrn(m, m_J_lu, m);
        pjac(yhat, p, pmask, nparam, m_Jp);
        for (int q = 0; q < nparam; q++) {
            for (int r = 0; r < m; r++) {
                m_dyhat[(size_t)q * m_node + r] = -m_Jp[(size_t)r * nparam + q];
            }
        }
        int info = 0;
        dgetrf(m, m, m_J_lu, m, m_ipiv, &info);
        if (info != 0) {
            throw std::runtime_error(fmt::format("[ProjectionBC] dgetrf singular on equilibrium Jacobian (info={})", info));
        }
        dgetrs("N", m, nparam, m_J_lu, m, m_ipiv, m_dyhat, m, &info);
        if (info != 0) {
            throw std::runtime_error(fmt::format("[ProjectionBC] dgetrs failed (info={})", info));
        }
        if (dyhat_out != nullptr) {
            memcpy(dyhat_out, m_dyhat, (size_t)nparam * m_node * sizeof(double));
        }

        // 2. Partial derivatives dJ/dp_q at yhat
        fpjac(yhat, p, pmask, nparam, m_dJ_all);

        double *delta_y0 = m_wr;
        double *delta_yn = m_wi;
        for (int i = 0; i < m; i++) {
            delta_y0[i] = y0[i] - yhat[i];
            delta_yn[i] = yn[i] - yhat[i];
        }

        // 3. Exact derivative of (Qs, Qu) and BCp column q
        for (int q = 0; q < nparam; q++) {
            const double *dyhat_q = &m_dyhat[(size_t)q * m_node];
            const double *dJ_q = &m_dJ_all[(size_t)q * m2];
            const bool has_dyhat = norminf(dyhat_q, m_node) > 0.0;

            memcpy(m_dB, dJ_q, m2 * sizeof(double));
            if (has_dyhat) {
                fhess_vec(yhat, p, dyhat_q, m_dJ_hess);
                for (size_t idx = 0; idx < m2; idx++) {
                    m_dB[idx] += m_dJ_hess[idx];
                }
            }
            for (size_t idx = 0; idx < m2; idx++) {
                m_dB[idx] *= inv_sps;
            }
            if (pmask[q] == sps_idx) {
                for (size_t idx = 0; idx < m2; idx++) {
                    m_dB[idx] -= inv_sps * m_A_col[idx];
                }
            }

            double *BCp_q = &BCp_out[(size_t)q * m_node];

            // Top ns rows: dQs^T * (y0 - yhat) - Qs^T * dyhat_q
            compute_subspace_derivative_block(
                m, ns, nu,
                m_S, &m_S[(size_t)ns * m_node + ns],
                m_U, &m_U[(size_t)ns * m_node],
                m_Qs, m_Qs_ref, m_Rs, m_W2Ts, m_sigmas,
                m_dB, delta_y0, has_dyhat ? dyhat_q : nullptr,
                m_C_syl, m_Y_tilde, m_UtQref, m_K_gauge, m_Omega_hat, m_Omega, m_dQ,
                BCp_q);

            // Bottom nu rows: dQu^T * (yn - yhat) - Qu^T * dyhat_q
            compute_subspace_derivative_block(
                m, nu, ns,
                m_S_u, &m_S_u[(size_t)nu * m_node + nu],
                m_U_u, &m_U_u[(size_t)nu * m_node],
                m_Qu, m_Qu_ref, m_Ru, m_W2Tu, m_sigmau,
                m_dB, delta_yn, has_dyhat ? dyhat_q : nullptr,
                m_C_syl, m_Y_tilde, m_UtQref, m_K_gauge, m_Omega_hat, m_Omega, m_dQ,
                &BCp_q[ns]);
        }
    }
} // namespace TWIST::Pulse

#endif
