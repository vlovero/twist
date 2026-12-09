#include "standing_wave.h"
#include "GL/gl.h"
#include "linalg.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace TWIST
{
    StandingWaveContext::StandingWaveContext(const StandingWaveContext &other)
    {
        *this = other;
    }

    StandingWaveContext &StandingWaveContext::operator=(const StandingWaveContext &other)
    {
        if (this == &other) {
            return *this;
        }
        release();

        func_ode = other.func_ode;
        fjac_ode = other.fjac_ode;
        pjac_ode = other.pjac_ode;
        n_ode = other.n_ode;
        node = other.node;
        ndiff = other.ndiff;
        nalg = other.nalg;
        nstages = other.nstages;
        sps_idx = other.sps_idx;
        wn_idx = other.wn_idx;

        if (node > 0 && other.alg_mask != nullptr) {
            alg_mask = (uint8_t *)malloc(node * sizeof(uint8_t));
            memcpy(alg_mask, other.alg_mask, node * sizeof(uint8_t));
        }
        if (n_ode > 0 && other.ode_to_twave != nullptr) {
            ode_to_twave = (int *)malloc(n_ode * sizeof(int));
            ode_vel_idx = (int *)malloc(n_ode * sizeof(int));
            ode_diff_inv = (double *)malloc(n_ode * sizeof(double));
            memcpy(ode_to_twave, other.ode_to_twave, n_ode * sizeof(int));
            memcpy(ode_vel_idx, other.ode_vel_idx, n_ode * sizeof(int));
            memcpy(ode_diff_inv, other.ode_diff_inv, n_ode * sizeof(double));
        }
        if (ndiff > 0 && other.diff_indices != nullptr) {
            diff_indices = (int *)malloc(2 * ndiff * sizeof(int));
            diff_ode_idx = (int *)malloc(ndiff * sizeof(int));
            memcpy(diff_indices, other.diff_indices, 2 * ndiff * sizeof(int));
            memcpy(diff_ode_idx, other.diff_ode_idx, ndiff * sizeof(int));
        }
        if (nalg > 0 && other.alg_indices != nullptr) {
            alg_indices = (int *)malloc(nalg * sizeof(int));
            alg_ode_idx = (int *)malloc(nalg * sizeof(int));
            memcpy(alg_indices, other.alg_indices, nalg * sizeof(int));
            memcpy(alg_ode_idx, other.alg_ode_idx, nalg * sizeof(int));
        }
        if (nstages > 0 && other.A_gl_inv != nullptr) {
            A_gl_inv = (double *)malloc(nstages * nstages * sizeof(double));
            memcpy(A_gl_inv, other.A_gl_inv, nstages * nstages * sizeof(double));
        }
        return *this;
    }

    StandingWaveContext::~StandingWaveContext()
    {
        release();
    }

    void StandingWaveContext::release()
    {
        if (alg_mask) {
            free(alg_mask);
            alg_mask = nullptr;
        }
        if (ode_to_twave) {
            free(ode_to_twave);
            ode_to_twave = nullptr;
        }
        if (ode_vel_idx) {
            free(ode_vel_idx);
            ode_vel_idx = nullptr;
        }
        if (ode_diff_inv) {
            free(ode_diff_inv);
            ode_diff_inv = nullptr;
        }
        if (diff_indices) {
            free(diff_indices);
            diff_indices = nullptr;
        }
        if (alg_indices) {
            free(alg_indices);
            alg_indices = nullptr;
        }
        if (diff_ode_idx) {
            free(diff_ode_idx);
            diff_ode_idx = nullptr;
        }
        if (alg_ode_idx) {
            free(alg_ode_idx);
            alg_ode_idx = nullptr;
        }
        if (A_gl_inv) {
            free(A_gl_inv);
            A_gl_inv = nullptr;
        }

        func_ode = nullptr;
        fjac_ode = nullptr;
        pjac_ode = nullptr;
        n_ode = 0;
        node = 0;
        ndiff = 0;
        nalg = 0;
        nstages = 0;
        sps_idx = -1;
        wn_idx = -1;
    }

    void StandingWaveContext::init(func_t in_func_ode, func_t in_fjac_ode, pjac_t in_pjac_ode, const size_t in_node, const size_t in_np, const size_t in_nstages, const diffusion_t &diffusion)
    {
        release();

        if ((in_func_ode == nullptr) || (in_fjac_ode == nullptr) || (in_pjac_ode == nullptr)) {
            throw std::runtime_error("StandingWaveContext::init requires non-null func_ode, fjac_ode, and pjac_ode");
        }
        if (in_node <= diffusion.size()) {
            throw std::runtime_error("StandingWaveContext::init received invalid node/diffusion sizes");
        }
        if ((in_nstages < 1) || (in_nstages >= GL_methods.size())) {
            throw std::runtime_error("StandingWaveContext::init received invalid number of GL stages");
        }

        func_ode = in_func_ode;
        fjac_ode = in_fjac_ode;
        pjac_ode = in_pjac_ode;
        node = in_node;
        ndiff = diffusion.size();
        n_ode = in_node - ndiff;
        nalg = n_ode - ndiff;
        nstages = in_nstages;

#ifdef TEST_WAVE_NUMBER_PARAM
        sps_idx = (int)in_np - 2;
        wn_idx = (int)in_np - 1;
#else
        sps_idx = (int)in_np - 1;
        wn_idx = -1;
#endif

        alg_mask = (uint8_t *)calloc(node, sizeof(uint8_t));
        ode_to_twave = (int *)malloc(n_ode * sizeof(int));
        ode_vel_idx = (int *)malloc(n_ode * sizeof(int));
        ode_diff_inv = (double *)calloc(n_ode, sizeof(double));
        if (ndiff > 0) {
            diff_indices = (int *)malloc(2 * ndiff * sizeof(int));
            diff_ode_idx = (int *)malloc(ndiff * sizeof(int));
        }
        if (nalg > 0) {
            alg_indices = (int *)malloc(nalg * sizeof(int));
            alg_ode_idx = (int *)malloc(nalg * sizeof(int));
        }

        // Build index maps between physical ODE variables [0..n_ode-1]
        // and extended traveling-wave coordinates [0..node-1].
        size_t tw = 0;
        size_t d_count = 0;
        size_t a_count = 0;
        for (size_t i = 0; i < n_ode; i++) {
            ode_to_twave[i] = (int)tw;
            double coeff = 0.0;
            bool is_diff = false;
            for (size_t d = 0; d < ndiff; d++) {
                if ((size_t)diffusion[d].first == i) {
                    is_diff = true;
                    coeff = diffusion[d].second;
                    break;
                }
            }
            if (is_diff) {
                ode_vel_idx[i] = (int)(tw + 1);
                ode_diff_inv[i] = 1.0 / coeff;
                alg_mask[tw] = 0;
                alg_mask[tw + 1] = 0;
                diff_indices[2 * d_count + 0] = (int)tw;
                diff_indices[2 * d_count + 1] = (int)(tw + 1);
                diff_ode_idx[d_count] = (int)i;
                d_count++;
                tw += 2;
            }
            else {
                ode_vel_idx[i] = -1;
                ode_diff_inv[i] = 0.0;
                alg_mask[tw] = 1;
                alg_indices[a_count] = (int)tw;
                alg_ode_idx[a_count] = (int)i;
                a_count++;
                tw += 1;
            }
        }

        // Precompute row-major A_GL^{-1}.
        // Since c_A is row-major A_GL, interpreting it as column-major gives A_GL^T.
        // Solving A_GL^T * X = I in column-major yields X = (A_GL^{-1})^T in column-major,
        // which in memory is row-major A_GL^{-1}.
        const double *c_A = std::get<1>(GL_methods[nstages]);
        const size_t s2 = nstages * nstages;
        A_gl_inv = (double *)calloc(s2, sizeof(double));
        double *work_A = (double *)malloc(s2 * sizeof(double));
        int *ipiv = (int *)malloc(nstages * sizeof(int));
        memcpy(work_A, c_A, s2 * sizeof(double));
        for (size_t i = 0; i < nstages; i++) {
            A_gl_inv[i * nstages + i] = 1.0;
        }
        int info = 0;
        dgesv((int)nstages, (int)nstages, work_A, (int)nstages, ipiv, A_gl_inv, (int)nstages, &info);
        free(work_A);
        free(ipiv);
        if (info != 0) {
            throw std::runtime_error("StandingWaveContext::init failed to invert GL RK matrix A");
        }
    }

    bool StandingWaveContext::isValid() const
    {
        return (func_ode != nullptr) && (fjac_ode != nullptr) && (pjac_ode != nullptr) && (node > 0);
    }

    void StandingWaveContext::evalFunc(const double *z, const double *p, double *out) const
    {
        double z_ode[n_ode];
        double f_ode[n_ode];

        for (size_t i = 0; i < n_ode; i++) {
            z_ode[i] = z[ode_to_twave[i]];
        }
        func_ode(z_ode, p, f_ode);

        const double gamma = p[0];
        const double sps = p[sps_idx];
#ifdef TEST_WAVE_NUMBER_PARAM
        const double wn = p[wn_idx];
        const double inv_wn2 = 1.0 / (wn * wn);
#else
        constexpr double inv_wn2 = 1.0;
#endif

        for (size_t i = 0; i < n_ode; i++) {
            const int tw = ode_to_twave[i];
            if (ode_vel_idx[i] >= 0) {
                const double v = z[tw + 1];
                out[tw] = sps * v;
                out[tw + 1] = sps * (gamma * v - f_ode[i]) * ode_diff_inv[i] * inv_wn2;
            }
            else {
                // Pure algebraic constraint g_a(u, w; alpha) = 0 (no 1/c, no sps)
                out[tw] = f_ode[i];
            }
        }
    }

    void StandingWaveContext::evalFjac(const double *z, const double *p, double *J_rowmajor) const
    {
        double z_ode[n_ode];
        double J_ode[n_ode * n_ode];

        for (size_t i = 0; i < n_ode; i++) {
            z_ode[i] = z[ode_to_twave[i]];
        }
        fjac_ode(z_ode, p, J_ode);

        memset(J_rowmajor, 0, node * node * sizeof(double));

        const double gamma = p[0];
        const double sps = p[sps_idx];
#ifdef TEST_WAVE_NUMBER_PARAM
        const double wn = p[wn_idx];
        const double inv_wn2 = 1.0 / (wn * wn);
#else
        constexpr double inv_wn2 = 1.0;
#endif

        for (size_t i = 0; i < n_ode; i++) {
            const int tw = ode_to_twave[i];
            const double *J_ode_row = &J_ode[i * n_ode];
            if (ode_vel_idx[i] >= 0) {
                const double scale_d = sps * ode_diff_inv[i] * inv_wn2;
                J_rowmajor[tw * node + (tw + 1)] = sps;
                double *vel_row = &J_rowmajor[(tw + 1) * node];
                vel_row[tw + 1] = scale_d * gamma;
                for (size_t j = 0; j < n_ode; j++) {
                    vel_row[ode_to_twave[j]] = -scale_d * J_ode_row[j];
                }
            }
            else {
                double *alg_row = &J_rowmajor[tw * node];
                for (size_t j = 0; j < n_ode; j++) {
                    alg_row[ode_to_twave[j]] = J_ode_row[j];
                }
            }
        }
    }

    void StandingWaveContext::evalPjac(const double *z, const double *p, const int *pmask, const int nparam, double *P_rowmajor) const
    {
        if (nparam <= 0) {
            return;
        }
        double z_ode[n_ode];
        double P_ode[n_ode * (size_t)nparam];
        double f_ode[n_ode];

        for (size_t i = 0; i < n_ode; i++) {
            z_ode[i] = z[ode_to_twave[i]];
        }
        pjac_ode(z_ode, p, pmask, nparam, P_ode);

        bool need_f_ode = false;
        for (int q = 0; q < nparam; q++) {
            if ((pmask[q] == sps_idx) || (pmask[q] == wn_idx)) {
                need_f_ode = true;
                break;
            }
        }
        if (need_f_ode) {
            func_ode(z_ode, p, f_ode);
        }

        memset(P_rowmajor, 0, node * (size_t)nparam * sizeof(double));

        const double gamma = p[0];
        const double sps = p[sps_idx];
#ifdef TEST_WAVE_NUMBER_PARAM
        const double wn = p[wn_idx];
        const double inv_wn2 = 1.0 / (wn * wn);
        const double inv_wn3 = inv_wn2 / wn;
#else
        constexpr double inv_wn2 = 1.0;
#endif

        for (int q = 0; q < nparam; q++) {
            const int k = pmask[q];
            if (k < 0) {
                continue;
            }
            if (k == 0) {
                // Unfolding parameter gamma enters only the diffusive velocity rows
                for (size_t i = 0; i < n_ode; i++) {
                    if (ode_vel_idx[i] >= 0) {
                        const int tw = ode_to_twave[i];
                        P_rowmajor[(tw + 1) * nparam + q] = sps * ode_diff_inv[i] * inv_wn2 * z[tw + 1];
                    }
                }
            }
            else if (k == sps_idx) {
                // Spatial period scale enters only differential rows (algebraic g = 0 is sps-independent)
                for (size_t i = 0; i < n_ode; i++) {
                    if (ode_vel_idx[i] >= 0) {
                        const int tw = ode_to_twave[i];
                        const double v = z[tw + 1];
                        P_rowmajor[tw * nparam + q] = v;
                        P_rowmajor[(tw + 1) * nparam + q] = (gamma * v - f_ode[i]) * ode_diff_inv[i] * inv_wn2;
                    }
                }
            }
#ifdef TEST_WAVE_NUMBER_PARAM
            else if (k == wn_idx) {
                for (size_t i = 0; i < n_ode; i++) {
                    if (ode_vel_idx[i] >= 0) {
                        const int tw = ode_to_twave[i];
                        const double v = z[tw + 1];
                        P_rowmajor[(tw + 1) * nparam + q] = -2.0 * sps * (gamma * v - f_ode[i]) * ode_diff_inv[i] * inv_wn3;
                    }
                }
            }
#endif
            else {
                for (size_t i = 0; i < n_ode; i++) {
                    const int tw = ode_to_twave[i];
                    const double dp = P_ode[i * nparam + q];
                    if (ode_vel_idx[i] >= 0) {
                        P_rowmajor[(tw + 1) * nparam + q] = -sps * ode_diff_inv[i] * inv_wn2 * dp;
                    }
                    else {
                        P_rowmajor[tw * nparam + q] = dp;
                    }
                }
            }
        }
    }

    void StandingWaveContext::computeYpFromState(const double *Y, const double *p, const double *h, const size_t nnodes, const double unscaled_L, double *yp_out) const
    {
        const size_t n = nnodes - 1;
        const size_t s = nstages;
        const size_t m = node;
        const size_t npts = n * (s + 1) + 1;
        double f_tmp[m];

        // Fill differential slopes via unscaled_L * evalFunc at all nodes and stages
        for (size_t q = 0; q < npts; q++) {
            evalFunc(&Y[q * m], p, f_tmp);
            double *dst = &yp_out[q * m];
            for (size_t l = 0; l < m; l++) {
                dst[l] = alg_mask[l] ? 0.0 : (unscaled_L * f_tmp[l]);
            }
        }

        if (nalg == 0) {
            return;
        }

        // Fill algebraic stage slopes using the exact GL polynomial derivative:
        //   S_{k,i}^{(l)} = (1 / h_k) * sum_{j=0}^{s-1} (A_GL^{-1})_{i,j} * (Y_{k,j,l} - y_{k,l})
        for (size_t k = 0; k < n; k++) {
            const size_t stride_k = k * (s + 1) * m;
            const double inv_hk = 1.0 / h[k];
            const double *yk = &Y[stride_k];

            for (size_t a = 0; a < nalg; a++) {
                const int l = alg_indices[a];
                double diff_j[s];
                for (size_t j = 0; j < s; j++) {
                    diff_j[j] = Y[stride_k + (j + 1) * m + l] - yk[l];
                }
                for (size_t i = 0; i < s; i++) {
                    const double *row_i = &A_gl_inv[i * s];
                    double acc = 0.0;
                    for (size_t j = 0; j < s; j++) {
                        acc += row_i[j] * diff_j[j];
                    }
                    yp_out[stride_k + (i + 1) * m + l] = inv_hk * acc;
                }
            }
        }
    }

    bool StandingWaveContext::evalSpatialDerivative(const double *z, const double *p, double *dz_dtau_out) const
    {
        evalFunc(z, p, dz_dtau_out);
        if (nalg == 0) {
            return true;
        }

        // For algebraic components, differentiate g(u(tau), w(tau); alpha) = 0:
        //   g_w * w_tau = -g_u * u_tau
        double z_ode[n_ode];
        double J_ode[n_ode * n_ode];
        for (size_t i = 0; i < n_ode; i++) {
            z_ode[i] = z[ode_to_twave[i]];
        }
        fjac_ode(z_ode, p, J_ode);

        double Gw_col[nalg * nalg];
        double rhs[nalg];
        int ipiv[nalg];

        for (size_t r = 0; r < nalg; r++) {
            const int ode_r = alg_ode_idx[r];
            for (size_t c = 0; c < nalg; c++) {
                const int ode_c = alg_ode_idx[c];
                Gw_col[c * nalg + r] = J_ode[ode_r * n_ode + ode_c];
            }
            double acc = 0.0;
            for (size_t d = 0; d < ndiff; d++) {
                const int ode_d = diff_ode_idx[d];
                const int tw_d = ode_to_twave[ode_d];
                acc += J_ode[ode_r * n_ode + ode_d] * dz_dtau_out[tw_d];
            }
            rhs[r] = -acc;
        }

        int info = 0;
        dgesv((int)nalg, 1, Gw_col, (int)nalg, ipiv, rhs, (int)nalg, &info);
        if (info != 0) {
            for (size_t a = 0; a < nalg; a++) {
                dz_dtau_out[alg_indices[a]] = 0.0;
            }
            return false;
        }
        for (size_t a = 0; a < nalg; a++) {
            dz_dtau_out[alg_indices[a]] = rhs[a];
        }
        return true;
    }

    bool StandingWaveContext::computeReducedSpatialJacobian(const double *yhat, const double *p, double *A_red_colmajor) const
    {
        if (ndiff == 0) {
            return false;
        }

        double z_ode[n_ode];
        double J_ode[n_ode * n_ode];
        for (size_t i = 0; i < n_ode; i++) {
            z_ode[i] = yhat[ode_to_twave[i]];
        }
        fjac_ode(z_ode, p, J_ode);

        for (size_t idx = 0; idx < n_ode * n_ode; idx++) {
            if (!std::isfinite(J_ode[idx])) {
                return false;
            }
        }

        // Compute Schur complement S = f_u - f_w * g_w^{-1} * g_u (ndiff x ndiff, row-major)
        double S[ndiff * ndiff];
        for (size_t d1 = 0; d1 < ndiff; d1++) {
            const int ode1 = diff_ode_idx[d1];
            for (size_t d2 = 0; d2 < ndiff; d2++) {
                const int ode2 = diff_ode_idx[d2];
                S[d1 * ndiff + d2] = J_ode[ode1 * n_ode + ode2];
            }
        }

        if (nalg > 0) {
            double Gw_col[nalg * nalg];
            double Gu_col[nalg * ndiff];
            int ipiv[nalg];

            for (size_t r = 0; r < nalg; r++) {
                const int ode_r = alg_ode_idx[r];
                for (size_t c = 0; c < nalg; c++) {
                    Gw_col[c * nalg + r] = J_ode[ode_r * n_ode + alg_ode_idx[c]];
                }
                for (size_t d = 0; d < ndiff; d++) {
                    Gu_col[d * nalg + r] = J_ode[ode_r * n_ode + diff_ode_idx[d]];
                }
            }

            int info = 0;
            dgesv((int)nalg, (int)ndiff, Gw_col, (int)nalg, ipiv, Gu_col, (int)nalg, &info);
            if (info != 0) {
                return false;
            }

            for (size_t d1 = 0; d1 < ndiff; d1++) {
                const int ode1 = diff_ode_idx[d1];
                for (size_t d2 = 0; d2 < ndiff; d2++) {
                    double acc = 0.0;
                    for (size_t a = 0; a < nalg; a++) {
                        acc += J_ode[ode1 * n_ode + alg_ode_idx[a]] * Gu_col[d2 * nalg + a];
                    }
                    S[d1 * ndiff + d2] -= acc;
                }
            }
        }

        // Assemble row-major A_red (2*ndiff x 2*ndiff), which in memory is column-major B = A_red^T.
        const size_t sub_dim = 2 * ndiff;
        memset(A_red_colmajor, 0, sub_dim * sub_dim * sizeof(double));

        const double gamma = p[0];
#ifdef TEST_WAVE_NUMBER_PARAM
        const double wn = p[wn_idx];
        const double inv_wn2 = 1.0 / (wn * wn);
#else
        constexpr double inv_wn2 = 1.0;
#endif

        for (size_t d1 = 0; d1 < ndiff; d1++) {
            const double inv_D = ode_diff_inv[diff_ode_idx[d1]] * inv_wn2;
            A_red_colmajor[(2 * d1) * sub_dim + (2 * d1 + 1)] = 1.0;
            A_red_colmajor[(2 * d1 + 1) * sub_dim + (2 * d1 + 1)] = gamma * inv_D;
            for (size_t d2 = 0; d2 < ndiff; d2++) {
                A_red_colmajor[(2 * d1 + 1) * sub_dim + (2 * d2)] = -S[d1 * ndiff + d2] * inv_D;
            }
        }

        for (size_t idx = 0; idx < sub_dim * sub_dim; idx++) {
            if (!std::isfinite(A_red_colmajor[idx])) {
                return false;
            }
        }
        return true;
    }
} // namespace TWIST
