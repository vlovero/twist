#include "bif_points/ma_test_functions.h"
#include "bif_points/hopf_point.h"
#include "fmt/core.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <stdexcept>

namespace TWIST::Bifurcation
{
    namespace
    {
        /// @brief Compute lumped adjoint weights w_tilde[k, i] = b[i] * w_{k,0} + sum_j A[j, i] * w_{k, j+1}.
        template <typename data_t>
        void compute_lumped_adjoint_weights(const data_t *w, size_t nblocks, size_t ncol, size_t node, const double *A_rk, const double *b_rk, data_t *w_tilde)
        {
            const size_t bsize = (ncol + 1) * node;
#pragma omp parallel for if (nblocks >= 16)
            for (ptrdiff_t k = 0; k < (ptrdiff_t)nblocks; k++) {
                const data_t *wk = &w[(size_t)k * bsize];
                data_t *wtk = &w_tilde[(size_t)k * ncol * node];
                for (size_t i = 0; i < ncol; i++) {
                    data_t *wt = &wtk[i * node];
                    const double bi = b_rk[i];
                    for (size_t r = 0; r < node; r++) {
                        wt[r] = bi * wk[r];
                    }
                    for (size_t j = 0; j < ncol; j++) {
                        const double aji = A_rk[j * ncol + i];
                        const data_t *wkj = &wk[(j + 1) * node];
                        for (size_t r = 0; r < node; r++) {
                            wt[r] += aji * wkj[r];
                        }
                    }
                }
            }
        }

        /// @brief Resolve the parameter index corresponding to spatial_period_scale (sps).
        int resolve_sps_param_index(const TWIST::Collocator &col)
        {
            return col.spsParamIndex();
        }
    } // namespace

    SymbolicSecondDerivs load_symbolic_second_derivs(const TWIST::LibHandle &handle, const std::string &model_name)
    {
        SymbolicSecondDerivs derivs;
        auto require_sym = [&](const char *sym_name) -> void * {
            try {
                return TWIST::load_symbol<void *>(handle, sym_name);
            }
            catch (const std::exception &) {
                const std::string target = model_name.empty() ? "<model.json>" : model_name;
                throw std::runtime_error(fmt::format("Compiled model library is missing exact second-derivative symbol '{}'. Rebuild the model with 'twist build {}' to enable two-parameter bifurcation continuation.", sym_name, target));
            }
        };
        derivs.fpjac = (fpjac_t)require_sym("fpjac");
        derivs.fhess_vec = (fhess_vec_t)require_sym("fhess_vec");
        derivs.fcpjac = (fcpjac_t)require_sym("fcpjac");
        return derivs;
    }

    void build_mass_matrix_and_derivs(const ptrdiff_t node, const std::vector<int> &to_delete, const diffusion_t &diffusion, const double L_phys, const double sps, const double speed, double *M_col, double *dM_dc_col, double *dM_dsps_col)
    {
        const size_t n2 = (size_t)(node * node);
        memset(M_col, 0, n2 * sizeof(double));
        if (dM_dc_col != nullptr) {
            memset(dM_dc_col, 0, n2 * sizeof(double));
        }
        if (dM_dsps_col != nullptr) {
            memset(dM_dsps_col, 0, n2 * sizeof(double));
        }

        std::vector<double> D((size_t)node, 0.0);
        for (const auto &[idx, dk] : diffusion) {
            if (idx >= 0 && idx < node) {
                D[(size_t)idx] = dk;
            }
        }

        ptrdiff_t k = 0;
        for (ptrdiff_t i = 0; i < node; i++) {
            if (std::find(to_delete.begin(), to_delete.end(), (int)(i + 1)) != to_delete.end()) {
                continue;
            }
            if (std::find(to_delete.begin(), to_delete.end(), (int)i) != to_delete.end()) {
                const ptrdiff_t j = to_delete[(size_t)k];
                k++;
                // Row j, col j - 1 in column-major layout: (j - 1) * node + j
                M_col[(j - 1) * node + j] = -L_phys / D[(size_t)(j - k)];
                continue;
            }
            if (speed != 0.0) {
                // Row i, col i in column-major layout: i * node + i
                M_col[i * node + i] = L_phys / speed;
                if (dM_dc_col != nullptr) {
                    dM_dc_col[i * node + i] = -L_phys / (speed * speed);
                }
            }
        }

        if (dM_dsps_col != nullptr && sps != 0.0) {
            const double inv_sps = 1.0 / sps;
            for (size_t q = 0; q < n2; q++) {
                dM_dsps_col[q] = M_col[q] * inv_sps;
            }
        }
    }

    // =========================================================================
    // FoldMATest
    // =========================================================================

    FoldMATest::~FoldMATest()
    {
        free(m_V);
        free(m_rhs);
        free(m_sol);
        free(m_w_tilde);
    }

    void FoldMATest::ensureCapacity(const size_t N_sys, const size_t nblocks, const size_t ncol, const size_t node)
    {
        const size_t N_tot = N_sys + 2;
        if (N_tot > m_cap_N) {
            m_V = (double *)realloc(m_V, 2 * N_tot * sizeof(double));
            m_rhs = (double *)realloc(m_rhs, N_tot * sizeof(double));
            m_sol = (double *)realloc(m_sol, N_tot * sizeof(double));
            m_cap_N = N_tot;
        }
        const size_t w_needed = nblocks * ncol * node;
        if (w_needed > m_cap_w) {
            m_w_tilde = (double *)realloc(m_w_tilde, w_needed * sizeof(double));
            m_cap_w = w_needed;
        }
    }

    void FoldMATest::evaluate(const TWIST::Collocator &col, const double *Y, const double *p, const double *phase_row, const double *p_b, const double *q_b, double *v_out, double *w_out, double &g_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t N_sys = col.NUnknowns();
        const size_t N_tot = N_sys + 2;

        ensureCapacity(N_sys, nblocks, ncol, node);

        // Border rows V (column-major 2 x N_tot):
        //   row 0 = [ phase_row (N_sys),  0,          p_b[N_sys] ]
        //   row 1 = [ q_b[0..N_sys-1],    q_b[N_sys], 0          ]
        for (size_t j = 0; j < N_sys; j++) {
            m_V[2 * j + 0] = phase_row[j];
            m_V[2 * j + 1] = q_b[j];
        }
        m_V[2 * N_sys + 0] = 0.0;
        m_V[2 * N_sys + 1] = q_b[N_sys];
        m_V[2 * (N_sys + 1) + 0] = p_b[N_sys];
        m_V[2 * (N_sys + 1) + 1] = 0.0;

        int pmask[2] = { 0, -1 }; // col 0 = F_c, col 1 = p_b (overwritten below)
        m_bc.makePeriodic((ptrdiff_t)node, 2);
        m_mat.update(col.fjac(), col.pjac(), (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)ncol, 2, col.unscaledSpatialPeriod(), col.h(), Y, p, pmask, m_V, &m_bc);
        m_mat.setBorderColumn(1, p_b);

        // Forward solve: M [v; g] = e_{N_tot - 1}
        memset(m_rhs, 0, N_tot * sizeof(double));
        m_rhs[N_tot - 1] = 1.0;
        m_mat.solve(m_rhs, m_sol);
        memcpy(v_out, m_sol, (N_sys + 1) * sizeof(double));
        g_out = m_sol[N_tot - 1];

        // Transpose solve: M^T [w; g] = e_{N_tot - 1} (reuses existing LU factors)
        m_mat.solveTranspose(m_rhs, m_sol);
        memcpy(w_out, m_sol, (N_sys + 1) * sizeof(double));
    }

    void FoldMATest::evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, const double *v, const double *w, const int p1_idx, const int p2_idx, double *g_Y_out, double &g_c_out, double &g_p1_out, double &g_p2_out, double *cusp_out, double *bt_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t bsize = (ncol + 1) * node;
        const size_t N_sys = col.NUnknowns();
        const double L0 = col.unscaledSpatialPeriod();
        const double *h = col.h();
        const double vc = v[N_sys];

        ensureCapacity(N_sys, nblocks, ncol, node);
        compute_lumped_adjoint_weights(w, nblocks, ncol, node, col.colA(), col.colB(), m_w_tilde);

        memset(g_Y_out, 0, N_sys * sizeof(double));

        const int pmask_grad[3] = { 0, p1_idx, p2_idx };
        double gc_acc = 0.0;
        double gp1_acc = 0.0;
        double gp2_acc = 0.0;
        double cusp_acc = 0.0;

        // Per-subinterval parallel stage sweep (100% exact symbolic, flat per-thread scratch)
#pragma omp parallel reduction(+ : gc_acc, gp1_acc, gp2_acc, cusp_acc) if (nblocks >= 8)
        {
            double *H_buf = (double *)malloc(node * node * sizeof(double));
            double *fp_buf = (double *)malloc(3 * node * node * sizeof(double));
            double *fcp_buf = (double *)malloc(3 * node * sizeof(double));

#pragma omp for schedule(static)
            for (ptrdiff_t k = 0; k < (ptrdiff_t)nblocks; k++) {
                const double L0_hk = L0 * h[k];
                for (size_t i = 0; i < ncol; i++) {
                    const size_t stage_off = (size_t)k * bsize + (i + 1) * node;
                    const double *yki = &Y[stage_off];
                    const double *vki = &v[stage_off];
                    const double *wt = &m_w_tilde[((size_t)k * ncol + i) * node];
                    double *gy_ki = &g_Y_out[stage_off];

                    derivs.fhess_vec(yki, p, vki, H_buf);
                    derivs.fpjac(yki, p, pmask_grad, 3, fp_buf);
                    derivs.fcpjac(yki, p, pmask_grad, 3, fcp_buf);

                    const double *fyc = fp_buf;
                    const double *fyp1 = fp_buf + node * node;
                    const double *fyp2 = fp_buf + 2 * node * node;
                    const double *fcc = fcp_buf;
                    const double *fcp1 = fcp_buf + node;
                    const double *fcp2 = fcp_buf + 2 * node;

                    for (size_t c = 0; c < node; c++) {
                        double s = 0.0;
                        for (size_t r = 0; r < node; r++) {
                            s += wt[r] * (H_buf[r * node + c] + vc * fyc[r * node + c]);
                        }
                        gy_ki[c] = -L0_hk * s;
                    }

                    double sc = 0.0, sp1 = 0.0, sp2 = 0.0, scusp = 0.0;
                    for (size_t r = 0; r < node; r++) {
                        double hv = 0.0, fycv = 0.0, fyp1v = 0.0, fyp2v = 0.0;
                        for (size_t c = 0; c < node; c++) {
                            const double vc_i = vki[c];
                            hv += H_buf[r * node + c] * vc_i;
                            fycv += fyc[r * node + c] * vc_i;
                            fyp1v += fyp1[r * node + c] * vc_i;
                            fyp2v += fyp2[r * node + c] * vc_i;
                        }
                        sc += wt[r] * (fycv + vc * fcc[r]);
                        sp1 += wt[r] * (fyp1v + vc * fcp1[r]);
                        sp2 += wt[r] * (fyp2v + vc * fcp2[r]);
                        if (cusp_out != nullptr) {
                            scusp += wt[r] * (hv + 2.0 * vc * fycv + vc * vc * fcc[r]);
                        }
                    }
                    gc_acc += -L0_hk * sc;
                    gp1_acc += -L0_hk * sp1;
                    gp2_acc += -L0_hk * sp2;
                    cusp_acc += 0.5 * L0_hk * scusp;
                }
            }

            free(H_buf);
            free(fp_buf);
            free(fcp_buf);
        }

        g_c_out = gc_acc;
        g_p1_out = gp1_acc;
        g_p2_out = gp2_acc;

        const double w_norm = std::max(1e-30, norm2(w, N_sys + 1));
        const double v_norm = std::max(1e-30, norm2(v, N_sys + 1));
        if (cusp_out != nullptr) {
            *cusp_out = cusp_acc / (w_norm * v_norm * v_norm);
        }

        // Bogdanov-Takens indicator: normalized (w_Y^T B_spec v_Y) / (||w|| ||v||)
        if (bt_out != nullptr) {
            std::vector<double> M_col(node * node);
            const auto to_delete = col.indicesToDelete();
            const double L_phys = col.spatialPeriod();
            const double sps = (L0 > 0.0) ? (L_phys / L0) : 1.0;
            build_mass_matrix_and_derivs((ptrdiff_t)node, to_delete, col.getDiffusion(), L_phys, sps, p[0], M_col.data(), nullptr, nullptr);
            double bt_acc = 0.0;
            for (size_t k = 0; k < nblocks; k++) {
                const double hk = h[k];
                for (size_t i = 0; i < ncol; i++) {
                    const double *vki = &v[k * bsize + (i + 1) * node];
                    const double *wt = &m_w_tilde[(k * ncol + i) * node];
                    double s = 0.0;
                    for (size_t r = 0; r < node; r++) {
                        double mv = 0.0;
                        for (size_t c = 0; c < node; c++) {
                            mv += M_col[c * node + r] * vki[c];
                        }
                        s += wt[r] * mv;
                    }
                    bt_acc += hk * s;
                }
            }
            *bt_out = bt_acc / (w_norm * v_norm);
        }
    }

    // =========================================================================
    // PeriodDoublingMATest
    // =========================================================================

    PeriodDoublingMATest::~PeriodDoublingMATest()
    {
        free(m_V);
        free(m_rhs);
        free(m_sol);
        free(m_w_tilde);
    }

    void PeriodDoublingMATest::ensureCapacity(const size_t N_sys, const size_t nblocks, const size_t ncol, const size_t node)
    {
        const size_t N_tot = N_sys + 1;
        if (N_tot > m_cap_N) {
            m_V = (double *)realloc(m_V, N_tot * sizeof(double));
            m_rhs = (double *)realloc(m_rhs, N_tot * sizeof(double));
            m_sol = (double *)realloc(m_sol, N_tot * sizeof(double));
            m_cap_N = N_tot;
        }
        const size_t w_needed = nblocks * ncol * node;
        if (w_needed > m_cap_w) {
            m_w_tilde = (double *)realloc(m_w_tilde, w_needed * sizeof(double));
            m_cap_w = w_needed;
        }
    }

    void PeriodDoublingMATest::evaluate(const TWIST::Collocator &col, const double *Y, const double *p, const double *p_b, const double *q_b, double *v_out, double *w_out, double &g_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t N_sys = col.NUnknowns();
        const size_t N_tot = N_sys + 1;

        ensureCapacity(N_sys, nblocks, ncol, node);

        memcpy(m_V, q_b, N_sys * sizeof(double));
        m_V[N_sys] = 0.0;

        int pmask[1] = { -1 };
        m_bc.makeAntiPeriodic((ptrdiff_t)node, 1);
        m_mat.update(col.fjac(), col.pjac(), (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)ncol, 1, col.unscaledSpatialPeriod(), col.h(), Y, p, pmask, m_V, &m_bc);
        m_mat.setBorderColumn(0, p_b);

        memset(m_rhs, 0, N_tot * sizeof(double));
        m_rhs[N_tot - 1] = 1.0;
        m_mat.solve(m_rhs, m_sol);
        memcpy(v_out, m_sol, N_sys * sizeof(double));
        g_out = m_sol[N_tot - 1];

        m_mat.solveTranspose(m_rhs, m_sol);
        memcpy(w_out, m_sol, N_sys * sizeof(double));
    }

    void PeriodDoublingMATest::evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, const double *v, const double *w, const int p1_idx, const int p2_idx, double *g_Y_out, double &g_c_out, double &g_p1_out, double &g_p2_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t bsize = (ncol + 1) * node;
        const size_t N_sys = col.NUnknowns();
        const double L0 = col.unscaledSpatialPeriod();
        const double *h = col.h();

        ensureCapacity(N_sys, nblocks, ncol, node);
        compute_lumped_adjoint_weights(w, nblocks, ncol, node, col.colA(), col.colB(), m_w_tilde);

        memset(g_Y_out, 0, N_sys * sizeof(double));

        const int pmask_grad[3] = { 0, p1_idx, p2_idx };
        double gc_acc = 0.0;
        double gp1_acc = 0.0;
        double gp2_acc = 0.0;

#pragma omp parallel reduction(+ : gc_acc, gp1_acc, gp2_acc) if (nblocks >= 8)
        {
            double *H_buf = (double *)malloc(node * node * sizeof(double));
            double *fp_buf = (double *)malloc(3 * node * node * sizeof(double));

#pragma omp for schedule(static)
            for (ptrdiff_t k = 0; k < (ptrdiff_t)nblocks; k++) {
                const double L0_hk = L0 * h[k];
                for (size_t i = 0; i < ncol; i++) {
                    const size_t stage_off = (size_t)k * bsize + (i + 1) * node;
                    const double *yki = &Y[stage_off];
                    const double *vki = &v[stage_off];
                    const double *wt = &m_w_tilde[((size_t)k * ncol + i) * node];
                    double *gy_ki = &g_Y_out[stage_off];

                    derivs.fhess_vec(yki, p, vki, H_buf);
                    derivs.fpjac(yki, p, pmask_grad, 3, fp_buf);

                    const double *fyc = fp_buf;
                    const double *fyp1 = fp_buf + node * node;
                    const double *fyp2 = fp_buf + 2 * node * node;

                    for (size_t c = 0; c < node; c++) {
                        double s = 0.0;
                        for (size_t r = 0; r < node; r++) {
                            s += wt[r] * H_buf[r * node + c];
                        }
                        gy_ki[c] = -L0_hk * s;
                    }

                    double sc = 0.0, sp1 = 0.0, sp2 = 0.0;
                    for (size_t r = 0; r < node; r++) {
                        double fycv = 0.0, fyp1v = 0.0, fyp2v = 0.0;
                        for (size_t c = 0; c < node; c++) {
                            const double vc_i = vki[c];
                            fycv += fyc[r * node + c] * vc_i;
                            fyp1v += fyp1[r * node + c] * vc_i;
                            fyp2v += fyp2[r * node + c] * vc_i;
                        }
                        sc += wt[r] * fycv;
                        sp1 += wt[r] * fyp1v;
                        sp2 += wt[r] * fyp2v;
                    }
                    gc_acc += -L0_hk * sc;
                    gp1_acc += -L0_hk * sp1;
                    gp2_acc += -L0_hk * sp2;
                }
            }

            free(H_buf);
            free(fp_buf);
        }

        g_c_out = gc_acc;
        g_p1_out = gp1_acc;
        g_p2_out = gp2_acc;
    }

    // =========================================================================
    // HopfMATest
    // =========================================================================

    HopfMATest::~HopfMATest()
    {
        free(m_V);
        free(m_rhs);
        free(m_sol);
        free(m_phi_tilde);
        free(m_M);
        free(m_dM_dc);
        free(m_dM_dsps);
    }

    void HopfMATest::ensureCapacity(const size_t N_sys, const size_t nblocks, const size_t ncol, const size_t node)
    {
        const size_t N_tot = N_sys + 1;
        if (N_tot > m_cap_N) {
            m_V = (std::complex<double> *)realloc(m_V, N_tot * sizeof(std::complex<double>));
            m_rhs = (std::complex<double> *)realloc(m_rhs, N_tot * sizeof(std::complex<double>));
            m_sol = (std::complex<double> *)realloc(m_sol, N_tot * sizeof(std::complex<double>));
            m_cap_N = N_tot;
        }
        const size_t w_needed = nblocks * ncol * node;
        if (w_needed > m_cap_w) {
            m_phi_tilde = (std::complex<double> *)realloc(m_phi_tilde, w_needed * sizeof(std::complex<double>));
            m_cap_w = w_needed;
        }
        const size_t m2 = node * node;
        if (m2 > m_cap_m) {
            m_M = (double *)realloc(m_M, m2 * sizeof(double));
            m_dM_dc = (double *)realloc(m_dM_dc, m2 * sizeof(double));
            m_dM_dsps = (double *)realloc(m_dM_dsps, m2 * sizeof(double));
            m_cap_m = m2;
        }
    }

    void HopfMATest::evaluate(const TWIST::Collocator &col, const double *Y, const double *p, const double omega, const double bloch_gamma, const std::complex<double> *p_b, const std::complex<double> *q_b, std::complex<double> *psi_out, std::complex<double> *phi_out, std::complex<double> &g_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t N_sys = col.NUnknowns();
        const size_t N_tot = N_sys + 1;

        ensureCapacity(N_sys, nblocks, ncol, node);

        // Border row is q_b^H (conjugate of q_b)
        for (size_t j = 0; j < N_sys; j++) {
            m_V[j] = std::conj(q_b[j]);
        }
        m_V[N_sys] = std::complex<double>(0.0, 0.0);

        int pmask[1] = { -1 };
        if (std::abs(bloch_gamma) > 1e-14) {
            m_bc.makePhaseShift(bloch_gamma, (ptrdiff_t)node, 1, nullptr);
        }
        else {
            m_bc.makePeriodic((ptrdiff_t)node, 1);
        }

        const double L0 = col.unscaledSpatialPeriod();
        const double L_phys = col.spatialPeriod();
        const double sps = (L0 > 0.0) ? (L_phys / L0) : 1.0;
        const auto to_delete = col.indicesToDelete();
        build_mass_matrix_and_derivs((ptrdiff_t)node, to_delete, col.getDiffusion(), L_phys, sps, p[0], m_M, m_dM_dc, m_dM_dsps);

        m_mat.update(col.fjac(), col.pjac(), (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)ncol, 1, L0, col.h(), Y, p, pmask, m_V, &m_bc);
        m_mat.setBorderColumn(0, p_b);

        // Add -i * omega * h[k] * M to each partition (both working and matvec copies)
        const double *h = col.h();
        const double *A_rk = col.colA();
        const double *b_rk = col.colB();
        const ptrdiff_t ldA = m_mat.m_partitions->ldA();
        for (size_t k = 0; k < nblocks; k++) {
            const std::complex<double> mu(0.0, -omega * h[k]);
            add_b_block_to_partition((ptrdiff_t)node, (ptrdiff_t)ncol, (m_mat.m_partitions + k)->A, ldA, mu, m_M, A_rk, b_rk);
            add_b_block_to_partition((ptrdiff_t)node, (ptrdiff_t)ncol, (m_mat.m_partitions_mm + k)->A, ldA, mu, m_M, A_rk, b_rk);
        }

        // Forward solve: [A - i*omega*B, p_b; q_b^H, 0] [psi; g] = e_{N_tot - 1}
        for (size_t j = 0; j < N_tot; j++) {
            m_rhs[j] = std::complex<double>(0.0, 0.0);
        }
        m_rhs[N_tot - 1] = std::complex<double>(1.0, 0.0);

        m_mat.solve(m_rhs, m_sol);
        memcpy(psi_out, m_sol, N_sys * sizeof(std::complex<double>));
        g_out = m_sol[N_tot - 1];

        // Conjugate-transpose solve: [(A - i*omega*B)^H, q_b; p_b^H, 0] [phi; conj(g)] = e_{N_tot - 1}
        m_mat.solveTranspose(m_rhs, m_sol);
        memcpy(phi_out, m_sol, N_sys * sizeof(std::complex<double>));
    }

    void HopfMATest::evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, const double omega, const std::complex<double> *psi, const std::complex<double> *phi, const int p1_idx, const int p2_idx, double *g_Y_re_out, double *g_Y_im_out, std::complex<double> &g_c_out, std::complex<double> &g_omega_out, std::complex<double> &g_p1_out, std::complex<double> &g_p2_out)
    {
        const size_t nnodes = col.getNNodes();
        const size_t nblocks = nnodes - 1;
        const size_t ncol = col.getNStages();
        const size_t node = col.getNode();
        const size_t bsize = (ncol + 1) * node;
        const size_t N_sys = col.NUnknowns();
        const double L0 = col.unscaledSpatialPeriod();
        const double L_phys = col.spatialPeriod();
        const double sps = (L0 > 0.0) ? (L_phys / L0) : 1.0;
        const double *h = col.h();

        ensureCapacity(N_sys, nblocks, ncol, node);
        compute_lumped_adjoint_weights(phi, nblocks, ncol, node, col.colA(), col.colB(), m_phi_tilde);

        const auto to_delete = col.indicesToDelete();
        build_mass_matrix_and_derivs((ptrdiff_t)node, to_delete, col.getDiffusion(), L_phys, sps, p[0], m_M, m_dM_dc, m_dM_dsps);
        const int sps_idx = resolve_sps_param_index(col);

        memset(g_Y_re_out, 0, N_sys * sizeof(double));
        memset(g_Y_im_out, 0, N_sys * sizeof(double));

        const int pmask_grad[3] = { 0, p1_idx, p2_idx };
        double gc_re = 0.0, gc_im = 0.0;
        double gw_re = 0.0, gw_im = 0.0;
        double gp1_re = 0.0, gp1_im = 0.0;
        double gp2_re = 0.0, gp2_im = 0.0;

#pragma omp parallel reduction(+ : gc_re, gc_im, gw_re, gw_im, gp1_re, gp1_im, gp2_re, gp2_im) if (nblocks >= 8)
        {
            double *psi_r = (double *)malloc(node * sizeof(double));
            double *psi_i = (double *)malloc(node * sizeof(double));
            double *Hr = (double *)malloc(node * node * sizeof(double));
            double *Hi = (double *)malloc(node * node * sizeof(double));
            double *fp_buf = (double *)malloc(3 * node * node * sizeof(double));

#pragma omp for schedule(static)
            for (ptrdiff_t k = 0; k < (ptrdiff_t)nblocks; k++) {
                const double hk = h[k];
                const double L0_hk = L0 * hk;

                for (size_t i = 0; i < ncol; i++) {
                    const size_t stage_off = (size_t)k * bsize + (i + 1) * node;
                    const double *yki = &Y[stage_off];
                    const std::complex<double> *psiki = &psi[stage_off];
                    const std::complex<double> *pt = &m_phi_tilde[((size_t)k * ncol + i) * node];
                    double *gy_re = &g_Y_re_out[stage_off];
                    double *gy_im = &g_Y_im_out[stage_off];

                    for (size_t c = 0; c < node; c++) {
                        psi_r[c] = psiki[c].real();
                        psi_i[c] = psiki[c].imag();
                    }

                    derivs.fhess_vec(yki, p, psi_r, Hr);
                    derivs.fhess_vec(yki, p, psi_i, Hi);
                    derivs.fpjac(yki, p, pmask_grad, 3, fp_buf);

                    const double *fyc = fp_buf;
                    const double *fyp1 = fp_buf + node * node;
                    const double *fyp2 = fp_buf + 2 * node * node;

                    for (size_t c = 0; c < node; c++) {
                        double sr = 0.0, si = 0.0;
                        for (size_t r = 0; r < node; r++) {
                            const double pr = pt[r].real();
                            const double pi = pt[r].imag();
                            const double hr = Hr[r * node + c];
                            const double hi = Hi[r * node + c];
                            sr += pr * hr + pi * hi;
                            si += pr * hi - pi * hr;
                        }
                        gy_re[c] = -L0_hk * sr;
                        gy_im[c] = -L0_hk * si;
                    }

                    std::complex<double> acc_b(0.0, 0.0);
                    std::complex<double> acc_c(0.0, 0.0);
                    std::complex<double> acc_p1(0.0, 0.0);
                    std::complex<double> acc_p2(0.0, 0.0);
                    const std::complex<double> neg_iw(0.0, -omega * hk);

                    for (size_t r = 0; r < node; r++) {
                        std::complex<double> mpsi(0.0, 0.0);
                        std::complex<double> dmc_psi(0.0, 0.0);
                        std::complex<double> dms_psi(0.0, 0.0);
                        std::complex<double> fc_psi(0.0, 0.0);
                        std::complex<double> fp1_psi(0.0, 0.0);
                        std::complex<double> fp2_psi(0.0, 0.0);

                        for (size_t c = 0; c < node; c++) {
                            const std::complex<double> pc = psiki[c];
                            mpsi += m_M[c * node + r] * pc;
                            dmc_psi += m_dM_dc[c * node + r] * pc;
                            dms_psi += m_dM_dsps[c * node + r] * pc;
                            fc_psi += fyc[r * node + c] * pc;
                            fp1_psi += fyp1[r * node + c] * pc;
                            fp2_psi += fyp2[r * node + c] * pc;
                        }
                        const std::complex<double> pt_conj = std::conj(pt[r]);
                        acc_b += pt_conj * (hk * mpsi);
                        acc_c += -pt_conj * (L0_hk * fc_psi + neg_iw * dmc_psi);
                        acc_p1 += -pt_conj * (L0_hk * fp1_psi + ((p1_idx == sps_idx) ? (neg_iw * dms_psi) : std::complex<double>(0.0, 0.0)));
                        acc_p2 += -pt_conj * (L0_hk * fp2_psi + ((p2_idx == sps_idx) ? (neg_iw * dms_psi) : std::complex<double>(0.0, 0.0)));
                    }

                    gw_re += -acc_b.imag();
                    gw_im += acc_b.real();
                    gc_re += acc_c.real();
                    gc_im += acc_c.imag();
                    gp1_re += acc_p1.real();
                    gp1_im += acc_p1.imag();
                    gp2_re += acc_p2.real();
                    gp2_im += acc_p2.imag();
                }
            }

            free(psi_r);
            free(psi_i);
            free(Hr);
            free(Hi);
            free(fp_buf);
        }

        g_omega_out = std::complex<double>(gw_re, gw_im);
        g_c_out = std::complex<double>(gc_re, gc_im);
        g_p1_out = std::complex<double>(gp1_re, gp1_im);
        g_p2_out = std::complex<double>(gp2_re, gp2_im);
    }
} // namespace TWIST::Bifurcation
