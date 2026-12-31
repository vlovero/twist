#include "bif_points/bif_curve_solver.h"
#include "bif_points/hopf_point.h"
#include "cli/colors.h"
#include "fmt/core.h"
#include "numpy_like.h"
#include "serialize.h"
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>

namespace TWIST::Bifurcation
{
    namespace
    {
        volatile sig_atomic_t g_twoparam_stop = 0;

        void twoparam_sigint_handler(int)
        {
            g_twoparam_stop = 1;
        }

        void normalize_real_vec(double *v, size_t n)
        {
            const double nrm = norm2(v, n);
            if (nrm > 0.0) {
                const double inv = 1.0 / nrm;
                for (size_t i = 0; i < n; i++) {
                    v[i] *= inv;
                }
            }
        }

        void normalize_complex_vec(std::complex<double> *v, size_t n)
        {
            const double nrm = norm2(v, n);
            if (nrm > 0.0) {
                const double inv = 1.0 / nrm;
                for (size_t i = 0; i < n; i++) {
                    v[i] *= inv;
                }
            }
        }
    } // namespace

    TwoParamBifSolver::~TwoParamBifSolver()
    {
        free(m_X);
        free(m_X_prev);
        free(m_X_trial);
        free(m_tangent);
        free(m_tangent_prev);
        free(m_Y_ref);
        free(m_Yp_ref);
        free(m_phase_row);
        free(m_res);
        free(m_res_trial);
        free(m_dx);
        free(m_yp_tmp);
        free(m_V_newton);
        free(m_gY_re);
        free(m_gY_im);
        free(m_pb);
        free(m_qb);
        free(m_v);
        free(m_w);
        free(m_pb_c);
        free(m_qb_c);
        free(m_psi);
        free(m_phi);
    }

    void TwoParamBifSolver::ensureWorkspace(const size_t N_sys)
    {
        const size_t nparam = (size_t)newtonNParam();
        const size_t N_X = N_sys + nparam;
        const size_t N_real_null = N_sys + 1;

        if (N_X > m_cap_NX) {
            m_X = (double *)realloc(m_X, N_X * sizeof(double));
            m_X_prev = (double *)realloc(m_X_prev, N_X * sizeof(double));
            m_X_trial = (double *)realloc(m_X_trial, N_X * sizeof(double));
            m_tangent = (double *)realloc(m_tangent, N_X * sizeof(double));
            m_tangent_prev = (double *)realloc(m_tangent_prev, N_X * sizeof(double));
            m_res = (double *)realloc(m_res, N_X * sizeof(double));
            m_res_trial = (double *)realloc(m_res_trial, N_X * sizeof(double));
            m_dx = (double *)realloc(m_dx, N_X * sizeof(double));
            m_V_newton = (double *)realloc(m_V_newton, 4 * N_X * sizeof(double));
            m_cap_NX = N_X;
        }
        if (N_real_null > m_cap_Nsys) {
            m_Y_ref = (double *)realloc(m_Y_ref, N_real_null * sizeof(double));
            m_Yp_ref = (double *)realloc(m_Yp_ref, N_real_null * sizeof(double));
            m_phase_row = (double *)realloc(m_phase_row, N_real_null * sizeof(double));
            m_yp_tmp = (double *)realloc(m_yp_tmp, N_real_null * sizeof(double));
            m_gY_re = (double *)realloc(m_gY_re, N_real_null * sizeof(double));
            m_gY_im = (double *)realloc(m_gY_im, N_real_null * sizeof(double));
            m_pb = (double *)realloc(m_pb, N_real_null * sizeof(double));
            m_qb = (double *)realloc(m_qb, N_real_null * sizeof(double));
            m_v = (double *)realloc(m_v, N_real_null * sizeof(double));
            m_w = (double *)realloc(m_w, N_real_null * sizeof(double));
            m_pb_c = (std::complex<double> *)realloc(m_pb_c, N_real_null * sizeof(std::complex<double>));
            m_qb_c = (std::complex<double> *)realloc(m_qb_c, N_real_null * sizeof(std::complex<double>));
            m_psi = (std::complex<double> *)realloc(m_psi, N_real_null * sizeof(std::complex<double>));
            m_phi = (std::complex<double> *)realloc(m_phi, N_real_null * sizeof(std::complex<double>));
            m_cap_Nsys = N_real_null;
        }
    }

    double TwoParamBifSolver::currentWaveSpeed() const
    {
        return m_X[m_col.NUnknowns()];
    }

    double TwoParamBifSolver::currentParam1() const
    {
        const size_t N_sys = m_col.NUnknowns();
        return (m_cfg.type == BifCurveType::hopf) ? m_X[N_sys + 2] : m_X[N_sys + 1];
    }

    double TwoParamBifSolver::currentParam2() const
    {
        const size_t N_sys = m_col.NUnknowns();
        return (m_cfg.type == BifCurveType::hopf) ? m_X[N_sys + 3] : m_X[N_sys + 2];
    }

    void TwoParamBifSolver::syncParamsFromX(const double *X, double *p_out) const
    {
        const size_t N_sys = m_col.NUnknowns();
        memcpy(p_out, m_col.p(), m_col.getNP() * sizeof(double));
        p_out[0] = X[N_sys];
        if (m_cfg.type == BifCurveType::hopf) {
            p_out[m_cfg.param1_idx] = X[N_sys + 2];
            p_out[m_cfg.param2_idx] = X[N_sys + 3];
        }
        else {
            p_out[m_cfg.param1_idx] = X[N_sys + 1];
            p_out[m_cfg.param2_idx] = X[N_sys + 2];
        }
    }

    void TwoParamBifSolver::packCurrentStateIntoX()
    {
        const size_t N_sys = m_col.NUnknowns();
        memcpy(m_X, m_col.y(), N_sys * sizeof(double));
        const double *p = m_col.p();
        m_X[N_sys] = p[0];
        if (m_cfg.type == BifCurveType::hopf) {
            m_X[N_sys + 1] = m_omega;
            m_X[N_sys + 2] = p[m_cfg.param1_idx];
            m_X[N_sys + 3] = p[m_cfg.param2_idx];
        }
        else {
            m_X[N_sys + 1] = p[m_cfg.param1_idx];
            m_X[N_sys + 2] = p[m_cfg.param2_idx];
        }
        memcpy(m_X_prev, m_X, totalUnknowns() * sizeof(double));
    }

    void TwoParamBifSolver::unpackXIntoCollocator(const double *X)
    {
        const size_t N_sys = m_col.NUnknowns();
        memcpy(m_col.y(), X, N_sys * sizeof(double));
        double *p = m_col.p();
        p[0] = X[N_sys];
        if (m_cfg.type == BifCurveType::hopf) {
            m_omega = X[N_sys + 1];
            p[m_cfg.param1_idx] = X[N_sys + 2];
            p[m_cfg.param2_idx] = X[N_sys + 3];
        }
        else {
            p[m_cfg.param1_idx] = X[N_sys + 1];
            p[m_cfg.param2_idx] = X[N_sys + 2];
        }
    }

    void TwoParamBifSolver::refreshPhaseReference()
    {
        const size_t N_sys = m_col.NUnknowns();
        memcpy(m_Y_ref, m_X, N_sys * sizeof(double));
        syncParamsFromX(m_X, m_p_work.data());
        m_col.computeYpPublic(m_Y_ref, m_p_work.data(), m_Yp_ref);
        m_col.computePhaseRow(m_Yp_ref, m_phase_row);
    }

    void TwoParamBifSolver::initializeBorderingVectors(const double omega_init, const std::complex<double> *psi_init)
    {
        const size_t N_sys = m_col.NUnknowns();
        syncParamsFromX(m_X, m_p_work.data());
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 1.0);

        if (m_cfg.type == BifCurveType::fold || m_cfg.type == BifCurveType::branch_point) {
            const size_t N_null = N_sys + 1;
            const double *ns = m_col.nullspace();
            double ns_norm = (ns != nullptr) ? norm2(ns, N_null) : 0.0;
            if (ns_norm > 1e-12 && m_cfg.type == BifCurveType::fold) {
                memcpy(m_qb, ns, N_null * sizeof(double));
                normalize_real_vec(m_qb, N_null);
            }
            else {
                for (size_t i = 0; i < N_null; i++) {
                    m_qb[i] = dist(rng);
                }
                normalize_real_vec(m_qb, N_null);
            }
            for (size_t i = 0; i < N_null; i++) {
                m_pb[i] = dist(rng);
            }
            normalize_real_vec(m_pb, N_null);

            // 5 steps of bordered inverse iteration lock onto exact right and left nullvectors
            double g_val = 0.0;
            for (int it = 0; it < 5; it++) {
                m_fold_test.evaluate(m_col, m_X, m_p_work.data(), m_phase_row, m_pb, m_qb, m_v, m_w, g_val);
                memcpy(m_qb, m_v, N_null * sizeof(double));
                memcpy(m_pb, m_w, N_null * sizeof(double));
                normalize_real_vec(m_qb, N_null);
                normalize_real_vec(m_pb, N_null);
            }
        }
        else if (m_cfg.type == BifCurveType::period_doubling) {
            for (size_t i = 0; i < N_sys; i++) {
                m_pb[i] = dist(rng);
                m_qb[i] = dist(rng);
            }
            normalize_real_vec(m_pb, N_sys);
            normalize_real_vec(m_qb, N_sys);

            double g_val = 0.0;
            for (int it = 0; it < 6; it++) {
                m_pd_test.evaluate(m_col, m_X, m_p_work.data(), m_pb, m_qb, m_v, m_w, g_val);
                memcpy(m_qb, m_v, N_sys * sizeof(double));
                memcpy(m_pb, m_w, N_sys * sizeof(double));
                normalize_real_vec(m_qb, N_sys);
                normalize_real_vec(m_pb, N_sys);
            }
        }
        else if (m_cfg.type == BifCurveType::hopf) {
            m_omega = omega_init;
            if (m_omega <= 0.0 || psi_init == nullptr) {
                // Auto-detect Hopf eigenpair from spectrum
                std::vector<double> alphar, alphai, beta;
                double *V_eig = nullptr;
                m_col.spectrum(alphar, alphai, beta, TWIST::SpectrumStrategy::shiftAndInvert, true, &V_eig, false);
                const size_t N_e = alphar.size();
                const double cutoff = (double)N_e * std::numeric_limits<double>::epsilon();
                size_t best_idx = (size_t)-1;
                double best_abs_re = std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < N_e; i++) {
                    if (std::abs(beta[i]) < cutoff) {
                        continue;
                    }
                    const double re = alphar[i] / beta[i];
                    const double im = alphai[i] / beta[i];
                    if (im > 1e-7 && std::abs(re) < best_abs_re) {
                        best_abs_re = std::abs(re);
                        best_idx = i;
                    }
                }
                if (best_idx == (size_t)-1) {
                    free(V_eig);
                    throw std::runtime_error("Could not locate a Hopf complex conjugate eigenpair in spectrum for two-parameter continuation.");
                }
                if (m_omega <= 0.0) {
                    m_omega = std::abs(alphai[best_idx] / beta[best_idx]);
                }
                if (psi_init == nullptr && V_eig != nullptr && best_idx + 1 < N_e) {
                    // Column-major V_eig from dgeev: col best_idx is Re, col best_idx+1 is Im
                    for (size_t j = 0; j < N_sys; j++) {
                        m_qb_c[j] = std::complex<double>(V_eig[best_idx * N_e + j], V_eig[(best_idx + 1) * N_e + j]);
                    }
                }
                free(V_eig);
            }
            if (psi_init != nullptr) {
                memcpy(m_qb_c, psi_init, N_sys * sizeof(std::complex<double>));
            }
            normalize_complex_vec(m_qb_c, N_sys);
            memcpy(m_pb_c, m_qb_c, N_sys * sizeof(std::complex<double>));

            m_X[N_sys + 1] = m_omega;
            std::complex<double> g_val(0.0, 0.0);
            for (int it = 0; it < 4; it++) {
                m_hopf_test.evaluate(m_col, m_X, m_p_work.data(), m_omega, m_cfg.bloch_gamma, m_pb_c, m_qb_c, m_psi, m_phi, g_val);
                memcpy(m_qb_c, m_psi, N_sys * sizeof(std::complex<double>));
                memcpy(m_pb_c, m_phi, N_sys * sizeof(std::complex<double>));
                normalize_complex_vec(m_qb_c, N_sys);
                normalize_complex_vec(m_pb_c, N_sys);
            }
        }
    }

    void TwoParamBifSolver::refreshBorderingVectors()
    {
        const size_t N_sys = m_col.NUnknowns();
        if (m_cfg.type == BifCurveType::fold || m_cfg.type == BifCurveType::branch_point) {
            const size_t N_null = N_sys + 1;
            const double dot_q = inner(m_qb, m_v, N_null);
            const double dot_p = inner(m_pb, m_w, N_null);
            const double sq = (dot_q < 0.0) ? -1.0 : 1.0;
            const double sp = (dot_p < 0.0) ? -1.0 : 1.0;
            for (size_t i = 0; i < N_null; i++) {
                m_qb[i] = sq * m_v[i];
                m_pb[i] = sp * m_w[i];
            }
            normalize_real_vec(m_qb, N_null);
            normalize_real_vec(m_pb, N_null);
        }
        else if (m_cfg.type == BifCurveType::period_doubling) {
            const double dot_q = inner(m_qb, m_v, N_sys);
            const double dot_p = inner(m_pb, m_w, N_sys);
            const double sq = (dot_q < 0.0) ? -1.0 : 1.0;
            const double sp = (dot_p < 0.0) ? -1.0 : 1.0;
            for (size_t i = 0; i < N_sys; i++) {
                m_qb[i] = sq * m_v[i];
                m_pb[i] = sp * m_w[i];
            }
            normalize_real_vec(m_qb, N_sys);
            normalize_real_vec(m_pb, N_sys);
        }
        else if (m_cfg.type == BifCurveType::hopf) {
            // Phase-align complex bordering vectors to avoid abrupt sign/phase flips
            const std::complex<double> ov_q = inner(m_qb_c, m_psi, N_sys);
            const std::complex<double> ov_p = inner(m_pb_c, m_phi, N_sys);
            const std::complex<double> ph_q = (std::abs(ov_q) > 1e-15) ? (std::conj(ov_q) / std::abs(ov_q)) : std::complex<double>(1.0, 0.0);
            const std::complex<double> ph_p = (std::abs(ov_p) > 1e-15) ? (std::conj(ov_p) / std::abs(ov_p)) : std::complex<double>(1.0, 0.0);
            for (size_t i = 0; i < N_sys; i++) {
                m_qb_c[i] = ph_q * m_psi[i];
                m_pb_c[i] = ph_p * m_phi[i];
            }
            normalize_complex_vec(m_qb_c, N_sys);
            normalize_complex_vec(m_pb_c, N_sys);
        }
    }

    void TwoParamBifSolver::initFromCollocator(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const TwoParamConfig &cfg, const double omega_init, const std::complex<double> *psi_init)
    {
        if (col.isStandingWave()) {
            throw std::runtime_error("Two-parameter bifurcation continuation does not currently support standing-wave (c = 0) branches.");
        }
        if (!derivs.isValid()) {
            throw std::runtime_error("SymbolicSecondDerivs (fpjac, fhess_vec, fcpjac) must all be non-null.");
        }
        if (cfg.param1_idx < 1 || cfg.param2_idx < 1 || cfg.param1_idx == cfg.param2_idx || (size_t)cfg.param1_idx >= col.getNP() || (size_t)cfg.param2_idx >= col.getNP()) {
            throw std::runtime_error(fmt::format("Invalid two-parameter indices (p1={}, p2={}, np={})", cfg.param1_idx, cfg.param2_idx, col.getNP()));
        }

        m_col = col;
        m_derivs = derivs;
        m_cfg = cfg;
        m_omega = omega_init;
        m_has_prev_tangent = false;
        m_has_prev_codim2 = false;
        m_p_work.resize(m_col.getNP());

        ensureWorkspace(m_col.NUnknowns());
        packCurrentStateIntoX();
        refreshPhaseReference();
        initializeBorderingVectors(omega_init, psi_init);
        packCurrentStateIntoX();
    }

    void TwoParamBifSolver::initFromSteadyArchive(const std::string &h5_path, const std::string &branch_path, const int sol_index, const TwoParamConfig &cfg, const std::string &model_name)
    {
        H5::H5File h5_file(h5_path, H5F_ACC_RDONLY);
        TWIST::Collocator col(h5_file, branch_path, sol_index);
        if (col.modelMetadata().name.empty()) {
            const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5_file);
            TWIST::ModelMetadata meta;
            meta.name = ainfo.model_name;
            meta.parameter_set = ainfo.parameter_set;
            meta.continuation_parameter = cfg.param1_name.empty() ? ainfo.continuation_parameter : cfg.param1_name;
            meta.spec_path = model_name.empty() ? ainfo.spec_path : model_name;
            meta.ode_state_names = ainfo.ode_state_names;
            meta.state_names = ainfo.state_names;
            meta.ode_state_indices = ainfo.ode_state_indices;
            meta.param_names = ainfo.param_names;
            meta.transforms = ainfo.transforms;
            col.setModelMetadata(TWIST::complete_model_metadata(meta, meta.name, meta.parameter_set, meta.continuation_parameter, col.getNode(), col.getNP(), col.getDiffusion()));
        }
        SymbolicSecondDerivs derivs = load_symbolic_second_derivs(col.getLibHandle(), model_name);

        double omega_init = 0.0;
        std::vector<std::complex<double>> psi_init;
        if (cfg.type == BifCurveType::hopf) {
            const TWIST::BranchInfo br = TWIST::resolve_branch(h5_file, branch_path.empty() ? std::nullopt : std::optional<std::string>(branch_path));
            H5::Group sols = TWIST::open_solutions_group(h5_file, br);
            H5::Group sg = sols.openGroup(fmt::format("{}", sol_index));
            if (sg.nameExists("hopf_info")) {
                H5::Group hg = sg.openGroup("hopf_info");
                if (hg.attrExists("omega")) {
                    read_attr<double>(hg, "omega", omega_init);
                }
                else if (hg.nameExists("omega")) {
                    deserialize(hg, "omega", omega_init);
                }
                if (hg.nameExists("psi_real") && hg.nameExists("psi_imag")) {
                    double *pr = nullptr;
                    double *pi = nullptr;
                    size_t nr = 0, ni = 0;
                    deserialize(hg, "psi_real", pr, nr);
                    deserialize(hg, "psi_imag", pi, ni);
                    if (nr == col.NUnknowns() && ni == nr) {
                        psi_init.resize(nr);
                        for (size_t j = 0; j < nr; j++) {
                            psi_init[j] = std::complex<double>(pr[j], pi[j]);
                        }
                    }
                    free(pr);
                    free(pi);
                }
            }
        }
        h5_file.close();

        initFromCollocator(col, derivs, cfg, omega_init, psi_init.empty() ? nullptr : psi_init.data());
    }

    void TwoParamBifSolver::resumeFromH5(const std::string &h5_path, const std::string &branch_path, const int sol_index, const TwoParamConfig &cfg, const std::string &model_name)
    {
        H5::H5File h5_file(h5_path, H5F_ACC_RDONLY);
        TWIST::Collocator col(h5_file, branch_path, sol_index);
        SymbolicSecondDerivs derivs = load_symbolic_second_derivs(col.getLibHandle(), model_name);

        const TWIST::BranchInfo br = TWIST::resolve_branch(h5_file, branch_path.empty() ? std::nullopt : std::optional<std::string>(branch_path));
        H5::Group sols = TWIST::open_solutions_group(h5_file, br);
        H5::Group sg = sols.openGroup(fmt::format("{}", sol_index));

        double omega_init = 0.0;
        std::vector<double> vr, vi, wr, wi, tang;
        if (sg.nameExists("bif_info")) {
            H5::Group bg = sg.openGroup("bif_info");
            if (bg.attrExists("omega")) {
                read_attr<double>(bg, "omega", omega_init);
            }
            auto read_vec = [&](const char *name, std::vector<double> &dst) {
                if (bg.nameExists(name)) {
                    double *buf = nullptr;
                    size_t n = 0;
                    deserialize(bg, name, buf, n);
                    dst.assign(buf, buf + n);
                    free(buf);
                }
            };
            read_vec("v_real", vr);
            read_vec("v_imag", vi);
            read_vec("w_real", wr);
            read_vec("w_imag", wi);
            read_vec("tangent", tang);
        }

        // Walk backwards from sol_index - 1 to find the nearest distinct earlier solution
        // (skips duplicate/clamped boundary steps) so we can verify tangent orientation
        // or construct a secant seed if the saved tangent is missing.
        bool has_prev_step = false;
        double prev_c = 0.0, prev_omega = 0.0, prev_p1 = 0.0, prev_p2 = 0.0;
        const double cur_c = col.waveSpeed();
        const double cur_p1 = col.p()[cfg.param1_idx];
        const double cur_p2 = col.p()[cfg.param2_idx];
        for (int prev_idx = sol_index - 1; prev_idx >= 0; prev_idx--) {
            const std::string prev_name = fmt::format("{}", prev_idx);
            if (!sols.nameExists(prev_name)) {
                continue;
            }
            H5::Group psg = sols.openGroup(prev_name);
            double *p_buf = nullptr;
            size_t p_len = 0;
            deserialize(psg, "p", p_buf, p_len);
            if (p_len > (size_t)std::max(cfg.param1_idx, cfg.param2_idx)) {
                const double cand_c = p_buf[0];
                const double cand_p1 = p_buf[cfg.param1_idx];
                const double cand_p2 = p_buf[cfg.param2_idx];
                double cand_omega = omega_init;
                if (psg.nameExists("bif_info")) {
                    H5::Group pbg = psg.openGroup("bif_info");
                    if (pbg.attrExists("omega")) {
                        read_attr<double>(pbg, "omega", cand_omega);
                    }
                }
                const double dist2 = (cur_c - cand_c) * (cur_c - cand_c) + (cur_p1 - cand_p1) * (cur_p1 - cand_p1) + (cur_p2 - cand_p2) * (cur_p2 - cand_p2) + (omega_init - cand_omega) * (omega_init - cand_omega);
                free(p_buf);
                if (dist2 > 1e-12) {
                    prev_c = cand_c;
                    prev_p1 = cand_p1;
                    prev_p2 = cand_p2;
                    prev_omega = cand_omega;
                    has_prev_step = true;
                    break;
                }
            }
            else {
                free(p_buf);
            }
        }
        h5_file.close();

        m_col = col;
        m_derivs = derivs;
        m_cfg = cfg;
        m_omega = omega_init;
        m_has_prev_tangent = false;
        m_has_prev_codim2 = false;
        m_p_work.resize(m_col.getNP());

        const size_t N_sys = m_col.NUnknowns();
        ensureWorkspace(N_sys);
        packCurrentStateIntoX();
        refreshPhaseReference();

        if (m_cfg.type == BifCurveType::hopf && vr.size() == N_sys && vi.size() == N_sys && wr.size() == N_sys && wi.size() == N_sys) {
            for (size_t j = 0; j < N_sys; j++) {
                m_qb_c[j] = std::complex<double>(vr[j], vi[j]);
                m_pb_c[j] = std::complex<double>(wr[j], wi[j]);
            }
            normalize_complex_vec(m_qb_c, N_sys);
            normalize_complex_vec(m_pb_c, N_sys);
        }
        else if ((m_cfg.type == BifCurveType::fold || m_cfg.type == BifCurveType::branch_point) && vr.size() == N_sys + 1 && wr.size() == N_sys + 1) {
            memcpy(m_qb, vr.data(), (N_sys + 1) * sizeof(double));
            memcpy(m_pb, wr.data(), (N_sys + 1) * sizeof(double));
            normalize_real_vec(m_qb, N_sys + 1);
            normalize_real_vec(m_pb, N_sys + 1);
        }
        else if (m_cfg.type == BifCurveType::period_doubling && vr.size() == N_sys && wr.size() == N_sys) {
            memcpy(m_qb, vr.data(), N_sys * sizeof(double));
            memcpy(m_pb, wr.data(), N_sys * sizeof(double));
            normalize_real_vec(m_qb, N_sys);
            normalize_real_vec(m_pb, N_sys);
        }
        else {
            initializeBorderingVectors(omega_init, nullptr);
        }

        const size_t N_X = totalUnknowns();
        if (tang.size() == N_X && norm2(tang.data(), N_X) > 1e-14) {
            memcpy(m_tangent, tang.data(), N_X * sizeof(double));
            normalize_real_vec(m_tangent, N_X);

            // Cross-check saved tangent orientation against the secant (sol_index - 1 -> sol_index)
            if (has_prev_step) {
                const double dc = currentWaveSpeed() - prev_c;
                const double dp1 = currentParam1() - prev_p1;
                const double dp2 = currentParam2() - prev_p2;
                double sec_dot = m_tangent[N_sys] * dc;
                double sec_nrm2 = dc * dc + dp1 * dp1 + dp2 * dp2;
                double tang_nrm2 = m_tangent[N_sys] * m_tangent[N_sys];
                if (m_cfg.type == BifCurveType::hopf) {
                    const double dw = m_omega - prev_omega;
                    sec_dot += m_tangent[N_sys + 1] * dw + m_tangent[N_sys + 2] * dp1 + m_tangent[N_sys + 3] * dp2;
                    sec_nrm2 += dw * dw;
                    tang_nrm2 += m_tangent[N_sys + 1] * m_tangent[N_sys + 1] + m_tangent[N_sys + 2] * m_tangent[N_sys + 2] + m_tangent[N_sys + 3] * m_tangent[N_sys + 3];
                }
                else {
                    sec_dot += m_tangent[N_sys + 1] * dp1 + m_tangent[N_sys + 2] * dp2;
                    tang_nrm2 += m_tangent[N_sys + 1] * m_tangent[N_sys + 1] + m_tangent[N_sys + 2] * m_tangent[N_sys + 2];
                }
                const double thresh = 1e-6 * std::sqrt(sec_nrm2 * tang_nrm2);
                if (sec_dot < -thresh) {
                    for (size_t i = 0; i < N_X; i++) {
                        m_tangent[i] = -m_tangent[i];
                    }
                }
            }
            memcpy(m_tangent_prev, m_tangent, N_X * sizeof(double));
            m_has_prev_tangent = true;
        }
        else if (has_prev_step) {
            // Seed tangent from parameter secant when no saved tangent is present
            memset(m_tangent, 0, N_X * sizeof(double));
            m_tangent[N_sys] = currentWaveSpeed() - prev_c;
            if (m_cfg.type == BifCurveType::hopf) {
                m_tangent[N_sys + 1] = m_omega - prev_omega;
                m_tangent[N_sys + 2] = currentParam1() - prev_p1;
                m_tangent[N_sys + 3] = currentParam2() - prev_p2;
            }
            else {
                m_tangent[N_sys + 1] = currentParam1() - prev_p1;
                m_tangent[N_sys + 2] = currentParam2() - prev_p2;
            }
            if (norm2(m_tangent, N_X) > 1e-14) {
                normalize_real_vec(m_tangent, N_X);
                memcpy(m_tangent_prev, m_tangent, N_X * sizeof(double));
                m_has_prev_tangent = true;
            }
        }
    }

    void TwoParamBifSolver::evaluateResidualAndMA(const double *X, double *res_out, const bool compute_grad, double &g_c_re, double &g_c_im, double &g_w_re, double &g_w_im, double &g_p1_re, double &g_p1_im, double &g_p2_re, double &g_p2_im, double *cusp_out, double *bt_out)
    {
        const size_t N_sys = m_col.NUnknowns();
        syncParamsFromX(X, m_p_work.data());
        // Update m_col.p() temporarily so spatialPeriod() reflects trial sps if sps is a continuation param
        double *col_p = m_col.p();
        const double saved_c = col_p[0];
        const double saved_p1 = col_p[m_cfg.param1_idx];
        const double saved_p2 = col_p[m_cfg.param2_idx];
        memcpy(col_p, m_p_work.data(), m_col.getNP() * sizeof(double));

        // 1. Steady collocation residual + periodic BC + integral phase condition (length N_sys + 1)
        m_col.evaluateSteadyResidual(X, m_Y_ref, m_Yp_ref, m_p_work.data(), res_out, m_yp_tmp);

        g_c_re = g_c_im = g_w_re = g_w_im = g_p1_re = g_p1_im = g_p2_re = g_p2_im = 0.0;

        // 2. Minimally augmented test function g and optional exact symbolic gradient
        if (m_cfg.type == BifCurveType::fold || m_cfg.type == BifCurveType::branch_point) {
            double g_val = 0.0;
            m_fold_test.evaluate(m_col, X, m_p_work.data(), m_phase_row, m_pb, m_qb, m_v, m_w, g_val);
            res_out[N_sys + 1] = g_val;
            res_out[N_sys + 2] = 0.0;
            if (compute_grad) {
                m_fold_test.evaluateGradient(m_col, m_derivs, X, m_p_work.data(), m_v, m_w, m_cfg.param1_idx, m_cfg.param2_idx, m_gY_re, g_c_re, g_p1_re, g_p2_re, cusp_out, bt_out);
            }
        }
        else if (m_cfg.type == BifCurveType::period_doubling) {
            double g_val = 0.0;
            m_pd_test.evaluate(m_col, X, m_p_work.data(), m_pb, m_qb, m_v, m_w, g_val);
            res_out[N_sys + 1] = g_val;
            res_out[N_sys + 2] = 0.0;
            if (compute_grad) {
                m_pd_test.evaluateGradient(m_col, m_derivs, X, m_p_work.data(), m_v, m_w, m_cfg.param1_idx, m_cfg.param2_idx, m_gY_re, g_c_re, g_p1_re, g_p2_re);
            }
        }
        else if (m_cfg.type == BifCurveType::hopf) {
            const double omega_val = X[N_sys + 1];
            std::complex<double> g_val(0.0, 0.0);
            m_hopf_test.evaluate(m_col, X, m_p_work.data(), omega_val, m_cfg.bloch_gamma, m_pb_c, m_qb_c, m_psi, m_phi, g_val);
            res_out[N_sys + 1] = g_val.real();
            res_out[N_sys + 2] = g_val.imag();
            res_out[N_sys + 3] = 0.0;
            if (compute_grad) {
                std::complex<double> gc, gw, gp1, gp2;
                m_hopf_test.evaluateGradient(m_col, m_derivs, X, m_p_work.data(), omega_val, m_psi, m_phi, m_cfg.param1_idx, m_cfg.param2_idx, m_gY_re, m_gY_im, gc, gw, gp1, gp2);
                g_c_re = gc.real();
                g_c_im = gc.imag();
                g_w_re = gw.real();
                g_w_im = gw.imag();
                g_p1_re = gp1.real();
                g_p1_im = gp1.imag();
                g_p2_re = gp2.real();
                g_p2_im = gp2.imag();
            }
        }

        // Restore m_col.p()
        col_p[0] = saved_c;
        col_p[m_cfg.param1_idx] = saved_p1;
        col_p[m_cfg.param2_idx] = saved_p2;
    }

    void TwoParamBifSolver::assembleNewtonMatrix(const double *X, const double *last_row, const double g_c_re, const double g_c_im, const double g_w_re, const double g_w_im, const double g_p1_re, const double g_p1_im, const double g_p2_re, const double g_p2_im)
    {
        const size_t N_sys = m_col.NUnknowns();
        const size_t nparam = (size_t)newtonNParam();
        const size_t N_X = N_sys + nparam;

        syncParamsFromX(X, m_p_work.data());
        m_newton_bc.makePeriodic((ptrdiff_t)m_col.getNode(), (ptrdiff_t)nparam);

        if (m_cfg.type == BifCurveType::hopf) {
            // 4 border rows (column-major 4 x N_X):
            //   row 0: phase_row
            //   row 1: Re(g_H) gradient
            //   row 2: Im(g_H) gradient
            //   row 3: last_row (arclength tangent or fixed-p2)
            for (size_t j = 0; j < N_sys; j++) {
                m_V_newton[4 * j + 0] = m_phase_row[j];
                m_V_newton[4 * j + 1] = m_gY_re[j];
                m_V_newton[4 * j + 2] = m_gY_im[j];
                m_V_newton[4 * j + 3] = last_row[j];
            }
            // Col N_sys + 0 (c)
            m_V_newton[4 * (N_sys + 0) + 0] = 0.0;
            m_V_newton[4 * (N_sys + 0) + 1] = g_c_re;
            m_V_newton[4 * (N_sys + 0) + 2] = g_c_im;
            m_V_newton[4 * (N_sys + 0) + 3] = last_row[N_sys + 0];
            // Col N_sys + 1 (omega)
            m_V_newton[4 * (N_sys + 1) + 0] = 0.0;
            m_V_newton[4 * (N_sys + 1) + 1] = g_w_re;
            m_V_newton[4 * (N_sys + 1) + 2] = g_w_im;
            m_V_newton[4 * (N_sys + 1) + 3] = last_row[N_sys + 1];
            // Col N_sys + 2 (p1)
            m_V_newton[4 * (N_sys + 2) + 0] = 0.0;
            m_V_newton[4 * (N_sys + 2) + 1] = g_p1_re;
            m_V_newton[4 * (N_sys + 2) + 2] = g_p1_im;
            m_V_newton[4 * (N_sys + 2) + 3] = last_row[N_sys + 2];
            // Col N_sys + 3 (p2)
            m_V_newton[4 * (N_sys + 3) + 0] = 0.0;
            m_V_newton[4 * (N_sys + 3) + 1] = g_p2_re;
            m_V_newton[4 * (N_sys + 3) + 2] = g_p2_im;
            m_V_newton[4 * (N_sys + 3) + 3] = last_row[N_sys + 3];

            int pmask[4] = { 0, -1, m_cfg.param1_idx, m_cfg.param2_idx };
            m_newton_mat.update(m_col.fjac(), m_col.pjac(), (ptrdiff_t)m_col.getNNodes(), (ptrdiff_t)m_col.getNode(), (ptrdiff_t)m_col.getNStages(), 4, m_col.unscaledSpatialPeriod(), m_col.h(), X, m_p_work.data(), pmask, m_V_newton, &m_newton_bc);
        }
        else {
            // 3 border rows (column-major 3 x N_X):
            //   row 0: phase_row
            //   row 1: g gradient
            //   row 2: last_row (arclength tangent or fixed-p2)
            for (size_t j = 0; j < N_sys; j++) {
                m_V_newton[3 * j + 0] = m_phase_row[j];
                m_V_newton[3 * j + 1] = m_gY_re[j];
                m_V_newton[3 * j + 2] = last_row[j];
            }
            // Col N_sys + 0 (c)
            m_V_newton[3 * (N_sys + 0) + 0] = 0.0;
            m_V_newton[3 * (N_sys + 0) + 1] = g_c_re;
            m_V_newton[3 * (N_sys + 0) + 2] = last_row[N_sys + 0];
            // Col N_sys + 1 (p1)
            m_V_newton[3 * (N_sys + 1) + 0] = 0.0;
            m_V_newton[3 * (N_sys + 1) + 1] = g_p1_re;
            m_V_newton[3 * (N_sys + 1) + 2] = last_row[N_sys + 1];
            // Col N_sys + 2 (p2)
            m_V_newton[3 * (N_sys + 2) + 0] = 0.0;
            m_V_newton[3 * (N_sys + 2) + 1] = g_p2_re;
            m_V_newton[3 * (N_sys + 2) + 2] = last_row[N_sys + 2];

            int pmask[3] = { 0, m_cfg.param1_idx, m_cfg.param2_idx };
            m_newton_mat.update(m_col.fjac(), m_col.pjac(), (ptrdiff_t)m_col.getNNodes(), (ptrdiff_t)m_col.getNode(), (ptrdiff_t)m_col.getNStages(), 3, m_col.unscaledSpatialPeriod(), m_col.h(), X, m_p_work.data(), pmask, m_V_newton, &m_newton_bc);
        }
        (void)N_X;
    }

    bool TwoParamBifSolver::polishAtFixedParam2(const double tol, const int max_iter)
    {
        const size_t N_X = totalUnknowns();
        const double eff_tol = (tol > 0.0) ? tol : ((double)N_X * std::numeric_limits<double>::epsilon());
        std::vector<double> fixed_row(N_X, 0.0);
        fixed_row[N_X - 1] = 1.0; // delta_p2 = 0

        const double p2_target = m_X[N_X - 1];
        double gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i;

        for (int iter = 0; iter < max_iter; iter++) {
            evaluateResidualAndMA(m_X, m_res, true, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);
            m_res[N_X - 1] = m_X[N_X - 1] - p2_target;
            const double r_norm = norminf(m_res, N_X);
            if (!std::isfinite(r_norm)) {
                return false;
            }
            if (r_norm < eff_tol) {
                unpackXIntoCollocator(m_X);
                memcpy(m_X_prev, m_X, N_X * sizeof(double));
                refreshBorderingVectors();
                return true;
            }

            assembleNewtonMatrix(m_X, fixed_row.data(), gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);
            m_newton_mat.solve(m_res, m_dx);

            double damp = 1.0;
            bool accepted = false;
            while (damp >= m_cfg.min_damp) {
                for (size_t i = 0; i < N_X; i++) {
                    m_X_trial[i] = m_X[i] - damp * m_dx[i];
                }
                if (m_cfg.type == BifCurveType::hopf && m_X_trial[m_col.NUnknowns() + 1] <= 0.0) {
                    damp *= 0.5;
                    continue;
                }
                double dummy = 0.0;
                evaluateResidualAndMA(m_X_trial, m_res_trial, false, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy);
                m_res_trial[N_X - 1] = m_X_trial[N_X - 1] - p2_target;
                const double rt_norm = norminf(m_res_trial, N_X);
                if (std::isfinite(rt_norm) && (rt_norm < r_norm || rt_norm < eff_tol)) {
                    memcpy(m_X, m_X_trial, N_X * sizeof(double));
                    accepted = true;
                    break;
                }
                damp *= 0.5;
            }
            if (!accepted) {
                return false;
            }
            if (norminf(m_dx, N_X) < eff_tol) {
                unpackXIntoCollocator(m_X);
                memcpy(m_X_prev, m_X, N_X * sizeof(double));
                refreshBorderingVectors();
                return true;
            }
        }
        return false;
    }

    bool TwoParamBifSolver::computeTangent(const bool align_with_prev)
    {
        const size_t N_X = totalUnknowns();
        double gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i;
        evaluateResidualAndMA(m_X, m_res, true, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);

        std::vector<double> border_row(N_X, 0.0);
        if (m_has_prev_tangent) {
            memcpy(border_row.data(), m_tangent_prev, N_X * sizeof(double));
        }
        else {
            border_row[N_X - 1] = 1.0; // seed tangent pointing along +p2
        }

        assembleNewtonMatrix(m_X, border_row.data(), gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);

        std::vector<double> rhs(N_X, 0.0);
        rhs[N_X - 1] = 1.0;
        m_newton_mat.solve(rhs.data(), m_tangent);

        double tnorm = norm2(m_tangent, N_X);
        if (!std::isfinite(tnorm) || tnorm < 1e-14) {
            // Retry with p1 coordinate row if curve is vertical in p2
            if (!m_has_prev_tangent) {
                std::fill(border_row.begin(), border_row.end(), 0.0);
                border_row[N_X - 2] = 1.0;
                assembleNewtonMatrix(m_X, border_row.data(), gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);
                m_newton_mat.solve(rhs.data(), m_tangent);
                tnorm = norm2(m_tangent, N_X);
            }
            if (!std::isfinite(tnorm) || tnorm < 1e-14) {
                return false;
            }
        }
        normalize_real_vec(m_tangent, N_X);

        if (align_with_prev && m_has_prev_tangent) {
            if (inner(m_tangent, m_tangent_prev, N_X) < 0.0) {
                for (size_t i = 0; i < N_X; i++) {
                    m_tangent[i] = -m_tangent[i];
                }
            }
        }
        memcpy(m_tangent_prev, m_tangent, N_X * sizeof(double));
        m_has_prev_tangent = true;
        return true;
    }

    void TwoParamBifSolver::flipTangentDirection()
    {
        const size_t N_X = totalUnknowns();
        for (size_t i = 0; i < N_X; i++) {
            m_tangent[i] = -m_tangent[i];
            m_tangent_prev[i] = -m_tangent_prev[i];
        }
    }

    bool TwoParamBifSolver::solveNewtonStep(const double ds, int *out_iters, double *out_damp_avg)
    {
        const size_t N_X = totalUnknowns();
        const size_t N_sys = m_col.NUnknowns();
        const double eff_tol = (m_cfg.solve_tol > 0.0) ? m_cfg.solve_tol : ((double)N_X * std::numeric_limits<double>::epsilon());

        // Predictor: X_0 = X_prev + ds * tangent
        for (size_t i = 0; i < N_X; i++) {
            m_X[i] = m_X_prev[i] + ds * m_tangent[i];
        }
        if (m_cfg.type == BifCurveType::hopf && m_X[N_sys + 1] <= 0.0) {
            m_X[N_sys + 1] = std::max(1e-6, 0.5 * m_X_prev[N_sys + 1]);
        }

        double gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i;
        double damp_sum = 0.0;
        int iters_used = 0;

        for (int iter = 0; iter < m_cfg.max_iter; iter++) {
            iters_used = iter + 1;
            double cusp_val = 0.0, bt_val = 0.0;
            evaluateResidualAndMA(m_X, m_res, true, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i, m_cfg.detect_codim2 ? &cusp_val : nullptr, m_cfg.detect_codim2 ? &bt_val : nullptr);

            // Pseudo-arclength residual: tangent^T (X - X_prev) - ds
            double arc_res = -ds;
            for (size_t i = 0; i < N_X; i++) {
                arc_res += m_tangent[i] * (m_X[i] - m_X_prev[i]);
            }
            m_res[N_X - 1] = arc_res;

            const double r_norm = norminf(m_res, N_X);
            if (!std::isfinite(r_norm)) {
                return false;
            }
            if (r_norm < eff_tol) {
                unpackXIntoCollocator(m_X);
                m_metrics.p1 = currentParam1();
                m_metrics.p2 = currentParam2();
                m_metrics.wave_speed = currentWaveSpeed();
                m_metrics.domain_length = m_col.spatialPeriod();
                m_metrics.norm_l2 = m_col.solutionNorm(false);
                m_metrics.omega = (m_cfg.type == BifCurveType::hopf) ? m_X[N_sys + 1] : 0.0;
                m_metrics.g_abs = (m_cfg.type == BifCurveType::hopf) ? std::hypot(m_res[N_sys + 1], m_res[N_sys + 2]) : std::abs(m_res[N_sys + 1]);
                m_metrics.cusp_coeff = cusp_val;
                m_metrics.bt_coeff = (m_cfg.type == BifCurveType::hopf) ? m_metrics.omega : bt_val;
                if (out_iters) {
                    *out_iters = iters_used;
                }
                if (out_damp_avg) {
                    *out_damp_avg = (iters_used > 1) ? (damp_sum / (double)(iters_used - 1)) : 1.0;
                }
                return true;
            }

            assembleNewtonMatrix(m_X, m_tangent, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i);
            m_newton_mat.solve(m_res, m_dx);

            const double dx_norm = norminf(m_dx, N_X);
            if (!std::isfinite(dx_norm)) {
                return false;
            }

            double damp = 1.0;
            bool accepted = false;
            while (damp >= m_cfg.min_damp) {
                for (size_t i = 0; i < N_X; i++) {
                    m_X_trial[i] = m_X[i] - damp * m_dx[i];
                }
                if (m_cfg.type == BifCurveType::hopf && m_X_trial[N_sys + 1] <= 0.0) {
                    damp *= 0.5;
                    continue;
                }
                double dummy = 0.0;
                evaluateResidualAndMA(m_X_trial, m_res_trial, false, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy);
                double arc_t = -ds;
                for (size_t i = 0; i < N_X; i++) {
                    arc_t += m_tangent[i] * (m_X_trial[i] - m_X_prev[i]);
                }
                m_res_trial[N_X - 1] = arc_t;

                const double rt_norm = norminf(m_res_trial, N_X);
                if (std::isfinite(rt_norm) && (rt_norm < r_norm || rt_norm < eff_tol)) {
                    memcpy(m_X, m_X_trial, N_X * sizeof(double));
                    damp_sum += damp;
                    accepted = true;
                    break;
                }
                damp *= 0.5;
            }

            if (!accepted) {
                return false;
            }
            if (damp * dx_norm < eff_tol && norminf(m_res_trial, N_X) < 100.0 * eff_tol) {
                // Final residual & metric update
                evaluateResidualAndMA(m_X, m_res, m_cfg.detect_codim2, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i, m_cfg.detect_codim2 ? &cusp_val : nullptr, m_cfg.detect_codim2 ? &bt_val : nullptr);
                unpackXIntoCollocator(m_X);
                m_metrics.p1 = currentParam1();
                m_metrics.p2 = currentParam2();
                m_metrics.wave_speed = currentWaveSpeed();
                m_metrics.domain_length = m_col.spatialPeriod();
                m_metrics.norm_l2 = m_col.solutionNorm(false);
                m_metrics.omega = (m_cfg.type == BifCurveType::hopf) ? m_X[N_sys + 1] : 0.0;
                m_metrics.g_abs = (m_cfg.type == BifCurveType::hopf) ? std::hypot(m_res[N_sys + 1], m_res[N_sys + 2]) : std::abs(m_res[N_sys + 1]);
                m_metrics.cusp_coeff = cusp_val;
                m_metrics.bt_coeff = (m_cfg.type == BifCurveType::hopf) ? m_metrics.omega : bt_val;
                if (out_iters) {
                    *out_iters = iters_used;
                }
                if (out_damp_avg) {
                    *out_damp_avg = damp_sum / (double)iters_used;
                }
                return true;
            }
        }
        return false;
    }

    bool TwoParamBifSolver::adaptMesh()
    {
        if (!m_cfg.allow_adapt) {
            return true;
        }
        const size_t N_sys_old = m_col.NUnknowns();
        const size_t nparam = (size_t)newtonNParam();
        const size_t N_X_old = N_sys_old + nparam;
        const size_t node = m_col.getNode();
        const size_t max_nodes = (m_cfg.max_nodes > 0) ? (size_t)m_cfg.max_nodes : (size_t)100000;

        // Snapshot everything for safe rollback if post-adaptation polish fails
        TWIST::Collocator col_backup(m_col);
        std::vector<double> X_bak(m_X, m_X + N_X_old);
        std::vector<double> t_bak(m_tangent, m_tangent + N_X_old);
        std::vector<double> pb_bak, qb_bak;
        std::vector<std::complex<double>> pbc_bak, qbc_bak;
        if (m_cfg.type == BifCurveType::hopf) {
            pbc_bak.assign(m_pb_c, m_pb_c + N_sys_old);
            qbc_bak.assign(m_qb_c, m_qb_c + N_sys_old);
        }
        else {
            const size_t nl = (m_cfg.type == BifCurveType::period_doubling) ? N_sys_old : (N_sys_old + 1);
            pb_bak.assign(m_pb, m_pb + nl);
            qb_bak.assign(m_qb, m_qb + nl);
        }

        auto tc_old = m_col.plottablePoints();
        unpackXIntoCollocator(m_X);
        m_col.adaptGridPublic(m_cfg.solve_geps, (size_t)std::max(2, m_cfg.min_nodes), max_nodes, true);
        auto tc_new = m_col.plottablePoints();
        const size_t N_sys_new = m_col.NUnknowns();
        const size_t N_X_new = N_sys_new + nparam;

        ensureWorkspace(N_sys_new);

        // Unpack adapted Y and restore scalar tail
        memcpy(m_X, m_col.y(), N_sys_new * sizeof(double));
        for (size_t q = 0; q < nparam; q++) {
            m_X[N_sys_new + q] = X_bak[N_sys_old + q];
        }
        memcpy(m_X_prev, m_X, N_X_new * sizeof(double));

        // Interpolate tangent onto new mesh
        interp(m_tangent, tc_new.size(), tc_new.data(), tc_old.data(), t_bak.data(), tc_old.size(), node);
        for (size_t q = 0; q < nparam; q++) {
            m_tangent[N_sys_new + q] = t_bak[N_sys_old + q];
        }
        normalize_real_vec(m_tangent, N_X_new);
        memcpy(m_tangent_prev, m_tangent, N_X_new * sizeof(double));

        // Interpolate bordering vectors onto new mesh
        if (m_cfg.type == BifCurveType::hopf) {
            std::vector<double> old_r(N_sys_old), old_i(N_sys_old), new_r(N_sys_new), new_i(N_sys_new);
            for (size_t j = 0; j < N_sys_old; j++) {
                old_r[j] = pbc_bak[j].real();
                old_i[j] = pbc_bak[j].imag();
            }
            interp(new_r.data(), tc_new.size(), tc_new.data(), tc_old.data(), old_r.data(), tc_old.size(), node);
            interp(new_i.data(), tc_new.size(), tc_new.data(), tc_old.data(), old_i.data(), tc_old.size(), node);
            for (size_t j = 0; j < N_sys_new; j++) {
                m_pb_c[j] = std::complex<double>(new_r[j], new_i[j]);
            }
            for (size_t j = 0; j < N_sys_old; j++) {
                old_r[j] = qbc_bak[j].real();
                old_i[j] = qbc_bak[j].imag();
            }
            interp(new_r.data(), tc_new.size(), tc_new.data(), tc_old.data(), old_r.data(), tc_old.size(), node);
            interp(new_i.data(), tc_new.size(), tc_new.data(), tc_old.data(), old_i.data(), tc_old.size(), node);
            for (size_t j = 0; j < N_sys_new; j++) {
                m_qb_c[j] = std::complex<double>(new_r[j], new_i[j]);
            }
            normalize_complex_vec(m_pb_c, N_sys_new);
            normalize_complex_vec(m_qb_c, N_sys_new);
        }
        else {
            interp(m_pb, tc_new.size(), tc_new.data(), tc_old.data(), pb_bak.data(), tc_old.size(), node);
            interp(m_qb, tc_new.size(), tc_new.data(), tc_old.data(), qb_bak.data(), tc_old.size(), node);
            if (m_cfg.type == BifCurveType::fold || m_cfg.type == BifCurveType::branch_point) {
                m_pb[N_sys_new] = pb_bak[N_sys_old];
                m_qb[N_sys_new] = qb_bak[N_sys_old];
                normalize_real_vec(m_pb, N_sys_new + 1);
                normalize_real_vec(m_qb, N_sys_new + 1);
            }
            else {
                normalize_real_vec(m_pb, N_sys_new);
                normalize_real_vec(m_qb, N_sys_new);
            }
        }

        refreshPhaseReference();

        if (!solveNewtonStep(0.0)) {
            // Roll back cleanly to pre-adaptation grid
            m_col = col_backup;
            ensureWorkspace(N_sys_old);
            memcpy(m_X, X_bak.data(), N_X_old * sizeof(double));
            memcpy(m_X_prev, X_bak.data(), N_X_old * sizeof(double));
            memcpy(m_tangent, t_bak.data(), N_X_old * sizeof(double));
            memcpy(m_tangent_prev, t_bak.data(), N_X_old * sizeof(double));
            if (m_cfg.type == BifCurveType::hopf) {
                memcpy(m_pb_c, pbc_bak.data(), N_sys_old * sizeof(std::complex<double>));
                memcpy(m_qb_c, qbc_bak.data(), N_sys_old * sizeof(std::complex<double>));
            }
            else {
                memcpy(m_pb, pb_bak.data(), pb_bak.size() * sizeof(double));
                memcpy(m_qb, qb_bak.data(), qb_bak.size() * sizeof(double));
            }
            refreshPhaseReference();
            return false;
        }

        memcpy(m_X_prev, m_X, N_X_new * sizeof(double));
        // Preserve orientation of left nullvector w (m_pb) across mesh adaptation so
        // codim-2 test functions (cusp, bt) never undergo spurious sign flips at ds = 0.
        if (m_has_prev_codim2 && m_cfg.type == BifCurveType::fold) {
            const bool bt_flipped = (std::abs(m_prev_bt) > 1e-10 && m_prev_bt * m_metrics.bt_coeff < 0.0);
            const bool cusp_flipped = (std::abs(m_prev_bt) <= 1e-10 && std::abs(m_prev_cusp) > 1e-10 && m_prev_cusp * m_metrics.cusp_coeff < 0.0);
            if (bt_flipped || cusp_flipped) {
                for (size_t i = 0; i < N_sys_new + 1; i++) {
                    m_w[i] = -m_w[i];
                    m_pb[i] = -m_pb[i];
                }
                m_metrics.bt_coeff = -m_metrics.bt_coeff;
                m_metrics.cusp_coeff = -m_metrics.cusp_coeff;
            }
            m_prev_bt = m_metrics.bt_coeff;
            m_prev_cusp = m_metrics.cusp_coeff;
        }
        refreshBorderingVectors();
        refreshPhaseReference();
        computeTangent(true);
        return true;
    }

    bool TwoParamBifSolver::isInsideBox(const double *X) const
    {
        const size_t N_sys = m_col.NUnknowns();
        const double p1 = (m_cfg.type == BifCurveType::hopf) ? X[N_sys + 2] : X[N_sys + 1];
        const double p2 = (m_cfg.type == BifCurveType::hopf) ? X[N_sys + 3] : X[N_sys + 2];
        return (p1 >= m_cfg.p1min) && (p1 <= m_cfg.p1max) && (p2 >= m_cfg.p2min) && (p2 <= m_cfg.p2max);
    }

    void TwoParamBifSolver::updateCodim2Flags(const double cusp_val, const double bt_val)
    {
        m_metrics.codim2_type = SolutionTypes::regular;
        if (!m_cfg.detect_codim2) {
            return;
        }
        const double cur_c = currentWaveSpeed();
        if (m_has_prev_codim2) {
            if (m_cfg.type == BifCurveType::fold) {
                if (m_prev_cusp * cusp_val < 0.0) {
                    m_metrics.codim2_type = SolutionTypes::cusp;
                }
                else if (m_prev_bt * bt_val < 0.0) {
                    m_metrics.codim2_type = SolutionTypes::bogdanovTakens;
                }
                else if (m_prev_c * cur_c < 0.0) {
                    m_metrics.codim2_type = SolutionTypes::standingWave;
                }
            }
            else if (m_cfg.type == BifCurveType::hopf) {
                if (m_metrics.omega < 1e-4) {
                    m_metrics.codim2_type = SolutionTypes::bogdanovTakens;
                }
                else if (m_prev_c * cur_c < 0.0) {
                    m_metrics.codim2_type = SolutionTypes::standingWave;
                }
            }
        }
        m_prev_cusp = cusp_val;
        m_prev_bt = bt_val;
        m_prev_c = cur_c;
        m_has_prev_codim2 = true;
    }

    void TwoParamBifSolver::writeSolutionToH5(H5::H5File &file, H5::Group &branch_grp, const int sol_idx, const bool append_summary) const
    {
        H5::Group sols_grp = branch_grp.openGroup("solutions");
        const std::string sol_name = fmt::format("{}", sol_idx);
        if (sols_grp.nameExists(sol_name)) {
            sols_grp.unlink(sol_name);
        }
        H5::Group sg = sols_grp.createGroup(sol_name);

        const size_t nnodes = m_col.getNNodes();
        const size_t node = m_col.getNode();
        const size_t nstages = m_col.getNStages();
        const size_t N_sys = m_col.NUnknowns();
        const size_t npts = (nnodes - 1) * (nstages + 1) + 1;
        const size_t np = m_col.getNP();

        std::vector<double> x_phys;
        TWIST::reconstruct_collocation_grid(m_col.t(), nnodes, nstages, m_metrics.domain_length, x_phys);

        ::serialize<double, 1>(sg, "x", x_phys.data(), { (hsize_t)x_phys.size() });
        ::serialize<double, 2>(sg, "u", m_col.y(), { (hsize_t)npts, (hsize_t)node });
        ::serialize<double, 1>(sg, "p", m_col.p(), { (hsize_t)np });

        H5::Group solver_grp = sg.createGroup("solver");
        ::serialize<double, 1>(solver_grp, "t", m_col.t(), { (hsize_t)nnodes });
        ::serialize<double, 1>(solver_grp, "h", m_col.h(), { (hsize_t)(nnodes - 1) });
        const size_t N_col = N_sys + 2;
        std::vector<double> zeros_col(N_col, 0.0);
        std::vector<double> state_col(N_col, 0.0);
        memcpy(state_col.data(), m_col.y(), N_sys * sizeof(double));
        state_col[N_sys] = m_metrics.wave_speed;
        state_col[N_sys + 1] = m_metrics.p1;
        ::serialize<double, 1>(solver_grp, "state_prev", state_col.data(), { (hsize_t)N_col });
        ::serialize<double, 1>(solver_grp, "state_next", state_col.data(), { (hsize_t)N_col });
        ::serialize<double, 1>(solver_grp, "nullspacev", zeros_col.data(), { (hsize_t)N_col });
        std::vector<double> yp_col(N_col, 0.0);
        memcpy(yp_col.data(), m_Yp_ref, N_sys * sizeof(double));
        ::serialize<double, 1>(solver_grp, "ypold", yp_col.data(), { (hsize_t)N_col });

        // Persist exact nullvectors, omega, and tangent for seamless --resume
        H5::Group bif_grp = sg.createGroup("bif_info");
        write_attr<double>(bif_grp, "omega", m_metrics.omega);
        write_attr<double>(bif_grp, "g_abs", m_metrics.g_abs);
        write_attr<double>(bif_grp, "cusp_coeff", m_metrics.cusp_coeff);
        write_attr<double>(bif_grp, "bt_coeff", m_metrics.bt_coeff);
        ::serialize<double, 1>(bif_grp, "tangent", m_tangent, { (hsize_t)totalUnknowns() });
        if (m_cfg.type == BifCurveType::hopf) {
            std::vector<double> vr(N_sys), vi(N_sys), wr(N_sys), wi(N_sys);
            for (size_t j = 0; j < N_sys; j++) {
                vr[j] = m_psi[j].real();
                vi[j] = m_psi[j].imag();
                wr[j] = m_phi[j].real();
                wi[j] = m_phi[j].imag();
            }
            ::serialize<double, 1>(bif_grp, "v_real", vr.data(), { (hsize_t)N_sys });
            ::serialize<double, 1>(bif_grp, "v_imag", vi.data(), { (hsize_t)N_sys });
            ::serialize<double, 1>(bif_grp, "w_real", wr.data(), { (hsize_t)N_sys });
            ::serialize<double, 1>(bif_grp, "w_imag", wi.data(), { (hsize_t)N_sys });
        }
        else {
            const size_t nl = (m_cfg.type == BifCurveType::period_doubling) ? N_sys : (N_sys + 1);
            ::serialize<double, 1>(bif_grp, "v_real", m_v, { (hsize_t)nl });
            ::serialize<double, 1>(bif_grp, "w_real", m_w, { (hsize_t)nl });
        }

        write_attr<size_t>(sg, "nnodes", nnodes);
        write_attr_str(sg, "solution_type", TWIST::solution_type_name(m_metrics.codim2_type));
        write_attr<uint64_t>(sg, "solution_type_id", (uint64_t)m_metrics.codim2_type);
        write_attr<double>(sg, "parameter", m_metrics.p1);
        write_attr<double>(sg, "parameter2", m_metrics.p2);
        write_attr<double>(sg, "wave_speed", m_metrics.wave_speed);
        write_attr<double>(sg, "domain_length", m_metrics.domain_length);
        write_attr<double>(sg, "norm_l2", m_metrics.norm_l2);
        write_attr<double>(sg, "omega", m_metrics.omega);

        if (append_summary) {
            TWIST::BranchSummaryStep step;
            step.parameter = m_metrics.p1;
            step.parameter2 = m_metrics.p2;
            step.wave_speed = m_metrics.wave_speed;
            step.domain_length = m_metrics.domain_length;
            step.norm_l2 = m_metrics.norm_l2;
            step.solution_type = (int)m_metrics.codim2_type;
            step.n_unstable = -1;
            step.p = m_col.p();
            step.omega = m_metrics.omega;
            step.g_abs = m_metrics.g_abs;
            TWIST::append_v2_branch_summary(branch_grp, TWIST::BranchType::bifurcation_2p, step, np);
        }
        (void)file;
    }

    int TwoParamBifSolver::runContinuation(const std::string &out_filepath, const std::string &branch_name, const std::string &parent_branch, const int parent_index, const std::string &source_file, TWIST::RunObserver *observer, const bool append_to_existing)
    {
        g_twoparam_stop = 0;
        void (*prev_handler)(int) = nullptr;
        if (observer == nullptr) {
            prev_handler = signal(SIGINT, twoparam_sigint_handler);
        }

        // Open or create v2 HDF5 archive
        std::filesystem::path fpath(out_filepath);
        if (fpath.has_parent_path()) {
            std::filesystem::create_directories(fpath.parent_path());
        }

        const bool file_exists = std::filesystem::exists(out_filepath);
        H5::H5File h5_file(out_filepath, file_exists ? H5F_ACC_RDWR : H5F_ACC_TRUNC);
        if (!file_exists) {
            TWIST::ModelMetadata meta = m_col.modelMetadata();
            if (meta.continuation_parameter.empty()) {
                meta.continuation_parameter = m_cfg.param1_name;
            }
            TWIST::init_v2_file_header(h5_file, meta, TWIST::FileType::bifurcation_continuation, m_col.getNode(), m_col.getNP(), m_col.getDiffusion(), m_col.unscaledSpatialPeriod(), m_cfg.param1_idx);
        }

        H5::Group branch_grp;
        int sol_idx = 0;
        const std::string br_path = fmt::format("branches/{}", branch_name);
        if (append_to_existing && h5_file.nameExists(br_path)) {
            branch_grp = h5_file.openGroup(br_path);
            size_t nsol = 0;
            if (branch_grp.attrExists("nsolutions")) {
                read_attr<size_t>(branch_grp, "nsolutions", nsol);
            }
            sol_idx = (int)nsol;
        }
        else {
            const std::string final_br = TWIST::allocate_unique_branch_name(h5_file, branch_name, TWIST::BranchType::bifurcation_2p);
            int pmask_br[2] = { 0, m_cfg.param1_idx };
            branch_grp = TWIST::init_v2_branch_group(h5_file, final_br, TWIST::BranchType::bifurcation_2p, m_col.getNStages(), m_col.colP(), pmask_br, m_col.getNP(), parent_branch, parent_index);
            write_attr_str(branch_grp, "bifurcation_type", bif_curve_type_name(m_cfg.type));
            write_attr_str(branch_grp, "parameter1_name", m_cfg.param1_name);
            write_attr_str(branch_grp, "parameter2_name", m_cfg.param2_name);
            write_attr<int>(branch_grp, "parameter1_idx", m_cfg.param1_idx);
            write_attr<int>(branch_grp, "parameter2_idx", m_cfg.param2_idx);
            write_attr<double>(branch_grp, "bloch_gamma", m_cfg.bloch_gamma);
            if (!source_file.empty()) {
                write_attr_str(branch_grp, "source_file", source_file);
            }
            sol_idx = 0;
        }

        // Write initial point (sol_idx == 0) if starting a fresh branch
        int accepted_count = 0;
        if (!append_to_existing) {
            double gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i;
            double cusp_v = 0.0, bt_v = 0.0;
            evaluateResidualAndMA(m_X, m_res, m_cfg.detect_codim2, gc_r, gc_i, gw_r, gw_i, gp1_r, gp1_i, gp2_r, gp2_i, m_cfg.detect_codim2 ? &cusp_v : nullptr, m_cfg.detect_codim2 ? &bt_v : nullptr);
            const size_t N_sys = m_col.NUnknowns();
            m_metrics.p1 = currentParam1();
            m_metrics.p2 = currentParam2();
            m_metrics.wave_speed = currentWaveSpeed();
            m_metrics.domain_length = m_col.spatialPeriod();
            m_metrics.norm_l2 = m_col.solutionNorm(false);
            m_metrics.omega = (m_cfg.type == BifCurveType::hopf) ? m_X[N_sys + 1] : 0.0;
            m_metrics.g_abs = (m_cfg.type == BifCurveType::hopf) ? std::hypot(m_res[N_sys + 1], m_res[N_sys + 2]) : std::abs(m_res[N_sys + 1]);
            m_metrics.cusp_coeff = cusp_v;
            m_metrics.bt_coeff = (m_cfg.type == BifCurveType::hopf) ? m_metrics.omega : bt_v;
            updateCodim2Flags(cusp_v, bt_v);
            writeSolutionToH5(h5_file, branch_grp, sol_idx++, true);
            accepted_count++;
            if (observer) {
                TWIST::LiveStepEvent pt;
                pt.step_index = sol_idx - 1;
                pt.branch_type = TWIST::BranchType::bifurcation_2p;
                pt.parameter = m_metrics.p1;
                pt.parameter2 = m_metrics.p2;
                pt.wave_speed = m_metrics.wave_speed;
                pt.domain_length = m_metrics.domain_length;
                pt.norm_l2 = m_metrics.norm_l2;
                pt.omega = m_metrics.omega;
                pt.nnodes = m_col.getNNodes();
                observer->onStep(pt);
            }
        }

        double ds = std::abs(m_cfg.ds);
        const double dsmin = std::abs(m_cfg.dsmin);
        const double dsmax = std::abs(m_cfg.dsmax);
        int consec_failures = 0;

        if (!m_cfg.quiet) {
            fmt::println(COLOR_CYAN "Two-parameter {} continuation: {} in [{:.4g}, {:.4g}], {} in [{:.4g}, {:.4g}]" COLOR_RESET, bif_curve_type_name(m_cfg.type), m_cfg.param1_name, m_cfg.p1min, m_cfg.p1max, m_cfg.param2_name, m_cfg.p2min, m_cfg.p2max);
        }

        for (int step = 0; step < m_cfg.max_steps; step++) {
            if (g_twoparam_stop || (observer && observer->shouldStop())) {
                if (!m_cfg.quiet) {
                    fmt::println(COLOR_YELLOW "Two-parameter continuation interrupted cleanly after {} accepted steps." COLOR_RESET, accepted_count);
                }
                break;
            }

            // For Hopf curves approaching Bogdanov-Takens (omega -> 0), prevent the predictor
            // from stepping past omega = 0 and jumping onto the spurious omega = 0 Fold manifold.
            if (m_cfg.type == BifCurveType::hopf) {
                const size_t N_sys = m_col.NUnknowns();
                const double omega_prev = m_X_prev[N_sys + 1];
                const double omega_pred = omega_prev + ds * m_tangent[N_sys + 1];
                if (omega_pred <= 0.25 * omega_prev && ds > dsmin) {
                    ds = std::max(dsmin, 0.5 * ds);
                    continue;
                }
            }

            int iters = 0;
            double damp_avg = 1.0;
            const bool ok = solveNewtonStep(ds, &iters, &damp_avg);
            if (!ok) {
                memcpy(m_X, m_X_prev, totalUnknowns() * sizeof(double));
                ds *= 0.5;
                consec_failures++;
                if (ds < dsmin || consec_failures > 12) {
                    if (!m_cfg.quiet) {
                        fmt::println(COLOR_YELLOW "Stopping two-parameter continuation: Newton failed at ds={:.3e}." COLOR_RESET, ds);
                    }
                    break;
                }
                continue;
            }

            // Reject Hopf steps that dropped omega precipitously (risk of landing on omega=0 fold curve)
            if (m_cfg.type == BifCurveType::hopf) {
                const double omega_prev = m_X_prev[m_col.NUnknowns() + 1];
                if (m_metrics.omega < 0.35 * omega_prev && ds > dsmin && (m_metrics.omega < 5e-4 || ds > 5e-4)) {
                    memcpy(m_X, m_X_prev, totalUnknowns() * sizeof(double));
                    unpackXIntoCollocator(m_X_prev);
                    ds = std::max(dsmin, 0.5 * ds);
                    continue;
                }
            }

            consec_failures = 0;

            // Speed sign-change guard
            if (!m_cfg.allow_speed_sign_change && m_has_prev_codim2 && (m_prev_c * m_metrics.wave_speed <= 0.0)) {
                if (!m_cfg.quiet) {
                    fmt::println(COLOR_YELLOW "Stopping two-parameter continuation: wave speed crossed zero (c={:.4e}). Pass --allow-speed-sign-change to continue past c=0." COLOR_RESET, m_metrics.wave_speed);
                }
                break;
            }

            // On Fold curves, refine exact codimension-2 points (BT or Cusp) via secant/bisection on [0, ds]
            bool located_fold_codim2 = false;
            if (m_cfg.detect_codim2 && m_has_prev_codim2 && m_cfg.type == BifCurveType::fold) {
                const bool bt_cross = (m_prev_bt * m_metrics.bt_coeff < 0.0);
                const bool cusp_cross = (m_prev_cusp * m_metrics.cusp_coeff < 0.0);
                if (bt_cross || cusp_cross) {
                    const SolutionTypes target_type = cusp_cross ? SolutionTypes::cusp : SolutionTypes::bogdanovTakens;
                    const double f0 = cusp_cross ? m_prev_cusp : m_prev_bt;
                    const double f1 = cusp_cross ? m_metrics.cusp_coeff : m_metrics.bt_coeff;
                    const size_t N_X = totalUnknowns();
                    std::vector<double> X_end(m_X, m_X + N_X);
                    const TwoParamStepMetrics metrics_end = m_metrics;

                    double lo = 0.0, hi = ds;
                    double f_lo = f0, f_hi = f1;
                    bool have_best = false;
                    std::vector<double> X_best;
                    TwoParamStepMetrics metrics_best{};
                    double best_abs = std::min(std::abs(f0), std::abs(f1));

                    for (int bi = 0; bi < 16; bi++) {
                        double mid = 0.5 * (lo + hi);
                        if (std::abs(f_hi - f_lo) > 1e-15) {
                            const double sec = lo - f_lo * (hi - lo) / (f_hi - f_lo);
                            const double margin = 0.1 * (hi - lo);
                            if (sec > lo + margin && sec < hi - margin) {
                                mid = sec;
                            }
                        }
                        if (!solveNewtonStep(mid)) {
                            mid = 0.5 * (lo + hi);
                            if (!solveNewtonStep(mid)) {
                                break;
                            }
                        }
                        const double f_mid = cusp_cross ? m_metrics.cusp_coeff : m_metrics.bt_coeff;
                        if (std::abs(f_mid) < best_abs || !have_best) {
                            best_abs = std::abs(f_mid);
                            X_best.assign(m_X, m_X + N_X);
                            metrics_best = m_metrics;
                            have_best = true;
                        }
                        if (f_lo * f_mid <= 0.0) {
                            hi = mid;
                            f_hi = f_mid;
                        }
                        else {
                            lo = mid;
                            f_lo = f_mid;
                        }
                        if (best_abs <= 1e-8 * std::max(std::abs(f0), std::abs(f1)) || (hi - lo) <= 1e-7 * ds) {
                            break;
                        }
                    }

                    const double min_end_abs = std::min(std::abs(f0), std::abs(f1));
                    if (have_best && (best_abs < 1e-6 || best_abs < 0.1 * min_end_abs)) {
                        memcpy(m_X, X_best.data(), N_X * sizeof(double));
                        unpackXIntoCollocator(m_X);
                        m_metrics = metrics_best;
                        m_metrics.codim2_type = target_type;
                        writeSolutionToH5(h5_file, branch_grp, sol_idx++, true);
                        accepted_count++;
                        located_fold_codim2 = true;
                        if (!m_cfg.quiet) {
                            fmt::println(COLOR_MAGENTA "  step {:4d}: {}={: .6g}, {}={: .6g}, c={: .5g}, |g|={:.2e}, bt={:+.3e} (nodes={})  [{}]" COLOR_RESET, accepted_count, m_cfg.param1_name, m_metrics.p1, m_cfg.param2_name, m_metrics.p2, m_metrics.wave_speed, m_metrics.g_abs, m_metrics.bt_coeff, m_col.getNNodes(), TWIST::solution_type_name(target_type));
                        }
                        if (observer) {
                            TWIST::LiveStepEvent pt;
                            pt.step_index = sol_idx - 1;
                            pt.branch_type = TWIST::BranchType::bifurcation_2p;
                            pt.parameter = m_metrics.p1;
                            pt.parameter2 = m_metrics.p2;
                            pt.wave_speed = m_metrics.wave_speed;
                            pt.domain_length = m_metrics.domain_length;
                            pt.norm_l2 = m_metrics.norm_l2;
                            pt.omega = m_metrics.omega;
                            pt.ds = ds;
                            pt.nnodes = m_col.getNNodes();
                            observer->onStep(pt);
                        }
                    }

                    // Restore original post-step iterate so continuation proceeds smoothly past the codim-2 point
                    memcpy(m_X, X_end.data(), N_X * sizeof(double));
                    unpackXIntoCollocator(m_X);
                    m_metrics = metrics_end;
                    m_metrics.codim2_type = SolutionTypes::regular;
                }
            }

            if (located_fold_codim2) {
                m_prev_cusp = m_metrics.cusp_coeff;
                m_prev_bt = m_metrics.bt_coeff;
                m_prev_c = currentWaveSpeed();
                m_has_prev_codim2 = true;
            }
            else {
                updateCodim2Flags(m_metrics.cusp_coeff, m_metrics.bt_coeff);
            }

            // Accept step
            memcpy(m_X_prev, m_X, totalUnknowns() * sizeof(double));
            refreshBorderingVectors();
            refreshPhaseReference();
            if (!computeTangent(true)) {
                if (!m_cfg.quiet) {
                    fmt::println(COLOR_YELLOW "Stopping two-parameter continuation: tangent computation failed." COLOR_RESET);
                }
                break;
            }

            // Periodic spatial mesh adaptation (every 4 steps)
            if (m_cfg.allow_adapt && ((accepted_count % 4) == 0)) {
                adaptMesh();
            }

            writeSolutionToH5(h5_file, branch_grp, sol_idx++, true);
            accepted_count++;

            if (!m_cfg.quiet && (m_cfg.verbose || (accepted_count % 10 == 0) || m_metrics.codim2_type != SolutionTypes::regular)) {
                const std::string c2_tag = (m_metrics.codim2_type != SolutionTypes::regular) ? fmt::format("  [{}]", TWIST::solution_type_name(m_metrics.codim2_type)) : "";
                if (m_cfg.type == BifCurveType::hopf) {
                    fmt::println("  step {:4d}: {}={: .6g}, {}={: .6g}, c={: .5g}, omega={:.5g}, |g|={:.2e}, it={} (nodes={}){}", accepted_count, m_cfg.param1_name, m_metrics.p1, m_cfg.param2_name, m_metrics.p2, m_metrics.wave_speed, m_metrics.omega, m_metrics.g_abs, iters, m_col.getNNodes(), c2_tag);
                }
                else {
                    fmt::println("  step {:4d}: {}={: .6g}, {}={: .6g}, c={: .5g}, |g|={:.2e}, bt={:+.3e}, it={} (nodes={}){}", accepted_count, m_cfg.param1_name, m_metrics.p1, m_cfg.param2_name, m_metrics.p2, m_metrics.wave_speed, m_metrics.g_abs, m_metrics.bt_coeff, iters, m_col.getNNodes(), c2_tag);
                }
            }

            if (observer) {
                TWIST::LiveStepEvent pt;
                pt.step_index = sol_idx - 1;
                pt.branch_type = TWIST::BranchType::bifurcation_2p;
                pt.parameter = m_metrics.p1;
                pt.parameter2 = m_metrics.p2;
                pt.wave_speed = m_metrics.wave_speed;
                pt.domain_length = m_metrics.domain_length;
                pt.norm_l2 = m_metrics.norm_l2;
                pt.omega = m_metrics.omega;
                pt.ds = ds;
                pt.nnodes = m_col.getNNodes();
                observer->onStep(pt);
            }

            if (m_cfg.type == BifCurveType::hopf && m_metrics.omega < 1e-4) {
                if (!m_cfg.quiet) {
                    fmt::println(COLOR_MAGENTA "Detected Bogdanov-Takens limit (omega -> 0) at {}={:.6g}, {}={:.6g}." COLOR_RESET, m_cfg.param1_name, m_metrics.p1, m_cfg.param2_name, m_metrics.p2);
                }
                break;
            }

            if (!isInsideBox(m_X)) {
                if (!m_cfg.quiet) {
                    fmt::println("Reached parameter box boundary at {}={:.6g}, {}={:.6g}.", m_cfg.param1_name, m_metrics.p1, m_cfg.param2_name, m_metrics.p2);
                }
                break;
            }

            // Properly oriented step-size adaptation (grow on fast undamped convergence, shrink on slow/damped)
            double factor = 1.0;
            if (iters <= 4 && damp_avg > 0.9) {
                factor = 1.3;
            }
            else if (iters >= 10 || damp_avg < 0.5) {
                factor = 0.6;
            }
            ds = std::clamp(ds * factor, dsmin, dsmax);
        }

        h5_file.flush(H5F_SCOPE_GLOBAL);
        h5_file.close();
        TWIST::append_v2_history(out_filepath);

        if (observer == nullptr) {
            signal(SIGINT, prev_handler);
        }
        return accepted_count;
    }
} // namespace TWIST::Bifurcation
