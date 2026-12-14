#include "pulse/pulse_collocator.h"

#ifdef TWIST_INCLUDE_TRAVELING_PULSE

#include "cli/colors.h"
#include "continuation.h"
#include "fmt/core.h"
#include "libloader.h"
#include "linalg.h"
#include "modulating/spatial_slice.h"
#include "numpy_like.h"
#include "preprocess/preprocess.h"
#include "preprocess/radau_ivp_init.h"
#include "serialize.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace TWIST::Pulse
{
    namespace
    {
        volatile sig_atomic_t pulse_sigint_received = 0;

        void pulse_sigint_handler(int)
        {
            pulse_sigint_received = 1;
        }

        template <typename EvalFn>
        PulseCollocator build_pulse_from_dae_radau(size_t ncol, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, size_t node_twave, size_t nn_init, const double *t_init, EvalFn &&eval_at_colloc_pts, double c_init, const std::vector<std::pair<int, double>> &diffusion, double L, size_t np, const double *p_in, const RadauIVPConfig &radau_cfg, const double *yhat_init, bool free_length, double eps0, double eps1, bool center_tail)
        {
            if (nn_init < 2) {
                throw std::runtime_error("[PulseCollocator] DAE initial profile requires at least 2 grid nodes");
            }
            if ((ncol < 1) || (ncol > (GL_methods.size() - 1))) {
                throw std::invalid_argument(fmt::format("Invalid number of collocation points {} (1-{} supported)", ncol, GL_methods.size() - 1));
            }
            if (L <= 0.0) {
                throw std::invalid_argument("[PulseCollocator] domain length L must be positive");
            }

            std::vector<double> t_radau_storage;
            const double *t_radau = t_init;
            size_t nn_radau = nn_init;
            if (nn_init > radau_cfg.max_nodes) {
                nn_radau = std::max<size_t>(radau_cfg.min_nodes, std::min<size_t>(60, radau_cfg.max_nodes));
                t_radau_storage = linspace(0.0, 1.0, nn_radau);
                t_radau = t_radau_storage.data();
            }

            Modulating::SpatialSlice tmp_sl;
            tmp_sl.init(radau_cfg.ncol, node_twave, nn_radau, t_radau, func, fjac, pjac, diffusion, L);
            const size_t npts = tmp_sl.nPoints();
            std::vector<double> xi_pts(npts);
            for (size_t q = 0; q < npts; q++) {
                if (q == npts - 1) {
                    xi_pts[q] = 1.0;
                }
                else {
                    const size_t k = q / (radau_cfg.ncol + 1);
                    const size_t s = q % (radau_cfg.ncol + 1);
                    xi_pts[q] = (s == 0) ? tmp_sl.t[k] : (tmp_sl.t[k] + tmp_sl.c_c[s - 1] * tmp_sl.h[k]);
                }
            }

            std::vector<double> y_pts(npts * node_twave);
            eval_at_colloc_pts(npts, xi_pts.data(), y_pts.data());
            // SpatialSlice enforces exact periodic continuity across tau = 0, 1.
            memcpy(&y_pts[(npts - 1) * node_twave], y_pts.data(), node_twave * sizeof(double));

            const double use_c = (radau_cfg.init_speed != 0.0) ? radau_cfg.init_speed : ((c_init != 0.0) ? c_init : 1.0);
            std::vector<double> p_use(p_in, p_in + np);
            p_use[0] = use_c;

            RadauIVPInitializer init;
            RadauIVPResult res;
            {
                OpenBLASThreadContext __openblas_context(1);
                init.initFromDAEProfile(func, fjac, pjac, node_twave, diffusion, L, p_use.data(), np, nn_radau, t_radau, y_pts.data(), use_c, radau_cfg);
                res = init.run();
            }

            return PulseCollocator::initFromRadauResult(init, res, ncol, func, fjac, pjac, fpjac, fhess_vec, node_twave, np, p_use.data(), diffusion, L, radau_cfg.steady_tol, radau_cfg.quiet, yhat_init, free_length, eps0, eps1, center_tail);
        }
    } // namespace

    int PulseCollocator::resolveSpsIndex() const
    {
#ifdef TEST_WAVE_NUMBER_PARAM
        return (int)m_np - 2;
#else
        return (int)m_np - 1;
#endif
    }

    void PulseCollocator::initWorkspaceAndBuffers()
    {
        m_proj_ws.reserve(m_node, pulse_max_nparam);
        if (m_yhat == nullptr) {
            m_yhat = (T *)calloc(m_node, sizeof(T));
        }
        if (m_bc_buf == nullptr) {
            // Holds BCp (m_node * pulse_max_nparam) + dyhat (m_node * pulse_max_nparam)
            m_bc_buf = (T *)calloc(2 * m_node * pulse_max_nparam, sizeof(T));
        }
        const size_t N_max = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, pulse_max_nparam);
        const size_t needed_V = (size_t)pulse_max_nparam * N_max;
        if (m_V_pulse_cap < needed_V) {
            m_V_pulse = (T *)realloc(m_V_pulse, needed_V * sizeof(T));
            m_V_pulse_cap = needed_V;
        }
    }

    void PulseCollocator::ensureStateCapacity(const size_t nparam_cap)
    {
        const size_t N_cap = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, nparam_cap);
        const size_t N_base = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, max_nparam);
        auto grow_buf = [&](T *&buf) {
            T *tmp = (T *)calloc(N_cap, sizeof(T));
            if (buf != nullptr) {
                memcpy(tmp, buf, std::min(N_base, N_cap) * sizeof(T));
                free(buf);
            }
            buf = tmp;
        };
        grow_buf(m_state_curr);
        grow_buf(m_state_prev);
        grow_buf(m_state_next);
        grow_buf(m_nullspacev);
        grow_buf(m_ypold);

        const size_t lwork = getLWork(m_nnodes, c_nstages, m_node, nparam_cap);
        m_work = (T *)realloc(m_work, lwork * sizeof(T));
    }

    void PulseCollocator::centerPeriodicTail()
    {
        if (m_nnodes < 3) {
            return;
        }
        const size_t n = m_nnodes - 1;
        const size_t s = c_nstages;
        const size_t m = m_node;
        const size_t blk = (s + 1) * m;

        size_t best_k = 0;
        double best_dist2 = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < n; k++) {
            const double *yk = &m_state_curr[k * blk];
            double d2 = 0.0;
            for (size_t j = 0; j < m; j++) {
                const double diff_j = yk[j] - m_yhat[j];
                d2 += diff_j * diff_j;
            }
            if (d2 < best_dist2) {
                best_dist2 = d2;
                best_k = k;
            }
        }
        if (best_k == 0) {
            return;
        }

        const size_t N_y = n * blk + m;
        T *t_rot = (T *)malloc(m_nnodes * sizeof(T));
        T *h_rot = (T *)malloc(n * sizeof(T));
        T *curr_rot = (T *)malloc(N_y * sizeof(T));
        T *prev_rot = (T *)malloc(N_y * sizeof(T));
        T *yp_rot = (T *)malloc(N_y * sizeof(T));

        for (size_t j = 0; j < n; j++) {
            const size_t old_k = (best_k + j) % n;
            h_rot[j] = m_h[old_k];
            memcpy(&curr_rot[j * blk], &m_state_curr[old_k * blk], blk * sizeof(T));
            memcpy(&prev_rot[j * blk], &m_state_prev[old_k * blk], blk * sizeof(T));
            memcpy(&yp_rot[j * blk], &m_ypold[old_k * blk], blk * sizeof(T));
        }
        memcpy(&curr_rot[n * blk], &curr_rot[0], m * sizeof(T));
        memcpy(&prev_rot[n * blk], &prev_rot[0], m * sizeof(T));
        memcpy(&yp_rot[n * blk], &yp_rot[0], m * sizeof(T));

        t_rot[0] = 0.0;
        for (size_t j = 0; j < n; j++) {
            t_rot[j + 1] = t_rot[j] + h_rot[j];
        }
        t_rot[n] = 1.0;

        memcpy(m_t, t_rot, m_nnodes * sizeof(T));
        memcpy(m_h, h_rot, n * sizeof(T));
        memcpy(m_state_curr, curr_rot, N_y * sizeof(T));
        memcpy(m_state_prev, prev_rot, N_y * sizeof(T));
        memcpy(m_ypold, yp_rot, N_y * sizeof(T));

        free(t_rot);
        free(h_rot);
        free(curr_rot);
        free(prev_rot);
        free(yp_rot);
    }

    PulseCollocator::PulseCollocator(const PulseCollocator &other) : Collocator(other)
    {
        m_fpjac = other.m_fpjac;
        m_fhess_vec = other.m_fhess_vec;
        m_free_length = other.m_free_length;
        m_sps_idx = other.m_sps_idx;
        m_eps0 = other.m_eps0;
        m_eps1 = other.m_eps1;
        m_proj_ws = other.m_proj_ws;
        if (m_node > 0) {
            initWorkspaceAndBuffers();
            if (other.m_yhat != nullptr) {
                memcpy(m_yhat, other.m_yhat, m_node * sizeof(T));
            }
        }
    }

    PulseCollocator &PulseCollocator::operator=(const PulseCollocator &other)
    {
        if (this == &other) {
            return *this;
        }
        Collocator::operator=(other);
        m_fpjac = other.m_fpjac;
        m_fhess_vec = other.m_fhess_vec;
        m_free_length = other.m_free_length;
        m_sps_idx = other.m_sps_idx;
        m_eps0 = other.m_eps0;
        m_eps1 = other.m_eps1;
        m_proj_ws = other.m_proj_ws;
        if (m_node > 0) {
            initWorkspaceAndBuffers();
            if (other.m_yhat != nullptr) {
                memcpy(m_yhat, other.m_yhat, m_node * sizeof(T));
            }
        }
        return *this;
    }

    PulseCollocator::PulseCollocator(const size_t ncol, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, size_t node, size_t nnodes, const T *t, const T *y0, size_t np, const T *p, const std::vector<std::pair<int, T>> &diffusion, const T spatial_period, const T *yhat_init, const bool free_length, const T eps0, const T eps1) : Collocator(ncol, func, fjac, pjac, node, nnodes, t, y0, np, p, diffusion, spatial_period), m_fpjac(fpjac), m_fhess_vec(fhess_vec), m_free_length(free_length), m_eps0(eps0), m_eps1(eps1)
    {
        if ((m_fpjac == nullptr) || (m_fhess_vec == nullptr)) {
            throw std::runtime_error("[PulseCollocator] fpjac and fhess_vec must be non-null");
        }
        m_sps_idx = resolveSpsIndex();
        initWorkspaceAndBuffers();

        if (yhat_init != nullptr) {
            memcpy(m_yhat, yhat_init, m_node * sizeof(T));
        }
        else {
            memcpy(m_yhat, m_state_curr, m_node * sizeof(T));
        }

        if (!m_proj_ws.refineEquilibrium(m_func, m_fjac, m_p, m_yhat)) {
            throw std::runtime_error("[PulseCollocator] failed to refine asymptotic equilibrium yhat");
        }

        T d0 = 0.0, d1 = 0.0;
        endpointDistances(d0, d1);
        if (m_eps0 <= 0.0) {
            m_eps0 = d0;
        }
        if (m_eps1 <= 0.0) {
            m_eps1 = d1;
        }

        m_pmask[0] = 0;
        if (m_free_length) {
            m_pmask[1] = m_sps_idx;
            m_pmask[2] = -1;
        }
        else {
            m_pmask[1] = -1;
            m_pmask[2] = -1;
        }
        m_nparam = solveNParam();

        m_proj_ws.resetReference();
        m_proj_ws.evaluateSubspaces(m_fjac, m_yhat, m_p, m_p[m_sps_idx]);
        m_proj_ws.commitReferenceBases();
    }

    PulseCollocator::PulseCollocator(const Collocator &periodic, fpjac_t fpjac, fhess_vec_t fhess_vec, const T *yhat_init, const bool free_length, const T eps0, const T eps1, const bool center_tail) : Collocator(periodic), m_fpjac(fpjac), m_fhess_vec(fhess_vec), m_free_length(free_length), m_eps0(eps0), m_eps1(eps1)
    {
        if (!m_standing_wave) {
            if ((m_fpjac == nullptr || m_fhess_vec == nullptr) && periodic.getLibHandle()) {
                const LibHandle &lib = periodic.getLibHandle();
                if (m_fpjac == nullptr) {
                    m_fpjac = load_symbol<fpjac_t>(lib, "fpjac", false);
                }
                if (m_fhess_vec == nullptr) {
                    m_fhess_vec = load_symbol<fhess_vec_t>(lib, "fhess_vec", false);
                }
            }
            if ((m_fpjac == nullptr) || (m_fhess_vec == nullptr)) {
                throw std::runtime_error("Model library is missing 'fpjac' or 'fhess_vec'. Rebuild it with `twist build <path/to/model.json>`.");
            }
        }

        m_sps_idx = resolveSpsIndex();
        ensureStateCapacity(pulse_max_nparam);
        initWorkspaceAndBuffers();

        if (yhat_init != nullptr) {
            memcpy(m_yhat, yhat_init, m_node * sizeof(T));
        }
        else {
            memcpy(m_yhat, m_state_curr, m_node * sizeof(T));
        }
        if (m_standing_wave) {
            if (!m_proj_ws.refineEquilibriumStanding(m_sw_ctx, m_p, m_yhat)) {
                throw std::runtime_error("[PulseCollocator] failed to refine standing asymptotic equilibrium yhat");
            }
        }
        else {
            if (!m_proj_ws.refineEquilibrium(m_func, m_fjac, m_p, m_yhat)) {
                throw std::runtime_error("[PulseCollocator] failed to refine asymptotic equilibrium yhat");
            }
        }

        if (center_tail) {
            centerPeriodicTail();
        }

        T d0 = 0.0, d1 = 0.0;
        endpointDistances(d0, d1);
        if (m_eps0 <= 0.0) {
            m_eps0 = d0;
        }
        if (m_eps1 <= 0.0) {
            m_eps1 = d1;
        }

        const int prev_alpha = periodic.pmask()[1];
        m_pmask[0] = 0;
        if (m_free_length) {
            m_pmask[1] = m_sps_idx;
            m_pmask[2] = ((prev_alpha > 0) && (prev_alpha != m_sps_idx)) ? prev_alpha : -1;
        }
        else {
            m_pmask[1] = (prev_alpha > 0) ? prev_alpha : -1;
            m_pmask[2] = -1;
        }
        m_nparam = solveNParam();

        m_proj_ws.resetReference();
        if (m_standing_wave) {
            m_proj_ws.evaluateSubspacesStanding(m_sw_ctx, m_yhat, m_p);
        }
        else {
            m_proj_ws.evaluateSubspaces(m_fjac, m_yhat, m_p, m_p[m_sps_idx]);
        }
        m_proj_ws.commitReferenceBases();
    }

    void PulseCollocator::loadPulseFile(const H5::H5File &file, const std::string &branch_path, const int solution_index)
    {
        const ArchiveFormat fmt_ver = detect_archive_format(file);
        const std::optional<std::string> req = branch_path.empty() ? std::nullopt : std::optional<std::string>(branch_path);
        const BranchInfo br = resolve_branch(file, req);
        const ArchiveInfo ainfo = read_archive_info(file);

        m_node = ainfo.node;
        m_np = ainfo.np;
        m_spatial_period = 0.5 * ainfo.base_spatial_period;
        m_diffusion = ainfo.diffusion;
        m_free_length = br.free_length;
        m_eps0 = br.eps0_target;
        m_eps1 = br.eps1_target;
        m_sps_idx = (br.sps_idx >= 0) ? br.sps_idx : resolveSpsIndex();
        m_nparam = solveNParam();

        if (br.pulse_pmask[0] >= 0 && (br.pulse_pmask[1] >= 0 || br.pulse_pmask[2] >= 0)) {
            m_pmask[0] = br.pulse_pmask[0];
            m_pmask[1] = br.pulse_pmask[1];
            m_pmask[2] = br.pulse_pmask[2];
        }
        else {
            m_pmask[0] = br.pmask[0];
            if (m_free_length) {
                m_pmask[1] = m_sps_idx;
                m_pmask[2] = br.pmask[1];
            }
            else {
                m_pmask[1] = br.pmask[1];
                m_pmask[2] = -1;
            }
        }

        const std::string lib_path{ fmt::format(".cache/models/lib/{}{}", ainfo.model_name, TWIST_LIB_EXT) };
        if (!std::filesystem::exists(lib_path)) {
            throw std::runtime_error(fmt::format("{} model does not have a compiled library. Run `twist build <path to model spec>`", ainfo.model_name));
        }
        m_handle = open_shared_library(lib_path);
        m_func = load_symbol<func_t>(m_handle, "func");
        m_fjac = load_symbol<func_t>(m_handle, "fjac");
        m_pjac = load_symbol<pjac_t>(m_handle, "pjac");
        m_fpjac = load_symbol<fpjac_t>(m_handle, "fpjac", false);
        m_fhess_vec = load_symbol<fhess_vec_t>(m_handle, "fhess_vec", false);

        m_standing_wave = br.standing_wave;
        if (m_standing_wave) {
            func_t func_ode = load_symbol<func_t>(m_handle, "func_ode");
            func_t fjac_ode = load_symbol<func_t>(m_handle, "fjac_ode");
            pjac_t pjac_ode = load_symbol<pjac_t>(m_handle, "pjac_ode");
            m_sw_ctx.init(func_ode, fjac_ode, pjac_ode, m_node, m_np, c_nstages, m_diffusion);
        }
        if (!m_standing_wave && ((m_fpjac == nullptr) || (m_fhess_vec == nullptr))) {
            throw std::runtime_error("Model library is missing 'fpjac' or 'fhess_vec'. Rebuild it with `twist build <path/to/model.json>`.");
        }

        m_model_meta.name = ainfo.model_name;
        m_model_meta.parameter_set = ainfo.parameter_set;
        m_model_meta.continuation_parameter = ainfo.continuation_parameter;
        m_model_meta.spec_path = ainfo.spec_path;
        m_model_meta.state_names = ainfo.state_names;
        m_model_meta.ode_state_names = ainfo.ode_state_names;
        m_model_meta.ode_state_indices = ainfo.ode_state_indices;
        m_model_meta.param_names = ainfo.param_names;
        m_model_meta.transforms = ainfo.transforms;

        H5::Group sols = open_solutions_group(file, br);
        H5::Group group = sols.openGroup(fmt::format("{}", solution_index));

        if (fmt_ver == ArchiveFormat::multi_branch_v2) {
            read_attr<size_t>(group, "nnodes", m_nnodes);
            ::deserialize(group, "p", m_p);

            const size_t npts = (m_nnodes - 1) * (c_nstages + 1) + 1;
            const size_t n_state = npts * m_node;
            const size_t N = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, maxNParam());

            double *u_buf = nullptr;
            ::deserialize(group, "u", u_buf);
            m_state_curr = (T *)calloc(N, sizeof(T));
            memcpy(m_state_curr, u_buf, n_state * sizeof(T));
            free(u_buf);
            for (int k = 0; k < (int)maxNParam(); k++) {
                if (m_pmask[k] >= 0 && (size_t)m_pmask[k] < m_np) {
                    m_state_curr[n_state + k] = m_p[m_pmask[k]];
                }
            }
            if (group.nameExists("yhat")) {
                ::deserialize(group, "yhat", m_yhat);
            }

            H5::Group solver_grp = group.openGroup("solver");
            ::deserialize(solver_grp, "t", m_t);
            ::deserialize(solver_grp, "h", m_h);
            ::deserialize(solver_grp, "state_prev", m_state_prev);
            ::deserialize(solver_grp, "state_next", m_state_next);
            ::deserialize(solver_grp, "nullspacev", m_nullspacev);
            ::deserialize(solver_grp, "ypold", m_ypold);
        }
        else {
            ::deserialize(group, "nnodes", m_nnodes);
            ::deserialize(group, "p", m_p);
            ::deserialize(group, "state_curr", m_state_curr);
            ::deserialize(group, "state_prev", m_state_prev);
            ::deserialize(group, "state_next", m_state_next);
            ::deserialize(group, "nullspacev", m_nullspacev);
            ::deserialize(group, "ypold", m_ypold);
            ::deserialize(group, "t", m_t);
            ::deserialize(group, "h", m_h);
            if (group.nameExists("yhat")) {
                ::deserialize(group, "yhat", m_yhat);
            }
        }

        const size_t lwork = getLWork(m_nnodes, c_nstages, m_node, pulse_max_nparam);
        m_work = (T *)malloc(lwork * sizeof(T));
        ensureStateCapacity(pulse_max_nparam);
        initWorkspaceAndBuffers();

        if (m_standing_wave) {
            if (!m_proj_ws.refineEquilibriumStanding(m_sw_ctx, m_p, m_yhat)) {
                throw std::runtime_error("[PulseCollocator] failed to refine standing asymptotic equilibrium yhat after HDF5 load");
            }
            m_proj_ws.resetReference();
            m_proj_ws.evaluateSubspacesStanding(m_sw_ctx, m_yhat, m_p);
            m_proj_ws.commitReferenceBases();
        }
        else {
            if (!m_proj_ws.refineEquilibrium(m_func, m_fjac, m_p, m_yhat)) {
                throw std::runtime_error("[PulseCollocator] failed to refine asymptotic equilibrium yhat after HDF5 load");
            }
            m_proj_ws.resetReference();
            m_proj_ws.evaluateSubspaces(m_fjac, m_yhat, m_p, m_p[m_sps_idx]);
            m_proj_ws.commitReferenceBases();
        }
    }

    PulseCollocator::PulseCollocator(const std::string &h5data_path, const int solution_index) : PulseCollocator(h5data_path, "", solution_index)
    {
    }

    PulseCollocator::PulseCollocator(const std::string &h5data_path, const std::string &branch_path, const int solution_index) : Collocator()
    {
        const size_t nstages = extract_nstages(h5data_path, branch_path);
        *((size_t *)(&c_nstages)) = std::get<0>(GL_methods[nstages]);
        c_A = std::get<1>(GL_methods[c_nstages]);
        c_b = std::get<2>(GL_methods[c_nstages]);
        c_c = std::get<3>(GL_methods[c_nstages]);
        c_P = std::get<4>(GL_methods[c_nstages]);
        c_chat = std::get<5>(GL_methods[c_nstages]);
        H5::H5File file(h5data_path, H5F_ACC_RDONLY);
        loadPulseFile(file, branch_path, solution_index);
    }

    PulseCollocator::PulseCollocator(const H5::H5File &file, const int solution_index) : PulseCollocator(file, "", solution_index)
    {
    }

    PulseCollocator::PulseCollocator(const H5::H5File &file, const std::string &branch_path, const int solution_index) : Collocator()
    {
        const size_t nstages = extract_nstages(file, branch_path);
        *((size_t *)(&c_nstages)) = std::get<0>(GL_methods[nstages]);
        c_A = std::get<1>(GL_methods[c_nstages]);
        c_b = std::get<2>(GL_methods[c_nstages]);
        c_c = std::get<3>(GL_methods[c_nstages]);
        c_P = std::get<4>(GL_methods[c_nstages]);
        c_chat = std::get<5>(GL_methods[c_nstages]);
        loadPulseFile(file, branch_path, solution_index);
    }

    PulseCollocator::~PulseCollocator()
    {
        if (m_yhat != nullptr) {
            free(m_yhat);
            m_yhat = nullptr;
        }
        if (m_V_pulse != nullptr) {
            free(m_V_pulse);
            m_V_pulse = nullptr;
            m_V_pulse_cap = 0;
        }
        if (m_bc_buf != nullptr) {
            free(m_bc_buf);
            m_bc_buf = nullptr;
        }
    }

    void PulseCollocator::copyPulseDataIntoSelf(const PulseCollocator &other)
    {
        copyCollocatorDataIntoSelf(other);
        m_fpjac = other.m_fpjac;
        m_fhess_vec = other.m_fhess_vec;
        m_free_length = other.m_free_length;
        m_sps_idx = other.m_sps_idx;
        m_eps0 = other.m_eps0;
        m_eps1 = other.m_eps1;
        m_proj_ws = other.m_proj_ws;
        if (m_node > 0) {
            initWorkspaceAndBuffers();
            if (other.m_yhat != nullptr) {
                memcpy(m_yhat, other.m_yhat, m_node * sizeof(T));
            }
        }
    }

    void PulseCollocator::enableStandingWaveMode()
    {
        if (!m_handle) {
            throw std::runtime_error("PulseCollocator::enableStandingWaveMode requires a loaded model library handle");
        }
        func_t func_ode = load_symbol<func_t>(m_handle, "func_ode");
        func_t fjac_ode = load_symbol<func_t>(m_handle, "fjac_ode");
        pjac_t pjac_ode = load_symbol<pjac_t>(m_handle, "pjac_ode");
        enableStandingWaveMode(func_ode, fjac_ode, pjac_ode);
    }

    void PulseCollocator::enableStandingWaveMode(func_t func_ode, func_t fjac_ode, pjac_t pjac_ode)
    {
        Collocator::enableStandingWaveMode(func_ode, fjac_ode, pjac_ode);
        if (m_yhat != nullptr) {
            if (!m_proj_ws.refineEquilibriumStanding(m_sw_ctx, m_p, m_yhat)) {
                throw std::runtime_error("[PulseCollocator] failed to refine standing asymptotic equilibrium yhat");
            }
            m_proj_ws.resetReference();
            m_proj_ws.evaluateSubspacesStanding(m_sw_ctx, m_yhat, m_p);
            m_proj_ws.commitReferenceBases();
        }
    }

    PulseCollocator PulseCollocator::createStandingPulse(const size_t ncol, func_t func_ode, func_t fjac_ode, pjac_t pjac_ode, const size_t node, const size_t nnodes, const T *t, const T *y0, const size_t np, const T *p, const std::vector<std::pair<int, T>> &diffusion, const T spatial_period, const T *yhat_init, const bool free_length, const T eps0, const T eps1)
    {
        Collocator base(ncol, nullptr, nullptr, nullptr, node, nnodes, t, y0, np, p, diffusion, spatial_period);
        base.enableStandingWaveMode(func_ode, fjac_ode, pjac_ode);
        return PulseCollocator(base, nullptr, nullptr, yhat_init, free_length, eps0, eps1, false);
    }

    size_t PulseCollocator::maxNParam() const
    {
        return m_free_length ? pulse_max_nparam : max_nparam;
    }

    int PulseCollocator::solveNParam() const
    {
        return m_free_length ? 2 : 1;
    }

    int PulseCollocator::contNParam() const
    {
        return m_free_length ? 3 : 2;
    }

    bool PulseCollocator::hasIntegralPhaseCondition() const
    {
        return !m_free_length;
    }

    bool PulseCollocator::isPeriodicDomain() const
    {
        return false;
    }

    bool PulseCollocator::useTreeMat() const
    {
        return true;
    }

    bool PulseCollocator::onParametersUpdated(const RP(T) p)
    {
        if (p[m_sps_idx] <= 0.0 || !std::isfinite(p[m_sps_idx])) {
            return false;
        }
        if (m_standing_wave) {
            if (!m_proj_ws.refineEquilibriumStanding(m_sw_ctx, p, m_yhat)) {
                return false;
            }
            return m_proj_ws.tryEvaluateSubspacesStanding(m_sw_ctx, m_yhat, p);
        }
        if (!m_proj_ws.refineEquilibrium(m_func, m_fjac, p, m_yhat)) {
            return false;
        }
        return m_proj_ws.tryEvaluateSubspaces(m_fjac, m_yhat, p, p[m_sps_idx]);
    }

    void PulseCollocator::onStepAccepted()
    {
        m_proj_ws.commitReferenceBases();
    }

    void PulseCollocator::onGridAdapted(const size_t)
    {
        initWorkspaceAndBuffers();
    }

    void PulseCollocator::evaluateBoundaryAndConstraints(const RP(T) Y, const RP(T) Yold, const RP(T) Ypold, const RP(T) p, RP(T) out) const
    {
        if (m_proj_ws.m_ns == 0) {
            if (m_standing_wave) {
                m_proj_ws.evaluateSubspacesStanding(m_sw_ctx, m_yhat, p);
            }
            else {
                m_proj_ws.evaluateSubspaces(m_fjac, m_yhat, p, p[m_sps_idx]);
            }
        }

        const size_t N_y = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, 0);
        const T *y0 = Y;
        const T *yn = &Y[N_y - m_node];

        if (m_standing_wave) {
            m_proj_ws.computeResidualBCStanding(m_sw_ctx, y0, yn, m_yhat, p, out);
        }
        else {
            m_proj_ws.computeResidualBC(y0, yn, m_yhat, out);
        }

        if (m_nparam == 0) {
            return;
        }

        if (m_free_length) {
            double d0_sq = 0.0;
            double d1_sq = 0.0;
            for (size_t i = 0; i < m_node; i++) {
                const double e0 = y0[i] - m_yhat[i];
                const double e1 = yn[i] - m_yhat[i];
                d0_sq += e0 * e0;
                d1_sq += e1 * e1;
            }
            out[m_node + 0] = (d0_sq - m_eps0 * m_eps0) / (2.0 * m_eps0);
            if (m_nparam >= 2) {
                out[m_node + 1] = (d1_sq - m_eps1 * m_eps1) / (2.0 * m_eps1);
            }
            for (int k = 2; k < m_nparam; k++) {
                out[m_node + k] = 0.0;
            }
        }
        else {
            out[m_node] = computePhaseCondition(Y, Yold, Ypold);
            for (int k = 1; k < m_nparam; k++) {
                out[m_node + k] = 0.0;
            }
        }
    }

    void PulseCollocator::generateJacobianColmat(const RP(T) Y, const RP(T) Yold, const RP(T) Ypold, const RP(T) p, RP(T) work, RP(T) v)
    {
        (void)Yold;
        (void)work;

        const size_t m = m_node;
        const size_t s = c_nstages;
        const size_t n = m_nnodes - 1;
        const size_t N_y = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, 0);
        const size_t N = N_y + (size_t)m_nparam;
        const T *y0 = Y;
        const T *yn = &Y[N_y - m];

        if (m_proj_ws.m_ns == 0) {
            onParametersUpdated(p);
        }

        const size_t needed_V = (size_t)std::max(1, m_nparam) * N;
        if (m_V_pulse_cap < needed_V) {
            m_V_pulse = (T *)realloc(m_V_pulse, needed_V * sizeof(T));
            m_V_pulse_cap = needed_V;
        }
        memset(m_V_pulse, 0, needed_V * sizeof(T));

        T *BCp_buf = m_bc_buf;
        T *dyhat_buf = m_bc_buf + m * (size_t)pulse_max_nparam;

        if (m_standing_wave) {
            T J_yn[m * m];
            T P_yn[m * (size_t)std::max(1, m_nparam)];
            m_proj_ws.computeLinearizationBCpStanding(m_sw_ctx, y0, yn, m_yhat, p, m_np, m_pmask, m_nparam, BCp_buf, dyhat_buf, J_yn, P_yn);
            m_bc.makeStandingProjection((ptrdiff_t)m, (ptrdiff_t)m_nparam, (ptrdiff_t)m_proj_ws.m_ns, (ptrdiff_t)m_proj_ws.m_nu, (ptrdiff_t)m_sw_ctx.nalg, m_sw_ctx.diff_indices, m_sw_ctx.alg_indices, m_proj_ws.m_Qs, m_proj_ws.m_Qu, J_yn, P_yn, BCp_buf);
        }
        else {
            m_proj_ws.computeLinearizationBCp(m_fjac, m_pjac, m_fpjac, m_fhess_vec, y0, yn, m_yhat, p, m_pmask, m_nparam, m_sps_idx, BCp_buf, dyhat_buf);
            m_bc.makeProjection((ptrdiff_t)m, (ptrdiff_t)m_nparam, (ptrdiff_t)m_proj_ws.m_ns, m_proj_ws.m_Qs, m_proj_ws.m_Qu, BCp_buf);
        }

        if (m_free_length) {
            if (m_nparam >= 1) {
                const double inv_eps0 = 1.0 / m_eps0;
                for (size_t j = 0; j < m; j++) {
                    m_V_pulse[(size_t)m_nparam * j + 0] = (y0[j] - m_yhat[j]) * inv_eps0;
                }
                for (int q = 0; q < m_nparam; q++) {
                    const T *dyhat_q = &dyhat_buf[(size_t)q * m];
                    double acc = 0.0;
                    for (size_t j = 0; j < m; j++) {
                        acc += (y0[j] - m_yhat[j]) * dyhat_q[j];
                    }
                    m_V_pulse[(size_t)m_nparam * (N_y + (size_t)q) + 0] = -acc * inv_eps0;
                }
            }
            if (m_nparam >= 2) {
                const double inv_eps1 = 1.0 / m_eps1;
                for (size_t j = 0; j < m; j++) {
                    m_V_pulse[(size_t)m_nparam * (N_y - m + j) + 1] = (yn[j] - m_yhat[j]) * inv_eps1;
                }
                for (int q = 0; q < m_nparam; q++) {
                    const T *dyhat_q = &dyhat_buf[(size_t)q * m];
                    double acc = 0.0;
                    for (size_t j = 0; j < m; j++) {
                        acc += (yn[j] - m_yhat[j]) * dyhat_q[j];
                    }
                    m_V_pulse[(size_t)m_nparam * (N_y + (size_t)q) + 1] = -acc * inv_eps1;
                }
            }
            if ((m_nparam == 3) && (v != nullptr)) {
                for (size_t i = 0; i < N; i++) {
                    m_V_pulse[(size_t)m_nparam * i + 2] = v[i];
                }
            }
        }
        else {
            if (m_nparam >= 1) {
                for (size_t k = 0; k < n; k++) {
                    const size_t stride_k = m * (s + 1) * k;
                    for (size_t i = 0; i < s; i++) {
                        const size_t stride_i = m * (i + 1);
                        for (size_t j = 0; j < m; j++) {
                            const size_t l = stride_k + stride_i + j;
                            m_V_pulse[(size_t)m_nparam * l + 0] = m_h[k] * Ypold[l] * c_b[i];
                        }
                    }
                }
            }
            if ((m_nparam == 2) && (v != nullptr)) {
                for (size_t i = 0; i < N; i++) {
                    m_V_pulse[(size_t)m_nparam * i + 1] = v[i];
                }
            }
        }

        if (m_standing_wave) {
            m_colmat.updateStandingWave(m_sw_ctx, (ptrdiff_t)m_nnodes, (ptrdiff_t)c_nstages, (ptrdiff_t)m_nparam, unscaledSpatialPeriod(), m_h, Y, p, m_pmask, m_V_pulse, &m_bc);
        }
        else {
            m_colmat.update(m_fjac, m_pjac, (ptrdiff_t)m_nnodes, (ptrdiff_t)m_node, (ptrdiff_t)c_nstages, (ptrdiff_t)m_nparam, unscaledSpatialPeriod(), m_h, Y, p, m_pmask, m_V_pulse, &m_bc);
        }
    }

    void PulseCollocator::setFreeLength(const bool free_length)
    {
        if (m_free_length == free_length) {
            return;
        }
        const int old_alpha = m_pmask[contNParam() - 1];
        m_free_length = free_length;
        m_pmask[0] = 0;
        if (m_free_length) {
            m_pmask[1] = m_sps_idx;
            m_pmask[2] = ((old_alpha > 0) && (old_alpha != m_sps_idx)) ? old_alpha : -1;
        }
        else {
            m_pmask[1] = (old_alpha > 0) ? old_alpha : -1;
            m_pmask[2] = -1;
        }
    }

    bool PulseCollocator::freeLength() const
    {
        return m_free_length;
    }

    void PulseCollocator::setEndpointDistances(const T eps0, const T eps1)
    {
        m_eps0 = eps0;
        m_eps1 = eps1;
    }

    void PulseCollocator::endpointDistances(T &eps0_out, T &eps1_out) const
    {
        const size_t N_y = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, 0);
        const T *y0 = m_state_curr;
        const T *yn = &m_state_curr[N_y - m_node];
        double d0_sq = 0.0, d1_sq = 0.0;
        for (size_t i = 0; i < m_node; i++) {
            const double e0 = y0[i] - m_yhat[i];
            const double e1 = yn[i] - m_yhat[i];
            d0_sq += e0 * e0;
            d1_sq += e1 * e1;
        }
        eps0_out = std::sqrt(d0_sq);
        eps1_out = std::sqrt(d1_sq);
    }

    T PulseCollocator::targetEps0() const
    {
        return m_eps0;
    }

    T PulseCollocator::targetEps1() const
    {
        return m_eps1;
    }

    size_t PulseCollocator::stableDim() const
    {
        return m_proj_ws.m_ns;
    }

    size_t PulseCollocator::unstableDim() const
    {
        return m_proj_ws.m_nu;
    }

    T PulseCollocator::slowestUnstableRate() const
    {
        return m_proj_ws.slowestUnstableRate();
    }

    T PulseCollocator::slowestStableRate() const
    {
        return m_proj_ws.slowestStableRate();
    }

    bool PulseCollocator::leftTailOscillatory() const
    {
        return m_proj_ws.leftTailOscillatory();
    }

    bool PulseCollocator::rightTailOscillatory() const
    {
        return m_proj_ws.rightTailOscillatory();
    }

    PulseTailMetrics PulseCollocator::computeTailMetrics() const
    {
        PulseTailMetrics metrics;
        const size_t m = m_node;
        if (m == 0 || m_state_curr == nullptr || m_yhat == nullptr) {
            return metrics;
        }

        const size_t N_y = getNumberOfUnknowns(m_nnodes, c_nstages, m, 0);
        const size_t npts = N_y / m;
        double max_d2 = 0.0;
        for (size_t k = 0; k < npts; k++) {
            const T *yk = &m_state_curr[k * m];
            double d2 = 0.0;
            for (size_t j = 0; j < m; j++) {
                const double e = yk[j] - m_yhat[j];
                d2 += e * e;
            }
            if (d2 > max_d2) {
                max_d2 = d2;
            }
        }
        metrics.amplitude = std::sqrt(max_d2);

        const T *y0 = m_state_curr;
        const T *yn = &m_state_curr[N_y - m];
        double d0_sq = 0.0, d1_sq = 0.0;
        for (size_t j = 0; j < m; j++) {
            const double e0 = y0[j] - m_yhat[j];
            const double e1 = yn[j] - m_yhat[j];
            d0_sq += e0 * e0;
            d1_sq += e1 * e1;
        }
        metrics.d0 = std::sqrt(d0_sq);
        metrics.d1 = std::sqrt(d1_sq);
        const double amp_safe = std::max(metrics.amplitude, 1e-30);
        metrics.rel_d0 = metrics.d0 / amp_safe;
        metrics.rel_d1 = metrics.d1 / amp_safe;

        constexpr size_t kStackM = 64;
        double stack_J[kStackM * kStackM];
        double stack_f[kStackM];
        double stack_e[kStackM];
        double *J_buf = (m <= kStackM) ? stack_J : (double *)malloc(m * m * sizeof(double));
        double *f_buf = (m <= kStackM) ? stack_f : (double *)malloc(m * sizeof(double));
        double *e_buf = (m <= kStackM) ? stack_e : (double *)malloc(m * sizeof(double));

        if (m_standing_wave) {
            m_sw_ctx.evalFjac(m_yhat, m_p, J_buf);
        }
        else {
            m_fjac(m_yhat, m_p, J_buf);
        }

        auto eval_end = [&](const T *y_end, const double d_end, double &lin_def_out, double &trans_out) {
            if (m_standing_wave) {
                m_sw_ctx.evalSpatialDerivative(y_end, m_p, f_buf);
            }
            else {
                m_func(y_end, m_p, f_buf);
            }
            double f_sq = 0.0;
            double dot = 0.0;
            for (size_t i = 0; i < m; i++) {
                e_buf[i] = y_end[i] - m_yhat[i];
                f_sq += f_buf[i] * f_buf[i];
                dot += e_buf[i] * f_buf[i];
            }
            const double f_norm = std::sqrt(f_sq);
            trans_out = std::abs(dot) / std::max(d_end * f_norm, 1e-30);

            if (m_standing_wave) {
                m_sw_ctx.evalFunc(y_end, m_p, f_buf);
            }
            double diff_sq = 0.0;
            double lin_sq = 0.0;
            for (size_t i = 0; i < m; i++) {
                double lin_i = 0.0;
                const double *Ji = &J_buf[i * m];
                for (size_t j = 0; j < m; j++) {
                    lin_i += Ji[j] * e_buf[j];
                }
                const double df = f_buf[i] - lin_i;
                diff_sq += df * df;
                lin_sq += lin_i * lin_i;
            }
            lin_def_out = std::sqrt(diff_sq) / std::max(std::sqrt(lin_sq), 1e-30);
        };

        eval_end(y0, metrics.d0, metrics.lin_defect0, metrics.transversality0);
        eval_end(yn, metrics.d1, metrics.lin_defect1, metrics.transversality1);

        if (m > kStackM) {
            free(J_buf);
            free(f_buf);
            free(e_buf);
        }
        return metrics;
    }

    const T *PulseCollocator::equilibrium() const
    {
        return m_yhat;
    }

    fpjac_t PulseCollocator::fpjac() const
    {
        return m_fpjac;
    }

    fhess_vec_t PulseCollocator::fhessVec() const
    {
        return m_fhess_vec;
    }

    void PulseCollocator::setContinuationParameter(const int parnum)
    {
        if (m_free_length && (parnum == m_sps_idx)) {
            setFreeLength(false);
        }
        m_pmask[contNParam() - 1] = parnum;
    }

    bool PulseCollocator::continueSpsToCriteria(T &eps0_target, T &eps1_target, const T eps_floor, const T lin_tol, const T speed_tol, const bool allow_lin_tighten, const T tol, const T solve_geps, const int solve_min_nodes, const int solve_max_nodes, const T min_damp, const int max_iter, const bool verbose, const int max_sps_steps)
    {
        if ((eps0_target <= 0.0) && (eps1_target <= 0.0) && (lin_tol <= 0.0) && (speed_tol <= 0.0)) {
            return true;
        }

        double t0 = (eps0_target > 0.0) ? eps0_target : std::numeric_limits<double>::infinity();
        double t1 = (eps1_target > 0.0) ? eps1_target : std::numeric_limits<double>::infinity();
        const double geps_use = (solve_geps > 0.0) ? solve_geps : 1e-12;

        setFreeLength(false);
        ContinuationBounds dummy_bounds{};
        if (solveTWave(1, dummy_bounds, tol > 0.0 ? tol : 1e-12, min_damp, max_iter, false)) {
            return false;
        }
        onStepAccepted();

        PulseTailMetrics m_init = computeTailMetrics();
        const double amplitude_init = m_init.amplitude;
        const double noise_floor = 1e2 * geps_use * std::max(amplitude_init, 1e-12);

        const bool init_dist_ok = (m_init.d0 <= t0) && (m_init.d1 <= t1);
        const bool init_lin0_ok = (lin_tol <= 0.0) || (m_init.lin_defect0 <= lin_tol) || (m_init.d0 <= eps_floor);
        const bool init_lin1_ok = (lin_tol <= 0.0) || (m_init.lin_defect1 <= lin_tol) || (m_init.d1 <= eps_floor);
        if (init_dist_ok && init_lin0_ok && init_lin1_ok && (speed_tol <= 0.0)) {
            return true;
        }

        if (allow_lin_tighten && (lin_tol > 0.0)) {
            if ((m_init.d0 <= t0) && !init_lin0_ok && (t0 > eps_floor)) {
                t0 = std::max(0.3 * std::min(t0, m_init.d0), eps_floor);
            }
            if ((m_init.d1 <= t1) && !init_lin1_ok && (t1 > eps_floor)) {
                t1 = std::max(0.3 * std::min(t1, m_init.d1), eps_floor);
            }
        }

        setContinuationParameter(m_sps_idx);
        generateNullspace();
        const size_t idx_sps_init = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, contNParam()) - 1;
        if (m_nullspacev[idx_sps_init] < 0.0) {
            flipNullspaceDirection();
        }
        // Scale dsmax with sqrt(N_y / 1000) so pseudo-arclength step bounds correspond to a
        // mesh- and dimension-independent RMS state increment on large models.
        auto rms_dsmax_scale = [&]() -> double {
            const size_t N_y = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, 0);
            return std::max(1.0, std::sqrt((double)N_y / 1000.0));
        };

        const double sps0 = m_p[m_sps_idx];
        ContinuationBounds bounds{ std::max(0.1 * sps0, 0.05), 1e-6, std::max(0.35 * sps0, 0.5) * rms_dsmax_scale(), 0.5 * sps0, std::max(200.0 * sps0, sps0 + 500.0), geps_use, solve_min_nodes, solve_max_nodes, 1 };

        double min_d0 = m_init.d0;
        double min_d1 = m_init.d1;
        double prev_d0 = m_init.d0;
        double prev_d1 = m_init.d1;
        int stall0 = 0;
        int stall1 = 0;

        for (int step = 0; step < max_sps_steps; step++) {
            PulseCollocator backup{ *this };
            const double sps_prev = m_p[m_sps_idx];
            const double c_prev = waveSpeed();

            bounds.dsmax = std::max(0.35 * sps_prev, 0.5) * rms_dsmax_scale();
            if (bounds.ds <= 0.0) {
                bounds.ds = std::abs(bounds.ds);
            }
            bounds.ds = std::min(bounds.ds, bounds.dsmax);
            if (sps_prev + bounds.ds >= 0.9 * bounds.parmax) {
                bounds.parmax = std::max(bounds.parmax * 2.0, sps_prev * 4.0);
            }

            const bool step_failed = solveTWave(2, bounds, tol, min_damp, max_iter, false);
            bool reject = step_failed;
            PulseTailMetrics m_curr;
            double sps_new = sps_prev;
            double c_new = c_prev;
            if (!reject) {
                sps_new = m_p[m_sps_idx];
                c_new = waveSpeed();
                m_curr = computeTailMetrics();
                const bool bad_sps = !(sps_new > sps_prev);
                const bool bad_speed = m_standing_wave ? (std::abs(c_new) > 1e-4) : (std::abs(c_new - c_prev) > 0.15 * std::max(std::abs(c_prev), 1e-6));
                const bool bad_amp = (amplitude_init > 0.0) && (m_curr.amplitude < 0.25 * amplitude_init);
                if (bad_sps || bad_speed || bad_amp) {
                    reject = true;
                }
            }

            if (reject) {
                copyPulseDataIntoSelf(backup);
                if (bounds.ds > (2.0 * bounds.dsmin)) {
                    bounds.ds = std::max(bounds.dsmin, 0.25 * bounds.ds);
                    continue;
                }
                return false;
            }

            onStepAccepted();
            bounds.dsmax = std::max(0.35 * sps_new, 0.5) * rms_dsmax_scale();
            bounds.ds = std::min(std::abs(bounds.ds), bounds.dsmax);

            // Discretization noise-floor guard
            if ((m_curr.d0 <= noise_floor) && (m_curr.d0 >= 0.95 * prev_d0)) {
                stall0++;
            }
            else if (m_curr.d0 < 0.9 * min_d0) {
                stall0 = 0;
            }
            if ((m_curr.d1 <= noise_floor) && (m_curr.d1 >= 0.95 * prev_d1)) {
                stall1++;
            }
            else if (m_curr.d1 < 0.9 * min_d1) {
                stall1 = 0;
            }
            min_d0 = std::min(min_d0, m_curr.d0);
            min_d1 = std::min(min_d1, m_curr.d1);
            prev_d0 = m_curr.d0;
            prev_d1 = m_curr.d1;

            const bool tail0_floored = (m_curr.d0 <= noise_floor) && (stall0 >= 2);
            const bool tail1_floored = (m_curr.d1 <= noise_floor) && (stall1 >= 2);
            const double speed_rel_change = std::abs(c_new - c_prev) / std::max(std::abs(c_new), 1e-12);

            bool tail0_lin_ok = (lin_tol <= 0.0) || (m_curr.lin_defect0 <= lin_tol) || (m_curr.d0 <= eps_floor) || tail0_floored;
            bool tail1_lin_ok = (lin_tol <= 0.0) || (m_curr.lin_defect1 <= lin_tol) || (m_curr.d1 <= eps_floor) || tail1_floored;
            if (allow_lin_tighten && (lin_tol > 0.0)) {
                if ((m_curr.d0 <= t0) && !tail0_lin_ok && (t0 > eps_floor)) {
                    t0 = std::max(0.3 * std::min(t0, m_curr.d0), eps_floor);
                }
                if ((m_curr.d1 <= t1) && !tail1_lin_ok && (t1 > eps_floor)) {
                    t1 = std::max(0.3 * std::min(t1, m_curr.d1), eps_floor);
                }
            }

            const bool tail0_dist_ok = (m_curr.d0 <= t0) || tail0_floored;
            const bool tail1_dist_ok = (m_curr.d1 <= t1) || tail1_floored;
            const bool speed_ok = (speed_tol <= 0.0) || (speed_rel_change <= speed_tol);

            if (verbose) {
                fmt::println("  [sps-cont] step={:3d} sps={:.6e} L={:.6e} c={:.10f} dc/c={:.2e} eps=({:.3e}, {:.3e}) lin=({:.2e}, {:.2e}) nodes={}", step + 1, sps_new, spatialPeriod(), c_new, speed_rel_change, m_curr.d0, m_curr.d1, m_curr.lin_defect0, m_curr.lin_defect1, m_nnodes);
            }

            if (tail0_dist_ok && tail1_dist_ok && tail0_lin_ok && tail1_lin_ok && speed_ok) {
                if (allow_lin_tighten) {
                    eps0_target = t0;
                    eps1_target = t1;
                }
                return true;
            }
        }
        return false;
    }

    bool PulseCollocator::continueSpsUntilEndpoints(const T eps0_target, const T eps1_target, const T tol, const T solve_geps, const int solve_min_nodes, const int solve_max_nodes, const T min_damp, const int max_iter, const bool verbose, const int max_sps_steps)
    {
        T t0 = eps0_target;
        T t1 = eps1_target;
        return continueSpsToCriteria(t0, t1, 0.0, 0.0, 0.0, false, tol, solve_geps, solve_min_nodes, solve_max_nodes, min_damp, max_iter, verbose, max_sps_steps);
    }

    bool PulseCollocator::prepareFreeLengthTarget(const T eps0_target, const T eps1_target, const T tol, const T min_damp, const int max_iter, const bool verbose, const bool allow_target_adjust, const T min_transversality)
    {
        if ((eps0_target <= 0.0) || (eps1_target <= 0.0)) {
            return true;
        }
        T d0 = 0.0, d1 = 0.0;
        endpointDistances(d0, d1);
        const double rel_diff = std::max(std::abs(d0 - eps0_target) / eps0_target, std::abs(d1 - eps1_target) / eps1_target);
        if ((rel_diff <= 0.25) && m_free_length && !allow_target_adjust) {
            setEndpointDistances(eps0_target, eps1_target);
            return true;
        }

        const bool was_free = m_free_length;
        const int saved_alpha = m_pmask[contNParam() - 1];
        ContinuationBounds bounds{};

        auto restore_mode = [&]() {
            if (was_free) {
                setFreeLength(true);
                if (saved_alpha > 0 && saved_alpha != m_sps_idx) {
                    m_pmask[2] = saved_alpha;
                }
            }
        };

        // Refine in Fixed-L first, then increase sps via continuation if either endpoint exceeds target eps.
        if (!continueSpsUntilEndpoints(eps0_target, eps1_target, tol, 1e-12, 2, -1, min_damp, std::max(max_iter, 100), verbose)) {
            restore_mode();
            return false;
        }

        double use_eps0 = eps0_target;
        double use_eps1 = eps1_target;

        endpointDistances(d0, d1);
        if ((d0 <= use_eps0) && (d1 <= use_eps1)) {
            // Subinterval-adapted dense sampling: 16 points per mesh subinterval
            constexpr size_t S_sub = 16;
            const size_t n_sub = m_nnodes - 1;
            const size_t M = n_sub * S_sub + 1;
            std::vector<double> ts(M), ys(M * m_node), ds(M);
            for (size_t k = 0; k < n_sub; k++) {
                const double t_left = m_t[k];
                const double hk = m_h[k];
                for (size_t s = 0; s < S_sub; s++) {
                    ts[k * S_sub + s] = t_left + ((double)s / (double)S_sub) * hk;
                }
            }
            ts[M - 1] = 1.0;
            denseOutput(ts.data(), M, ys.data());

            size_t ipk = 0;
            double peak_d = -1.0;
            for (size_t k = 0; k < M; k++) {
                double sq = 0.0;
                for (size_t j = 0; j < m_node; j++) {
                    const double e = ys[k * m_node + j] - m_yhat[j];
                    sq += e * e;
                }
                ds[k] = std::sqrt(sq);
                if (ds[k] > peak_d) {
                    peak_d = ds[k];
                    ipk = k;
                }
            }

            if ((peak_d > use_eps0) && (peak_d > use_eps1) && (ipk > 0) && (ipk + 1 < M)) {
                std::vector<double> y_tmp(m_node), f_tmp(m_node);

                auto eval_tau = [&](double tau, double &dist_out, double &trans_out, double &dot_out) {
                    denseOutput(&tau, 1, y_tmp.data());
                    if (m_standing_wave) {
                        m_sw_ctx.evalSpatialDerivative(y_tmp.data(), m_p, f_tmp.data());
                    }
                    else {
                        m_func(y_tmp.data(), m_p, f_tmp.data());
                    }
                    double d_sq = 0.0, f_sq = 0.0, dot = 0.0;
                    for (size_t j = 0; j < m_node; j++) {
                        const double e = y_tmp[j] - m_yhat[j];
                        d_sq += e * e;
                        f_sq += f_tmp[j] * f_tmp[j];
                        dot += e * f_tmp[j];
                    }
                    dist_out = std::sqrt(d_sq);
                    const double fn = std::sqrt(f_sq);
                    dot_out = dot;
                    trans_out = std::abs(dot) / std::max(dist_out * fn, 1e-30);
                };

                auto eval_sample_trans = [&](size_t k, double &trans_out, double &dot_out) {
                    const double *yk = &ys[k * m_node];
                    if (m_standing_wave) {
                        m_sw_ctx.evalSpatialDerivative(yk, m_p, f_tmp.data());
                    }
                    else {
                        m_func(yk, m_p, f_tmp.data());
                    }
                    double f_sq = 0.0, dot = 0.0;
                    for (size_t j = 0; j < m_node; j++) {
                        const double e = yk[j] - m_yhat[j];
                        f_sq += f_tmp[j] * f_tmp[j];
                        dot += e * f_tmp[j];
                    }
                    dot_out = dot;
                    trans_out = std::abs(dot) / std::max(ds[k] * std::sqrt(f_sq), 1e-30);
                };

                auto bisect_left = [&](double target, double &tau_out, double &trans_out) {
                    if (d0 >= target) {
                        tau_out = 0.0;
                        double dist_unused = 0.0, dot_unused = 0.0;
                        eval_tau(0.0, dist_unused, trans_out, dot_unused);
                        return;
                    }
                    size_t k_lo = 0;
                    for (size_t k = 0; k < ipk; k++) {
                        if (ds[k] <= target) {
                            k_lo = k;
                        }
                        else {
                            break;
                        }
                    }
                    double a = ts[k_lo], b = ts[std::min(k_lo + 1, ipk)];
                    double dist_mid = 0.0, trans_mid = 0.0, dot_mid = 0.0;
                    for (int it = 0; it < 50; it++) {
                        const double mid = 0.5 * (a + b);
                        eval_tau(mid, dist_mid, trans_mid, dot_mid);
                        if (dist_mid <= target) {
                            a = mid;
                        }
                        else {
                            b = mid;
                        }
                    }
                    tau_out = 0.5 * (a + b);
                    eval_tau(tau_out, dist_mid, trans_out, dot_mid);
                };

                auto bisect_right = [&](double target, double &tau_out, double &trans_out) {
                    if (d1 >= target) {
                        tau_out = 1.0;
                        double dist_unused = 0.0, dot_unused = 0.0;
                        eval_tau(1.0, dist_unused, trans_out, dot_unused);
                        return;
                    }
                    size_t k_hi = M - 1;
                    for (size_t k = M - 1; k > ipk; k--) {
                        if (ds[k] <= target) {
                            k_hi = k;
                        }
                        else {
                            break;
                        }
                    }
                    double a = ts[std::max(ipk, k_hi - 1)], b = ts[k_hi];
                    double dist_mid = 0.0, trans_mid = 0.0, dot_mid = 0.0;
                    for (int it = 0; it < 50; it++) {
                        const double mid = 0.5 * (a + b);
                        eval_tau(mid, dist_mid, trans_mid, dot_mid);
                        if (dist_mid <= target) {
                            b = mid;
                        }
                        else {
                            a = mid;
                        }
                    }
                    tau_out = 0.5 * (a + b);
                    eval_tau(tau_out, dist_mid, trans_out, dot_mid);
                };

                double tau0 = 0.0, tau1 = 1.0;
                double trans0 = 1.0, trans1 = 1.0;
                bisect_left(use_eps0, tau0, trans0);
                bisect_right(use_eps1, tau1, trans1);

                // Saddle-focus / low-transversality protection in auto mode
                if (allow_target_adjust && (d0 < use_eps0) && (leftTailOscillatory() || (trans0 < min_transversality))) {
                    const double band_lo = std::max(d0, 0.3 * use_eps0);
                    const double band_hi = std::min(0.5 * peak_d, 3.0 * use_eps0);
                    double best_trans_dir = -1.0;
                    double best_tau_dir = tau0;
                    double best_eps_dir = use_eps0;
                    double best_trans_any = trans0;
                    double best_tau_any = tau0;
                    double best_eps_any = use_eps0;
                    for (size_t k = 0; k < ipk; k++) {
                        if ((ds[k] >= band_lo) && (ds[k] <= band_hi)) {
                            double tk = 0.0, dotk = 0.0;
                            eval_sample_trans(k, tk, dotk);
                            if ((dotk > 0.0) && (tk > best_trans_dir)) {
                                best_trans_dir = tk;
                                best_tau_dir = ts[k];
                                best_eps_dir = ds[k];
                            }
                            if (tk > best_trans_any) {
                                best_trans_any = tk;
                                best_tau_any = ts[k];
                                best_eps_any = ds[k];
                            }
                        }
                    }
                    if ((best_trans_dir >= 0.25) && (best_trans_dir > trans0)) {
                        tau0 = best_tau_dir;
                        use_eps0 = best_eps_dir;
                        trans0 = best_trans_dir;
                    }
                    else if (best_trans_any > trans0) {
                        tau0 = best_tau_any;
                        use_eps0 = best_eps_any;
                        trans0 = best_trans_any;
                    }
                }

                if (allow_target_adjust && (d1 < use_eps1) && (rightTailOscillatory() || (trans1 < min_transversality))) {
                    const double band_lo = std::max(d1, 0.3 * use_eps1);
                    const double band_hi = std::min(0.5 * peak_d, 3.0 * use_eps1);
                    double best_trans_dir = -1.0;
                    double best_tau_dir = tau1;
                    double best_eps_dir = use_eps1;
                    double best_trans_any = trans1;
                    double best_tau_any = tau1;
                    double best_eps_any = use_eps1;
                    for (size_t k = M - 1; k > ipk; k--) {
                        if ((ds[k] >= band_lo) && (ds[k] <= band_hi)) {
                            double tk = 0.0, dotk = 0.0;
                            eval_sample_trans(k, tk, dotk);
                            if ((dotk < 0.0) && (tk > best_trans_dir)) {
                                best_trans_dir = tk;
                                best_tau_dir = ts[k];
                                best_eps_dir = ds[k];
                            }
                            if (tk > best_trans_any) {
                                best_trans_any = tk;
                                best_tau_any = ts[k];
                                best_eps_any = ds[k];
                            }
                        }
                    }
                    if ((best_trans_dir >= 0.25) && (best_trans_dir > trans1)) {
                        tau1 = best_tau_dir;
                        use_eps1 = best_eps_dir;
                        trans1 = best_trans_dir;
                    }
                    else if (best_trans_any > trans1) {
                        tau1 = best_tau_any;
                        use_eps1 = best_eps_any;
                        trans1 = best_trans_any;
                    }
                }

                if ((tau1 > tau0 + 1e-6) && ((tau0 > 1e-12) || (tau1 < 1.0 - 1e-12))) {
                    const double span = tau1 - tau0;
                    const double inv_span = 1.0 / span;
                    const double knot_tol = 1e-6 * span;

                    std::vector<double> t_trim;
                    t_trim.reserve(m_nnodes + 2);
                    t_trim.push_back(0.0);
                    for (size_t k = 0; k < m_nnodes; k++) {
                        if ((m_t[k] > tau0 + knot_tol) && (m_t[k] < tau1 - knot_tol)) {
                            t_trim.push_back((m_t[k] - tau0) * inv_span);
                        }
                    }
                    t_trim.push_back(1.0);

                    const size_t nn_new = t_trim.size();
                    const size_t np_cap = pulse_max_nparam;
                    const size_t N_new = getNumberOfUnknowns(nn_new, c_nstages, m_node, np_cap);
                    const size_t lwork_new = getLWork(nn_new, c_nstages, m_node, np_cap);

                    T *t_new = (T *)malloc(nn_new * sizeof(T));
                    T *h_new = (T *)malloc((nn_new - 1) * sizeof(T));
                    memcpy(t_new, t_trim.data(), nn_new * sizeof(T));
                    diff(t_new, nn_new, h_new);

                    const std::vector<double> tc_new = generatePlottablePoints(t_new, nn_new, h_new);
                    const size_t N_y = tc_new.size();
                    std::vector<double> tc_map(N_y);
                    for (size_t k = 0; k < N_y; k++) {
                        tc_map[k] = tau0 + span * tc_new[k];
                    }

                    T *state_curr_new = (T *)calloc(N_new, sizeof(T));
                    T *state_prev_new = (T *)calloc(N_new, sizeof(T));
                    T *state_next_new = (T *)calloc(N_new, sizeof(T));
                    T *nullspacev_new = (T *)calloc(N_new, sizeof(T));
                    T *ypold_new = (T *)calloc(N_new, sizeof(T));
                    T *work_new = (T *)calloc(lwork_new, sizeof(T));

                    denseOutput(tc_map.data(), N_y, state_curr_new);
                    memcpy(state_prev_new, state_curr_new, N_y * m_node * sizeof(T));

                    m_p[m_sps_idx] *= span;
                    computeYp(state_curr_new, m_p, h_new, nn_new, ypold_new);

                    free(m_t);
                    m_t = t_new;
                    free(m_h);
                    m_h = h_new;
                    free(m_state_curr);
                    m_state_curr = state_curr_new;
                    free(m_state_prev);
                    m_state_prev = state_prev_new;
                    free(m_state_next);
                    m_state_next = state_next_new;
                    free(m_nullspacev);
                    m_nullspacev = nullspacev_new;
                    free(m_ypold);
                    m_ypold = ypold_new;
                    free(m_work);
                    m_work = work_new;
                    m_nnodes = nn_new;

                    setFreeLength(false);
                    onGridAdapted(nn_new);
                    m_proj_ws.resetReference();
                    onParametersUpdated(m_p);
                    onStepAccepted();

                    // If trimmed residual is > 1e-5, run a quick Fixed-L polish before enabling Free-L
                    const int saved_nparam = m_nparam;
                    m_nparam = 1;
                    const size_t N_fix = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, 1);
                    m_state_curr[N_fix - 1] = m_p[m_pmask[0]];
                    evaluateResidual(m_state_curr, m_state_prev, m_ypold, m_p, m_work, m_work + N_fix);
                    const double rnorm_trim = norm2(m_work, N_fix);
                    m_nparam = saved_nparam;
                    if (!std::isfinite(rnorm_trim) || (rnorm_trim > 1e-5)) {
                        if (!solveTWave(1, bounds, tol > 0.0 ? tol : 1e-12, min_damp, max_iter, false)) {
                            onStepAccepted();
                        }
                    }

                    setEndpointDistances(use_eps0, use_eps1);
                    setFreeLength(true);
                    if (saved_alpha > 0 && saved_alpha != m_sps_idx) {
                        m_pmask[2] = saved_alpha;
                    }
                    PulseCollocator trimmed_backup{ *this };
                    if (!solveTWave(2, bounds, tol, min_damp, max_iter, verbose)) {
                        onStepAccepted();
                        return true;
                    }
                    copyPulseDataIntoSelf(trimmed_backup);
                }
            }
        }

        // Fallback: log-space homotopy in (log(eps0), log(eps1)) with adaptive step halving
        setFreeLength(true);
        if (saved_alpha > 0 && saved_alpha != m_sps_idx) {
            m_pmask[2] = saved_alpha;
        }
        double c0 = 0.0, c1 = 0.0;
        endpointDistances(c0, c1);
        if ((c0 <= 0.0) || (c1 <= 0.0)) {
            restore_mode();
            return false;
        }
        setEndpointDistances(c0, c1);

        double log_c0 = std::log(c0);
        double log_c1 = std::log(c1);
        const double log_t0 = std::log(use_eps0);
        const double log_t1 = std::log(use_eps1);
        double frac = 1.0;

        for (int step = 0; step < 40; step++) {
            const double dlog0 = log_t0 - log_c0;
            const double dlog1 = log_t1 - log_c1;
            const double max_rem = std::max(std::abs(dlog0), std::abs(dlog1));
            if (max_rem <= 1e-13) {
                setEndpointDistances(use_eps0, use_eps1);
                return true;
            }
            const double step_scale = std::min(1.0, frac * std::min(1.0, 0.7 / max_rem));
            const double next_log0 = log_c0 + step_scale * dlog0;
            const double next_log1 = log_c1 + step_scale * dlog1;
            const double next0 = (step_scale >= 1.0 - 1e-14) ? use_eps0 : std::exp(next_log0);
            const double next1 = (step_scale >= 1.0 - 1e-14) ? use_eps1 : std::exp(next_log1);

            PulseCollocator backup{ *this };
            setEndpointDistances(next0, next1);
            if (solveTWave(2, bounds, tol, min_damp, max_iter, false)) {
                copyPulseDataIntoSelf(backup);
                frac *= 0.5;
                if (frac < 1e-4) {
                    restore_mode();
                    return false;
                }
                continue;
            }
            onStepAccepted();
            log_c0 = std::log(next0);
            log_c1 = std::log(next1);
            frac = std::min(1.0, frac * 1.5);
            if (step_scale >= 1.0 - 1e-14) {
                setEndpointDistances(use_eps0, use_eps1);
                return true;
            }
        }
        restore_mode();
        return false;
    }

    bool PulseCollocator::autoInitializePulse(const PulseAutoInitConfig &cfg, const bool use_free_length, const int parnum)
    {
        setFreeLength(false);
        ContinuationBounds dummy_bounds{};
        const double solve_tol = (cfg.solve_tol > 0.0) ? cfg.solve_tol : 1e-12;
        if (solveTWave(1, dummy_bounds, solve_tol, cfg.min_damp, cfg.max_iter, false)) {
            return false;
        }
        onStepAccepted();

        const PulseTailMetrics m = computeTailMetrics();
        if (m.amplitude <= 1e-12) {
            return false;
        }

        const double A = m.amplitude;
        const double geps = (cfg.solve_geps > 0.0) ? cfg.solve_geps : 1e-12;
        const double eps_floor = std::max(1e-6 * A, 1e4 * geps * A);
        const double eps_ceil = std::max(1e-3 * A, eps_floor);
        double t0 = std::clamp(cfg.eps_rel * A, eps_floor, eps_ceil);
        double t1 = t0;

        if (!continueSpsToCriteria(t0, t1, eps_floor, cfg.lin_tol, cfg.speed_tol, true, solve_tol, geps, cfg.solve_min_nodes, cfg.solve_max_nodes, cfg.min_damp, cfg.max_iter, cfg.verbose, cfg.max_sps_steps)) {
            return false;
        }

        if (use_free_length) {
            setFreeLength(true);
            if (parnum > 0) {
                setContinuationParameter(parnum);
            }
            return prepareFreeLengthTarget(t0, t1, solve_tol, cfg.min_damp, cfg.max_iter, cfg.verbose, true, cfg.min_transversality);
        }

        T d0 = 0.0, d1 = 0.0;
        endpointDistances(d0, d1);
        setEndpointDistances(d0, d1);
        if (parnum > 0) {
            setContinuationParameter(parnum);
        }
        return true;
    }

    bool PulseCollocator::warmupFreeLengthFromPeriodic(const T solve_tol, const T min_damp, const int max_iter, const int parnum, const bool verbose)
    {
        setFreeLength(false);
        ContinuationBounds bounds{};
        const bool fixed_failed = solveTWave(1, bounds, solve_tol, min_damp, max_iter, false);
        if (!fixed_failed) {
            double d0_settled = 0.0, d1_settled = 0.0;
            endpointDistances(d0_settled, d1_settled);
            const size_t npts = NUnknowns() / m_node;
            double peak_d2 = 0.0;
            for (size_t k = 0; k < npts; k++) {
                double d2 = 0.0;
                for (size_t j = 0; j < m_node; j++) {
                    const double diff_j = m_state_curr[k * m_node + j] - m_yhat[j];
                    d2 += diff_j * diff_j;
                }
                peak_d2 = std::max(peak_d2, d2);
            }
            const double eps_floor = std::min(1e-6, 1e-3 * std::sqrt(peak_d2));
            if ((d0_settled < eps_floor) || (d1_settled < eps_floor)) {
                const double t0 = std::max(d0_settled, eps_floor);
                const double t1 = std::max(d1_settled, eps_floor);
                setFreeLength(true);
                if (parnum > 0) {
                    setContinuationParameter(parnum);
                }
                return prepareFreeLengthTarget(t0, t1, solve_tol, min_damp, max_iter, verbose);
            }
            setEndpointDistances(d0_settled, d1_settled);
        }
        setFreeLength(true);
        if (parnum > 0) {
            setContinuationParameter(parnum);
        }
        return !fixed_failed;
    }

    void PulseCollocator::evaluatePulseResidual(RP(T) residual, RP(T) yp) const
    {
        evaluateResidual(m_state_curr, m_state_prev, m_ypold, m_p, residual, yp);
    }

    void PulseCollocator::updatePulseJacobianColmat(RP(T) v)
    {
        const size_t N = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, (size_t)m_nparam);
        for (size_t i = 0; i < (size_t)m_nparam; i++) {
            m_state_curr[N - (size_t)m_nparam + i] = m_p[m_pmask[i]];
        }
        onParametersUpdated(m_p);
        generateJacobianColmat(m_state_curr, m_state_prev, m_ypold, m_p, m_work, v ? v : m_nullspacev);
    }

    void PulseCollocator::pulseJacobianGemv(const T beta, RP(T) y, const T alpha, const RP(T) x) const
    {
        m_colmat.gemv(beta, y, alpha, x);
    }

    void PulseCollocator::pulseJacobianSolve(const RP(T) b, RP(T) x)
    {
        m_colmat.solve(b, x);
    }

    int PulseCollocator::setupABPencilForSpectrum(T **A, T **B, const bool include_c)
    {
        const int saved_nparam = m_nparam;
        m_nparam = include_c ? 1 : 0;
        const size_t N = getNumberOfUnknowns(m_nnodes, c_nstages, m_node, (size_t)m_nparam);

        generateJacobianColmat(m_state_curr, m_state_prev, m_ypold, m_p, m_work, m_nullspacev);
        *A = m_colmat.dense(false);
        *B = (T *)calloc(N * N, sizeof(T));
        fillSpectrumMassMatrix(N, *B);

        m_nparam = saved_nparam;
        return (int)N;
    }

    void PulseCollocator::essentialSpectrumCurve(std::vector<T> &ess_real, std::vector<T> &ess_imag, const size_t nk, T k_max) const
    {
        ess_real.clear();
        ess_imag.clear();

        const size_t ndiff = m_diffusion.size();
        if (((!m_standing_wave) && (m_fjac == nullptr)) || (m_yhat == nullptr) || (m_p == nullptr) || (nk == 0) || (m_node <= ndiff)) {
            return;
        }
        const T sps = m_p[m_sps_idx];
        if ((sps <= 0.0) || !std::isfinite(sps)) {
            return;
        }

        const size_t n_ode = m_node - ndiff;
        const T inv_sps = 1.0 / sps;
        const T c = m_standing_wave ? 0.0 : waveSpeed();

        size_t *ode_to_twave = (size_t *)malloc(n_ode * sizeof(size_t));
        int *ode_diff_row = (int *)malloc(n_ode * sizeof(int));
        T *D_ode = (T *)calloc(n_ode, sizeof(T));
        size_t tw_idx = 0;
        for (size_t i = 0; i < n_ode; i++) {
            ode_to_twave[i] = tw_idx++;
            ode_diff_row[i] = -1;
            for (size_t d = 0; d < ndiff; d++) {
                if ((size_t)m_diffusion[d].first == i) {
                    ode_diff_row[i] = (int)tw_idx;
                    D_ode[i] = m_diffusion[d].second;
                    tw_idx++;
                    break;
                }
            }
        }

        const size_t n2 = n_ode * n_ode;
        T *J_twave = nullptr;
        T *J_ode_col = (T *)malloc(n2 * sizeof(T));
        if (m_standing_wave) {
            T *yhat_ode = (T *)malloc(n_ode * sizeof(T));
            T *J_ode_row = (T *)malloc(n2 * sizeof(T));
            for (size_t i = 0; i < n_ode; i++) {
                yhat_ode[i] = m_yhat[ode_to_twave[i]];
            }
            m_sw_ctx.fjac_ode(yhat_ode, m_p, J_ode_row);
            for (size_t i = 0; i < n_ode; i++) {
                for (size_t j = 0; j < n_ode; j++) {
                    J_ode_col[j * n_ode + i] = J_ode_row[i * n_ode + j];
                }
            }
            free(yhat_ode);
            free(J_ode_row);
        }
        else {
            J_twave = (T *)malloc(m_node * m_node * sizeof(T));
            m_fjac(m_yhat, m_p, J_twave);

            for (size_t i = 0; i < n_ode; i++) {
                const int diff_row = ode_diff_row[i];
                const size_t state_row = ode_to_twave[i];
                const T Di = D_ode[i];
                for (size_t j = 0; j < n_ode; j++) {
                    const size_t col_idx = ode_to_twave[j];
                    T val = 0.0;
                    if (diff_row >= 0) {
                        val = -Di * inv_sps * J_twave[(size_t)diff_row * m_node + col_idx];
                    }
                    else {
                        val = c * inv_sps * J_twave[state_row * m_node + col_idx];
                    }
                    J_ode_col[j * n_ode + i] = val;
                }
            }
        }

        T *M_col = (T *)malloc(n2 * sizeof(T));
        T *wr = (T *)malloc(n_ode * sizeof(T));
        T *wi = (T *)malloc(n_ode * sizeof(T));

        const int n_int = (int)n_ode;
        T work_query = 0.0;
        int info = 0;
        dgeev("N", "N", n_int, M_col, n_int, wr, wi, nullptr, 1, nullptr, 1, &work_query, -1, &info);
        const int lwork = std::max(1, (int)work_query);
        T *work = (T *)malloc((size_t)lwork * sizeof(T));

        if (k_max <= 0.0) {
            k_max = 20.0;
        }

        const size_t total_pts = (nk > 1) ? ((2 * nk - 1) * n_ode) : n_ode;
        ess_real.reserve(total_pts);
        ess_imag.reserve(total_pts);

        const T inv_sinh6 = 1.0 / std::sinh(6.0);
        for (size_t idx = 0; idx < nk; idx++) {
            const T s = (nk > 1) ? ((T)idx / (T)(nk - 1)) : 0.0;
            const T k = k_max * std::sinh(6.0 * s) * inv_sinh6;
            const T k2 = k * k;

            memcpy(M_col, J_ode_col, n2 * sizeof(T));
            for (size_t i = 0; i < n_ode; i++) {
                M_col[i * n_ode + i] -= k2 * D_ode[i];
            }

            info = 0;
            dgeev("N", "N", n_int, M_col, n_int, wr, wi, nullptr, 1, nullptr, 1, work, lwork, &info);
            if (info != 0) {
                continue;
            }
            for (size_t r = 0; r < n_ode; r++) {
                ess_real.push_back(wr[r]);
                ess_imag.push_back(wi[r] + c * k);
                if (k > 0.0) {
                    ess_real.push_back(wr[r]);
                    ess_imag.push_back(wi[r] - c * k);
                }
            }
        }

        free(work);
        free(wi);
        free(wr);
        free(M_col);
        free(J_ode_col);
        free(J_twave);
        free(D_ode);
        free(ode_diff_row);
        free(ode_to_twave);
    }

    void PulseCollocator::writePulseHeader(H5::H5File &file, const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &branch_name) const
    {
        const int alpha_idx = (m_pmask[contNParam() - 1] >= 0) ? m_pmask[contNParam() - 1] : m_sps_idx;
        const int vis_pmask[max_nparam] = { 0, alpha_idx };
        const ModelMetadata meta = complete_model_metadata(m_model_meta, name, parameter_set, parameter, m_node, m_np, m_diffusion);

        init_v2_file_header(file, meta, FileType::pulse_continuation, m_node, m_np, m_diffusion, 2.0 * m_spatial_period, alpha_idx);
        const std::string use_branch = branch_name.empty() ? "branch_0" : branch_name;
        init_v2_branch_group(file, use_branch, BranchType::pulse, c_nstages, c_P, vis_pmask, m_np, "", -1, 0, m_standing_wave, m_free_length, m_pmask, m_sps_idx, m_eps0, m_eps1, "projection");
    }

    void PulseCollocator::writePulseSolutionGroup(H5::H5File &file, const std::string &branch_path, const int index, const SolutionTypes solution_type, const bool append_summary) const
    {
        const hsize_t N = (hsize_t)getNumberOfUnknowns(m_nnodes, c_nstages, m_node, maxNParam());
        H5::Group branch_grp = file.openGroup(branch_path);
        H5::Group sols_grp = branch_grp.openGroup("solutions");
        H5::Group group = sols_grp.createGroup(fmt::format("{}", index));

        T d0 = 0.0, d1 = 0.0;
        endpointDistances(d0, d1);
        const double L = spatialPeriod();
        const double norm_nv = solutionNorm(false);
        const double norm_wv = solutionNorm(true);
        const int alpha_idx = (m_pmask[contNParam() - 1] >= 0) ? m_pmask[contNParam() - 1] : m_sps_idx;
        const double param_val = (alpha_idx >= 0 && (size_t)alpha_idx < m_np) ? m_p[alpha_idx] : 0.0;
        const double c_val = waveSpeed();

        write_attr_str(group, "solution_type", solution_type_name(solution_type));
        write_attr<uint64_t>(group, "solution_type_id", (uint64_t)solution_type);
        write_attr<double>(group, "wave_speed", c_val);
        write_attr<double>(group, "parameter", param_val);
        write_attr<double>(group, "domain_length", L);
        write_attr<double>(group, "norm_l2", norm_nv);
        write_attr<double>(group, "norm_l2_with_deriv", norm_wv);
        write_attr<size_t>(group, "nnodes", m_nnodes);
        write_attr<double>(group, "eps0", d0);
        write_attr<double>(group, "eps1", d1);
        write_attr<int>(group, "ns", (int)m_proj_ws.m_ns);
        write_attr<int>(group, "nu", (int)m_proj_ws.m_nu);

        const size_t npts = (m_nnodes - 1) * (c_nstages + 1) + 1;
        std::vector<double> x_grid = plottablePoints();
        for (double &xv : x_grid) {
            xv *= L;
        }

        ::serialize<double, 1>(group, "p", m_p, { m_np });
        ::serialize<double, 1>(group, "x", x_grid.data(), { (hsize_t)npts });
        ::serialize<double, 2>(group, "u", m_state_curr, { (hsize_t)npts, (hsize_t)m_node });
        ::serialize<double, 1>(group, "yhat", m_yhat, { m_node });

        H5::Group solver_grp = group.createGroup("solver");
        ::serialize<double, 1>(solver_grp, "t", m_t, { m_nnodes });
        ::serialize<double, 1>(solver_grp, "h", m_h, { m_nnodes - 1 });
        ::serialize<double, 1>(solver_grp, "state_prev", m_state_prev, { N });
        ::serialize<double, 1>(solver_grp, "state_next", m_state_next, { N });
        ::serialize<double, 1>(solver_grp, "nullspacev", m_nullspacev, { N });
        ::serialize<double, 1>(solver_grp, "ypold", m_ypold, { N });

        if (append_summary) {
            BranchSummaryStep step;
            step.parameter = param_val;
            step.wave_speed = c_val;
            step.domain_length = L;
            step.norm_l2 = norm_nv;
            step.solution_type = (int)solution_type;
            step.n_unstable = -1;
            step.p = m_p;
            step.eps0 = d0;
            step.eps1 = d1;
            append_v2_branch_summary(branch_grp, BranchType::pulse, step, m_np);
        }
    }

    void PulseCollocator::serializePulse(const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix, const SolutionTypes solution_type)
    {
        if (m_serialization_index == -1) {
            m_serialization_index = 0;
            std::filesystem::path p_prefix(prefix);
            if (!prefix.empty()) {
                std::filesystem::create_directories(prefix);
            }
            std::filesystem::path p_name(fmt::format("{}-{}-{}-{}.h5", name, parameter_set, parameter, tag));
            std::filesystem::path p_fpath = p_prefix / p_name;
            m_serialization_file = H5::H5File(p_fpath.string(), H5F_ACC_TRUNC);
            const std::string use_branch = m_serialization_branch.empty() ? "branch_0" : m_serialization_branch;
            writePulseHeader(m_serialization_file, name, parameter_set, parameter, use_branch);
            m_serialization_branch_path = fmt::format("branches/{}", use_branch);
        }

        writePulseSolutionGroup(m_serialization_file, m_serialization_branch_path, m_serialization_index, solution_type, true);
        m_serialization_index++;
    }

    void PulseCollocator::serializePulseToFile(const std::string &file_path, const std::string &name, const SolutionTypes solution_type) const
    {
        const std::filesystem::path out_path(file_path);
        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        H5::H5File file(out_path.string(), H5F_ACC_TRUNC);
        const std::string use_branch = m_serialization_branch.empty() ? "branch_0" : m_serialization_branch;
        writePulseHeader(file, name, m_model_meta.parameter_set.empty() ? "default" : m_model_meta.parameter_set, m_model_meta.continuation_parameter, use_branch);
        writePulseSolutionGroup(file, fmt::format("branches/{}", use_branch), 0, solution_type, true);
    }

    PulseCollocator PulseCollocator::initFromRadauResult(const RadauIVPInitializer &init, const RadauIVPResult &res, const size_t ncol, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const size_t node_twave, const size_t np, const T *p_in, const std::vector<std::pair<int, T>> &diffusion, const T spatial_period_unscaled, const T steady_tol, const bool quiet, const T *yhat_init, const bool free_length, const T eps0, const T eps1, const bool center_tail)
    {
        if (!report_radau_ivp_result(res, steady_tol, quiet)) {
            throw std::runtime_error("[PulseCollocator] Radau IVP wave collapsed to a spatially uniform state");
        }
        if ((ncol < 1) || (ncol > (GL_methods.size() - 1))) {
            throw std::invalid_argument(fmt::format("Invalid number of collocation points {} (1-{} supported)", ncol, GL_methods.size() - 1));
        }

        size_t nnodes_out = 0;
        double *t_out = nullptr;
        double *u_out = nullptr;
        double wave_speed_out = res.wave_speed;
        init.exportInitialData(nnodes_out, &t_out, &u_out, wave_speed_out);

        std::vector<T> p_init(p_in, p_in + np);
        p_init[0] = (wave_speed_out != 0.0) ? wave_speed_out : 0.014658;

        Collocator col(ncol, func, fjac, pjac, node_twave, nnodes_out, t_out, u_out, np, p_init.data(), diffusion, 0.5 * spatial_period_unscaled);
        free(t_out);
        free(u_out);

        std::vector<T> endpoint_yhat;
        const T *use_yhat = yhat_init;
        if (use_yhat == nullptr) {
            endpoint_yhat.resize(node_twave);
            const T *y0 = col.y();
            const T *yn = &col.y()[col.NUnknowns() - node_twave];
            for (size_t i = 0; i < node_twave; i++) {
                endpoint_yhat[i] = 0.5 * (y0[i] + yn[i]);
            }
            use_yhat = endpoint_yhat.data();
        }

        return PulseCollocator(col, fpjac, fhess_vec, use_yhat, free_length, eps0, eps1, center_tail);
    }

    PulseCollocator PulseCollocator::initFromODEWithRadau(const size_t ncol, func_t func_ode, func_t fjac_ode, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const size_t node_ode, const size_t Nx_ode, const RP(T) rest_state_ode, const T tf_ode, const std::tuple<double, double, double> &stim, const std::vector<std::pair<int, T>> &diffusion, const T L, const size_t np, const T *p_in, const RadauIVPConfig &radau_cfg, const T *yhat_init, const bool free_length, const T eps0, const T eps1, const bool center_tail, const bool refine_rest_state)
    {
        if (func_ode == nullptr || fjac_ode == nullptr) {
            throw std::runtime_error("[PulseCollocator] model library is missing func_ode or fjac_ode");
        }
        if (tf_ode <= 0.0) {
            throw std::invalid_argument("--time-ode must be positive");
        }
        if (L <= 0.0) {
            throw std::invalid_argument("[PulseCollocator] domain length L must be positive");
        }

        std::vector<double> rest_ode_work(rest_state_ode, rest_state_ode + node_ode);
        std::vector<double> x_ode = linspace(0.0, L, Nx_ode);
        std::vector<double> teval = linspace(0.0, tf_ode, Nx_ode);
        std::vector<double> y_ode(Nx_ode * node_ode);

        run_local_ode_pulse(func_ode, fjac_ode, p_in, Nx_ode, node_ode, rest_ode_work.data(), tf_ode, stim, teval, y_ode.data(), false, refine_rest_state, false);

        std::vector<T> p_init(p_in, p_in + np);
        const size_t node_twave = node_ode + diffusion.size();
        RadauIVPInitializer init;
        RadauIVPResult res;
        {
            OpenBLASThreadContext __openblas_context(1);
            init.initFromODEProfile(func, fjac, pjac, node_ode, diffusion, L, p_init.data(), np, Nx_ode, x_ode.data(), y_ode.data(), tf_ode, radau_cfg);
            res = init.run();
        }

        return initFromRadauResult(init, res, ncol, func, fjac, pjac, fpjac, fhess_vec, node_twave, np, p_init.data(), diffusion, L, radau_cfg.steady_tol, radau_cfg.quiet, yhat_init, free_length, eps0, eps1, center_tail);
    }

    PulseCollocator PulseCollocator::initFromNodalDAEWithRadau(const size_t ncol, func_t func, func_t fjac, pjac_t pjac, fpjac_t fpjac, fhess_vec_t fhess_vec, const size_t node_twave, const size_t nn_init, const T *t_init, const T *y_nodal, const T c_init, const std::vector<std::pair<int, T>> &diffusion, const T L, const size_t np, const T *p_in, const RadauIVPConfig &radau_cfg, const T *yhat_init, const bool free_length, const T eps0, const T eps1, const bool center_tail)
    {
        return build_pulse_from_dae_radau(ncol, func, fjac, pjac, fpjac, fhess_vec, node_twave, nn_init, t_init, [&](size_t npts, const double *xi, double *y_out) { interp(y_out, npts, xi, t_init, y_nodal, (ptrdiff_t)nn_init, (ptrdiff_t)node_twave); }, c_init, diffusion, L, np, p_in, radau_cfg, yhat_init, free_length, eps0, eps1, center_tail);
    }

    PulseCollocator PulseCollocator::initFromCollocatorWithRadau(const size_t ncol, const Collocator &src_col, fpjac_t fpjac, fhess_vec_t fhess_vec, const T L_override, const RadauIVPConfig &radau_cfg, const T *yhat_init, const bool free_length, const T eps0, const T eps1, const bool center_tail)
    {
        Collocator &col_mut = const_cast<Collocator &>(src_col);
        const size_t np = src_col.getNParam();
        std::vector<T> p_use(src_col.p(), src_col.p() + np);
        double L_use = src_col.unscaledSpatialPeriod();
        if (L_override > 0.0) {
            L_use = L_override;
#ifdef TEST_WAVE_NUMBER_PARAM
            const size_t sps_idx = np - 2;
#else
            const size_t sps_idx = np - 1;
#endif
            p_use[sps_idx] = 1.0;
        }

        return build_pulse_from_dae_radau(ncol, src_col.func(), src_col.fjac(), src_col.pjac(), fpjac, fhess_vec, src_col.getNode(), src_col.getNNodes(), col_mut.t(), [&](size_t npts, const double *xi, double *y_out) { src_col.denseOutput(xi, npts, y_out); }, src_col.waveSpeed(), src_col.getDiffusion(), L_use, np, p_use.data(), radau_cfg, yhat_init, free_length, eps0, eps1, center_tail);
    }

    void pulse_continuation_work_loop(PulseCollocator &collocator, const int parnum, ContinuationBounds &bounds, const int max_steps, const std::string &name, const std::string &parameter_set, const std::string &parameter, const std::string &tag, const std::string &prefix, const bool get_nullspace, const bool verbose)
    {
        bool need_to_break = false;
        bool failed_to_converge = false;
        bool already_failed = false;
        const double parmin = bounds.parmin;
        const double parmax = bounds.parmax;
        LocationBar pbar(parmin, parmax);

        signal(SIGINT, &pulse_sigint_handler);

        collocator.setContinuationParameter(parnum);
        double alpha = collocator.getContinuationParameterValue();
        double alpha_prev = alpha;
        if (get_nullspace) {
            collocator.generateNullspace();
        }

        collocator.serializePulse(name, parameter_set, parameter, tag, prefix);

        const bool check_speed_sign = bounds.stop_on_speed_sign_change && (!collocator.isStandingWave());
        double c_prev = collocator.waveSpeed();
        if (check_speed_sign) {
            if (c_prev < 0.0) {
                fmt::println(COLOR_YELLOW "[Warning]: initial wave speed is negative (c = {:.6e}). Continuation will stop if wave speed changes sign or reaches zero (pass --allow-speed-sign-change to disable)." COLOR_RESET, c_prev);
            }
            else if (c_prev == 0.0) {
                fmt::println(COLOR_YELLOW "[Warning]: initial wave speed is zero (c = 0). Pass --standing-wave for standing pulses, or --allow-speed-sign-change to disable wave-speed sign checks." COLOR_RESET);
            }
        }

        pulse_sigint_received = 0;
        int step = 0;
        while (!pulse_sigint_received && (step < max_steps)) {
            if (!((parmin <= alpha) && (alpha <= parmax))) {
                fmt::println("\n** out of bounds [{} \u2209 ({}, {})] **", alpha, parmin, parmax);
                break;
            }
            if (need_to_break) {
                break;
            }

            PulseCollocator backup{ collocator };
            const int nparam_cont = collocator.freeLength() ? 3 : 2;
            failed_to_converge = collocator.solveTWave(nparam_cont, bounds, 0.0, std::pow(0.5, 15), 100, verbose);

            if ((!already_failed) && failed_to_converge) {
                if (verbose) {
                    const size_t N = collocator.NUnknowns() + (size_t)nparam_cont;
                    double *res_buf = (double *)calloc(N, sizeof(double));
                    double *yp_buf = (double *)calloc(N, sizeof(double));
                    collocator.evaluatePulseResidual(res_buf, yp_buf);
                    const double rnorm = norm2(res_buf, N);
                    free(res_buf);
                    free(yp_buf);
                    double d0_f = 0.0, d1_f = 0.0;
                    collocator.endpointDistances(d0_f, d1_f);
                    fmt::println("\n[pulse-cont] step failed (||F||={:.3e}, L={:.3e}, eps=({:.2e}, {:.2e}), ds={:.3e}); retrying with dsmin", rnorm, collocator.spatialPeriod(), d0_f, d1_f, bounds.ds);
                }
                else {
                    puts("\nfailed");
                }
                collocator.copyPulseDataIntoSelf(backup);
                bounds.ds = TWIST::sign(bounds.ds) * bounds.dsmin;
                if (std::abs(bounds.ds) < (1e3 * std::numeric_limits<double>::epsilon())) {
                    puts("\n** breaking because ds is too small (likely at parmin/max) **");
                    break;
                }
                already_failed = true;
                continue;
            }

            if (!failed_to_converge && check_speed_sign) {
                const double c_curr = collocator.waveSpeed();
                const bool speed_crossed = ((c_prev > 0.0) && (c_curr <= 0.0)) || ((c_prev < 0.0) && (c_curr >= 0.0)) || ((c_prev == 0.0) && (c_curr < 0.0));
                if (speed_crossed) {
                    collocator.copyPulseDataIntoSelf(backup);
                    fmt::println(COLOR_YELLOW "\n** stopping pulse continuation because wave speed changed sign or reached zero ({:.6e} -> {:.6e}); pass --allow-speed-sign-change to disable **" COLOR_RESET, c_prev, c_curr);
                    break;
                }
                c_prev = c_curr;
            }

            alpha = collocator.getContinuationParameterValue();
            const double delta_alpha = alpha - alpha_prev;
            alpha_prev = alpha;
            const size_t nnodes = collocator.getNNodes();

            if (!failed_to_converge) {
                collocator.serializePulse(name, parameter_set, parameter, tag, prefix);
                already_failed = false;
                step++;
            }

            double d0 = 0.0, d1 = 0.0;
            collocator.endpointDistances(d0, d1);
            pbar.update(alpha, fmt::format(" | {: .6e} | c={: .4e} | L={:.3e} | eps=({:.2e},{:.2e}) | {:4d} | {:.3e} |", alpha, collocator.waveSpeed(), collocator.spatialPeriod(), d0, d1, nnodes, std::abs(bounds.ds)));

            const bool ds_too_small = std::abs(bounds.ds) < (1e3 * std::numeric_limits<double>::epsilon());
            const bool alpha_change_too_small = std::abs(delta_alpha) < (1e3 * std::numeric_limits<double>::epsilon() * std::max(std::abs(alpha), std::abs(alpha_prev)));

            if (failed_to_converge) {
                puts("\n** breaking because Newton iteration failed to converge **");
                break;
            }
            else if (ds_too_small) {
                puts("\n** breaking because ds is too small (likely at parmin/max) **");
                break;
            }
            else if (alpha_change_too_small) {
                puts("\n** breaking because change in continuation parameter is too small (likely at parmin/max) **");
                break;
            }
        }
        puts("");
        if (pulse_sigint_received) {
            fmt::println(COLOR_YELLOW "\n The pulse continuation loop has been interrupted by ctrl+C" COLOR_RESET);
        }
        pulse_sigint_received = 0;
        signal(SIGINT, SIG_DFL);
    }
} // namespace TWIST::Pulse

#endif
