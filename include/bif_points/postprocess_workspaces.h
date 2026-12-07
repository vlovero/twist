#pragma once

#include "colmat/tcolmat.h"
#include <cstddef>

namespace TWIST::Bifurcation
{
    /// @brief Reusable workspace for spatial Floquet period-doubling evaluation.
    struct SpatialFloquetPDWorkspace
    {
        TWIST::ColMat::Matrix m_mat;
        TWIST::ColMat::BoundaryConditions m_bc;
        double *m_buf_m = nullptr;
        double *m_buf_z = nullptr;
        double *m_buf_ar = nullptr;
        double *m_wr = nullptr;
        double *m_wi = nullptr;
        double *m_schur_work = nullptr;
        double *m_log_mag = nullptr;
        double **m_ptrs_m = nullptr;
        double **m_ptrs_z = nullptr;
        int *m_ipiv = nullptr;
        int *m_sgn = nullptr;
        int *m_is_real = nullptr;
        size_t m_cap_n = 0;
        size_t m_cap_m = 0;

        SpatialFloquetPDWorkspace() = default;
        SpatialFloquetPDWorkspace(const SpatialFloquetPDWorkspace &) = delete;
        SpatialFloquetPDWorkspace &operator=(const SpatialFloquetPDWorkspace &) = delete;
        ~SpatialFloquetPDWorkspace();

        void reserve(size_t n, size_t m);
    };

    /// @brief Reusable workspace for continuous-mesh branch point detection.
    struct BPDetectionWorkspace
    {
        double *m_t_prev = nullptr;
        double *m_h_prev = nullptr;
        double *m_tan_prev = nullptr;
        double *m_yp_prev = nullptr;
        double *m_v_curr = nullptr;
        double *m_e_last = nullptr;
        double *m_t_raw = nullptr;
        double *m_tan_interp = nullptr;
        double *m_yp_interp = nullptr;
        size_t m_cap_spatial = 0;
        size_t m_cap_nodes = 0;

        BPDetectionWorkspace() = default;
        BPDetectionWorkspace(const BPDetectionWorkspace &) = delete;
        BPDetectionWorkspace &operator=(const BPDetectionWorkspace &) = delete;
        ~BPDetectionWorkspace();

        void reserveNodes(size_t nnodes);
        void reserveSpatial(size_t n_total);
    };
} // namespace TWIST::Bifurcation
