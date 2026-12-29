#pragma once

#include "bif_points/bif_curve_types.h"
#include "collocator.h"
#include "colmat/tcolmat.h"
#include "libloader.h"
#include "shared.h"
#include <complex>
#include <cstddef>

namespace TWIST::Bifurcation
{
    /// @brief Exact symbolic second-derivative function pointers exported by compiled TWIST model libraries.
    struct SymbolicSecondDerivs
    {
        fpjac_t fpjac = nullptr;
        fhess_vec_t fhess_vec = nullptr;
        fcpjac_t fcpjac = nullptr;

        /// @brief Returns true if all required symbolic second-derivative callbacks are populated.
        bool isValid() const
        {
            return (fpjac != nullptr) && (fhess_vec != nullptr) && (fcpjac != nullptr);
        }
    };

    /// @brief Load exact symbolic second-derivative symbols (fpjac, fhess_vec, fcpjac) from a model library.
    /// @throws std::runtime_error with rebuild instructions if any symbol is missing.
    SymbolicSecondDerivs load_symbolic_second_derivs(const TWIST::LibHandle &handle, const std::string &model_name = "");

    /// @brief Fill the column-major spatial mass matrix M(c, L) and its analytical derivatives dM/dc and dM/dsps.
    void build_mass_matrix_and_derivs(ptrdiff_t node, const std::vector<int> &to_delete, const diffusion_t &diffusion, double L_phys, double sps, double speed, double *M_col, double *dM_dc_col, double *dM_dsps_col);

    /// @brief Minimally augmented Fold / Saddle-Node (and symmetry-breaking BP) evaluator.
    ///
    /// Defines g(Z, alpha, beta) in R via the nonsingular (N_sys + 2) x (N_sys + 2) bordered system:
    ///   [ F_Z  p_b ] [ v ]   [ 0 ]        [ F_Z^T  q_b ] [ w ]   [ 0 ]
    ///   [ q_b^T 0  ] [ g ] = [ 1 ],       [ p_b^T   0  ] [ g ] = [ 1 ]
    /// using a single O(N_sub) ColMat::Matrix factorization (solve + solveTranspose), and computes
    /// exact analytical gradients via stage-local symbolic fpjac, fhess_vec, and fcpjac.
    class FoldMATest
    {
    public:
        FoldMATest() = default;
        ~FoldMATest();

        FoldMATest(const FoldMATest &) = delete;
        FoldMATest &operator=(const FoldMATest &) = delete;

        /// @brief Evaluate g, right nullvector v (length N_sys + 1), and left nullvector w (length N_sys + 1).
        /// @param phase_row Integral phase condition row (length N_sys).
        /// @param p_b       Bordering column vector (length N_sys + 1: [p_b_Y, p_b_c]).
        /// @param q_b       Bordering row vector (length N_sys + 1: [q_b_Y, q_b_c]).
        void evaluate(const TWIST::Collocator &col, const double *Y, const double *p, const double *phase_row, const double *p_b, const double *q_b, double *v_out, double *w_out, double &g_out);

        /// @brief Compute exact analytical gradient of g w.r.t. (Y, c, p1, p2) and Cusp/BT indicators.
        /// @param g_Y_out     Output gradient w.r.t. Y (length N_sys).
        /// @param g_c_out     Output gradient w.r.t. wave speed c.
        /// @param g_p1_out    Output gradient w.r.t. continuation parameter 1.
        /// @param g_p2_out    Output gradient w.r.t. continuation parameter 2.
        /// @param cusp_out    Optional output for quadratic cusp coefficient a_CP = 0.5 * w^T F_ZZ[v, v].
        /// @param bt_out      Optional output for Bogdanov-Takens indicator w_Y^T B_spec v_Y.
        void evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, const double *v, const double *w, int p1_idx, int p2_idx, double *g_Y_out, double &g_c_out, double &g_p1_out, double &g_p2_out, double *cusp_out = nullptr, double *bt_out = nullptr);

    private:
        TWIST::ColMat::Matrix m_mat;
        TWIST::ColMat::BoundaryConditions m_bc;
        double *m_V = nullptr;
        double *m_rhs = nullptr;
        double *m_sol = nullptr;
        double *m_w_tilde = nullptr;
        size_t m_cap_N = 0;
        size_t m_cap_w = 0;

        void ensureCapacity(size_t N_sys, size_t nblocks, size_t ncol, size_t node);
    };

    /// @brief Minimally augmented Spatial Period-Doubling (anti-periodic, Floquet multiplier -1) evaluator.
    ///
    /// Defines g(Z, alpha, beta) in R via the bordered (N_sys + 1) x (N_sys + 1) system:
    ///   [ A_anti  p_b ] [ v ]   [ 0 ]        [ A_anti^T  q_b ] [ w ]   [ 0 ]
    ///   [ q_b^T    0  ] [ g ] = [ 1 ],       [ p_b^T      0  ] [ g ] = [ 1 ]
    /// where A_anti enforces y(0) + y(1) = 0.
    class PeriodDoublingMATest
    {
    public:
        PeriodDoublingMATest() = default;
        ~PeriodDoublingMATest();

        PeriodDoublingMATest(const PeriodDoublingMATest &) = delete;
        PeriodDoublingMATest &operator=(const PeriodDoublingMATest &) = delete;

        /// @brief Evaluate g, right nullvector v (length N_sys), and left nullvector w (length N_sys).
        void evaluate(const TWIST::Collocator &col, const double *Y, const double *p, const double *p_b, const double *q_b, double *v_out, double *w_out, double &g_out);

        /// @brief Compute exact analytical gradient of g_PD w.r.t. (Y, c, p1, p2).
        void evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, const double *v, const double *w, int p1_idx, int p2_idx, double *g_Y_out, double &g_c_out, double &g_p1_out, double &g_p2_out);

    private:
        TWIST::ColMat::Matrix m_mat;
        TWIST::ColMat::BoundaryConditions m_bc;
        double *m_V = nullptr;
        double *m_rhs = nullptr;
        double *m_sol = nullptr;
        double *m_w_tilde = nullptr;
        size_t m_cap_N = 0;
        size_t m_cap_w = 0;

        void ensureCapacity(size_t N_sys, size_t nblocks, size_t ncol, size_t node);
    };

    /// @brief Minimally augmented Hopf / Torus evaluator (co-periodic or Bloch phase shift gamma).
    ///
    /// Defines g(Z, omega, alpha, beta) in C (2 real equations) via the complex bordered system:
    ///   [ A - i*omega*B  p_b ] [ psi ]   [ 0 ]        [ (A - i*omega*B)^H  q_b ] [ phi    ]   [ 0 ]
    ///   [ q_b^H           0  ] [  g  ] = [ 1 ],       [ p_b^H               0  ] [ conj(g)] = [ 1 ]
    /// using a single O(N_sub) ColMat::ComplexMatrix factorization (solve + solveTranspose).
    class HopfMATest
    {
    public:
        HopfMATest() = default;
        ~HopfMATest();

        HopfMATest(const HopfMATest &) = delete;
        HopfMATest &operator=(const HopfMATest &) = delete;

        /// @brief Evaluate complex g, right eigenvector psi (length N_sys), and left eigenvector phi (length N_sys).
        void evaluate(const TWIST::Collocator &col, const double *Y, const double *p, double omega, double bloch_gamma, const std::complex<double> *p_b, const std::complex<double> *q_b, std::complex<double> *psi_out, std::complex<double> *phi_out, std::complex<double> &g_out);

        /// @brief Compute exact analytical gradients of Re(g) and Im(g) w.r.t. (Y, c, omega, p1, p2).
        void evaluateGradient(const TWIST::Collocator &col, const SymbolicSecondDerivs &derivs, const double *Y, const double *p, double omega, const std::complex<double> *psi, const std::complex<double> *phi, int p1_idx, int p2_idx, double *g_Y_re_out, double *g_Y_im_out, std::complex<double> &g_c_out, std::complex<double> &g_omega_out, std::complex<double> &g_p1_out, std::complex<double> &g_p2_out);

    private:
        TWIST::ColMat::ComplexMatrix m_mat;
        TWIST::ColMat::ComplexBoundaryConditions m_bc;
        std::complex<double> *m_V = nullptr;
        std::complex<double> *m_rhs = nullptr;
        std::complex<double> *m_sol = nullptr;
        std::complex<double> *m_phi_tilde = nullptr;
        double *m_M = nullptr;
        double *m_dM_dc = nullptr;
        double *m_dM_dsps = nullptr;
        size_t m_cap_N = 0;
        size_t m_cap_w = 0;
        size_t m_cap_m = 0;

        void ensureCapacity(size_t N_sys, size_t nblocks, size_t ncol, size_t node);
    };
} // namespace TWIST::Bifurcation
