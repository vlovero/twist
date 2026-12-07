#pragma once
#include "collocator.h"
#include "colmat/tcolmat.h"
#include <complex>
#include <cstddef>

namespace TWIST::Experimental
{
    struct PieceWiseLinearContour
    {
        const ptrdiff_t m_n;
        const double *m_x;
        const double *m_y;

        std::complex<double> gamma(double t) const;
        std::complex<double> gammaPrime(double t) const;
        double arcLength() const;
    };

    struct GQOp
    {
        using complex_t = std::complex<double>;

        // these get updated every time struct called
        TWIST::ColMat::ComplexMatrix m_mat_a;
        TWIST::ColMat::ComplexMatrix m_mat_b;
        TWIST::ColMat::ComplexBoundaryConditions m_bc;
        TWIST::ColMat::ComplexBoundaryConditions m_zbc;

        // constants needed to generate matrices
        TWIST::Collocator *m_collocator;
        const double *m_a_rk_c;
        const double *m_b_rk_c;
        const PieceWiseLinearContour &m_contour;

        // these get updated manually
        ptrdiff_t m_nrhs;
        complex_t *m_rhs;

        GQOp() = delete;
        GQOp(TWIST::Collocator *collocator, const PieceWiseLinearContour &contour);
        void operator()(const double t, complex_t *out);
    };

    struct FEASTResult
    {
        using complex_t = std::complex<double>;
        ptrdiff_t n = 0;
        std::vector<complex_t> evals;
        std::vector<complex_t> evecs;

        FEASTResult() = default;

        void clear();
        void update(const double tol, const ptrdiff_t n, const ptrdiff_t neig, const complex_t *k, const complex_t *V);
    };

    FEASTResult feast(TWIST::Collocator &collocator, const int nstop, const PieceWiseLinearContour &contour, const double tol);
    FEASTResult bfeast(TWIST::Collocator &collocator, const int nstop, const PieceWiseLinearContour &contour, const double tol);
    FEASTResult nlfeast(TWIST::Collocator &collocator, const int nstop, const PieceWiseLinearContour &contour, const double tol);
} // namespace TWIST::Experimental