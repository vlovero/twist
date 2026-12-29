#pragma once

#include "shared.h"
#include <string>
#include <string_view>

namespace TWIST::Bifurcation
{
    /// @brief Codimension-1 bifurcation curve types supported for two-parameter continuation.
    enum class BifCurveType : int
    {
        fold = 0,        ///< Saddle-node / fold (LP): singular steady Jacobian F_Z
        hopf,            ///< Hopf / torus (H): complex pair +/- i*omega of (A, B)
        period_doubling, ///< Spatial period-doubling (PD): singular anti-periodic linearization A_anti
        branch_point     ///< Symmetry-breaking branch point (BP): singular F_Z on symmetry-breaking nullmode
    };

    /// @brief Convert BifCurveType to its canonical HDF5/CLI string name.
    inline const char *bif_curve_type_name(const BifCurveType type)
    {
        switch (type) {
        case BifCurveType::fold:
            return "fold";
        case BifCurveType::hopf:
            return "hopf";
        case BifCurveType::period_doubling:
            return "period_doubling";
        case BifCurveType::branch_point:
            return "branch_point";
        }
        return "fold";
    }

    /// @brief Parse a canonical string name into BifCurveType (throws on unknown value).
    inline BifCurveType bif_curve_type_from_name(const std::string_view name)
    {
        if (name == "fold" || name == "lp" || name == "LP" || name == "sn" || name == "SN" || name == "saddleNode") {
            return BifCurveType::fold;
        }
        if (name == "hopf" || name == "H" || name == "h" || name == "torus" || name == "torusPoint") {
            return BifCurveType::hopf;
        }
        if (name == "period_doubling" || name == "pd" || name == "PD" || name == "periodDoubling") {
            return BifCurveType::period_doubling;
        }
        if (name == "branch_point" || name == "bp" || name == "BP" || name == "branchPoint") {
            return BifCurveType::branch_point;
        }
        throw std::runtime_error(fmt::format("Unknown two-parameter bifurcation curve type '{}'", name));
    }

    /// @brief Infer BifCurveType from a 1-parameter SolutionTypes tag.
    inline bool infer_bif_curve_type(const SolutionTypes stype, BifCurveType &out_type)
    {
        switch (stype) {
        case SolutionTypes::saddleNode:
            out_type = BifCurveType::fold;
            return true;
        case SolutionTypes::torusPoint:
            out_type = BifCurveType::hopf;
            return true;
        case SolutionTypes::periodDoubling:
            out_type = BifCurveType::period_doubling;
            return true;
        case SolutionTypes::branchPoint:
            out_type = BifCurveType::branch_point;
            return true;
        default:
            return false;
        }
    }

    /// @brief Configuration for two-parameter continuation of a codimension-1 bifurcation curve.
    struct TwoParamConfig
    {
        BifCurveType type = BifCurveType::fold;
        int param1_idx = -1;
        int param2_idx = -1;
        std::string param1_name;
        std::string param2_name;

        double p1min = 0.0;
        double p1max = 0.0;
        double p2min = 0.0;
        double p2max = 0.0;

        double ds = 1e-2;
        double dsmin = 1e-6;
        double dsmax = 1e-1;
        double solve_tol = 0.0;
        double solve_geps = 1e-12;
        double min_damp = 1.0 / 32768.0;
        int max_iter = 100;
        int min_nodes = 20;
        int max_nodes = -1;
        int max_steps = 5000;

        bool allow_adapt = true;
        bool allow_speed_sign_change = false;
        double bloch_gamma = 0.0; ///< Optional Bloch phase shift gamma for Hopf continuation (0 = co-periodic)
        bool detect_codim2 = true;
        bool forward = false;
        bool backward = false;
        bool verbose = false;
        bool quiet = false;
    };

    /// @brief Scalar summary metrics recorded at each accepted point along a 2-parameter bifurcation curve.
    struct TwoParamStepMetrics
    {
        double p1 = 0.0;
        double p2 = 0.0;
        double wave_speed = 0.0;
        double domain_length = 0.0;
        double norm_l2 = 0.0;
        double omega = 0.0;      ///< Hopf frequency (> 0 for Hopf curves, 0 otherwise)
        double g_abs = 0.0;      ///< |g| residual of the minimally augmented test function
        double cusp_coeff = 0.0; ///< Quadratic normal-form coefficient a_CP = 0.5 * w^T F_ZZ[v, v] (Fold)
        double bt_coeff = 0.0;   ///< w_Y^T B_spec v_Y (Fold) or omega (Hopf)
        SolutionTypes codim2_type = SolutionTypes::regular;
    };
} // namespace TWIST::Bifurcation
