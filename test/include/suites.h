#pragma once

#include "test_framework.h"

namespace TWIST::Tests
{
    /// @brief End-to-end CLI workflow suite (build, initialize, solve, continuation, postprocess).
    TestSuite make_cli_suite();

    /// @brief HDF5 v2 archive schema, branch merging, legacy v1 upgrade, and spectrum filtering suite.
    TestSuite make_h5_branches_suite();

    /// @brief Collocation matrix linear solver suite (dense, UMFPACK, mixed, tree, addMassBlock, BLAS3).
    TestSuite make_colmat_suite();

    /// @brief Krylov solver suite (GMRES CGS2/DGKS, FGMRES/LGMRES/GCRO-DR, Periodic Krylov-Schur).
    TestSuite make_krylov_suite();

    /// @brief Space-time discontinuous Galerkin discretization and manufactured convergence suite.
    TestSuite make_spacetime_dg_suite();

    /// @brief Space-time subinterval condenser and parallel/tree preconditioner suite.
    TestSuite make_spacetime_solvers_suite();

    /// @brief Radau IIA co-moving IVP initializer, AMR, and wave-centering suite.
    TestSuite make_radau_ivp_init_suite();

    /// @brief Radau DG PDE simulator suite (orders, FHN traveling wave, DIRK comparison, AMR).
    TestSuite make_radau_dg_sim_suite();

    /// @brief Standing-wave solver, continuation, wave-speed sign guard, and postprocess suite.
    TestSuite make_standing_wave_suite();

    /// @brief Branch-point, period-doubling, saddle-node negative control, and twist info Hopf suite.
    TestSuite make_bp_pd_suite();

    /// @brief Two-parameter codimension-1 bifurcation continuation suite.
    TestSuite make_bifcont_2p_suite();

#ifdef TWIST_INCLUDE_LOCAL_CONTINUATION
    /// @brief Local ODE equilibrium and limit-cycle continuation suite.
    TestSuite make_local_cont_suite();
#endif

#ifdef TWIST_INCLUDE_TRAVELING_PULSE
    /// @brief Traveling-pulse projection BCs, synthetic benchmarks, and compiled model suite.
    TestSuite make_pulse_suite();
#endif

#ifdef TWIST_WITH_GUI
    /// @brief Headless GUI ArchiveDocument and RunObserver suite.
    TestSuite make_gui_core_suite();
#endif
} // namespace TWIST::Tests
