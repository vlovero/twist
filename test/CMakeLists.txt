# ####################################################################################
# Unified test library (_twist_tests) and driver (test_twist) ########################
# ####################################################################################
set(TWIST_TEST_LIB_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common/test_framework.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common/test_models.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common/test_process.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/suite_cli.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/archive/suite_h5_branches.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/linalg/suite_colmat.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/linalg/suite_krylov.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modulating/suite_spacetime_dg.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modulating/suite_spacetime_solvers.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/suite_radau_ivp_init.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/suite_radau_dg_sim.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/bifurcation/suite_standing_wave.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/bifurcation/suite_bp_pd.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/bifurcation/suite_bifcont_2p.cpp"
)

if(WITH_LOCAL_CONTINUATION)
    list(APPEND TWIST_TEST_LIB_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/local/suite_local_cont.cpp"
    )
endif()

if(WITH_TRAVELING_PULSE)
    list(APPEND TWIST_TEST_LIB_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pulse/suite_pulse_projection.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pulse/suite_pulse_synthetic.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pulse/suite_pulse_spectra.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/pulse/suite_pulse_compiled.cpp"
    )
endif()

if(WITH_GUI)
    list(APPEND TWIST_TEST_LIB_SOURCES
        "${CMAKE_SOURCE_DIR}/src/gui/archive_document.cpp"
        "${CMAKE_SOURCE_DIR}/src/gui/plot_shortcuts.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gui/suite_gui_core.cpp"
    )
endif()

add_library(_twist_tests STATIC ${TWIST_TEST_LIB_SOURCES})
target_include_directories(_twist_tests PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(_twist_tests PUBLIC _twistlib OpenMP::OpenMP_CXX ${TWIST_STATIC_LIBS})
if(WITH_GUI)
    target_link_libraries(_twist_tests PUBLIC _twist_imgui)
endif()

# ####################################################################################
# Determine which test executables to build ##########################################
# ####################################################################################
if(NOT DEFINED ENV{TWIST_TESTS})
    set(TWIST_BUILD_UNIFIED_TEST ON)
    set(TWIST_MANUAL_TESTS
        roc
        test_N
        test_dggev4
        test_colmat
    )
else()
    set(TWIST_BUILD_UNIFIED_TEST OFF)
    set(TWIST_MANUAL_TESTS "")
    foreach(requested_test $ENV{TWIST_TESTS})
        if("${requested_test}" STREQUAL "test_twist")
            set(TWIST_BUILD_UNIFIED_TEST ON)
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/manual/${requested_test}.cpp")
            list(APPEND TWIST_MANUAL_TESTS ${requested_test})
        else()
            message("${requested_test} is not a valid test")
        endif()
    endforeach()
endif()

if(TWIST_BUILD_UNIFIED_TEST)
    add_executable(test_twist "${CMAKE_CURRENT_SOURCE_DIR}/test_twist.cpp")
    target_link_libraries(test_twist PRIVATE _twist_tests)
endif()

# ####################################################################################
# Interactive / manual numerical experiment utilities ################################
# ####################################################################################
foreach(tool_name ${TWIST_MANUAL_TESTS})
    add_executable(${tool_name} "${CMAKE_CURRENT_SOURCE_DIR}/manual/${tool_name}.cpp")
    target_compile_definitions(${tool_name} PUBLIC PYTHON_EXEC="${PYTHON_EXEC}")
    target_link_libraries(${tool_name} PRIVATE OpenMP::OpenMP_CXX ${TWIST_STATIC_LIBS} _twistlib)
    target_include_directories(${tool_name} PUBLIC "${CMAKE_SOURCE_DIR}/include")
    target_include_directories(${tool_name} SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include")
    target_include_directories(${tool_name} SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include/magic_enum")
endforeach()
