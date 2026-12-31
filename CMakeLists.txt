cmake_minimum_required(VERSION 3.24)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")

project(twist
    VERSION 0.4.2
    DESCRIPTION "Traveling Wave Analysis Tools"
    LANGUAGES CXX
)

include(CheckCXXCompilerFlag)
include(CheckLanguage)

check_language(Fortran)
check_cxx_compiler_flag(-Wno-vla-cxx-extension TWIST_CAN_DISABLE_VLA_WARNING)
check_cxx_compiler_flag(-Wno-deprecated-literal-operator TWIST_CAN_DISABLE_DEPRECATED_LITERAL_OP_WARNING)

if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    message("Found and enabled fortran")
endif()

# ####################################################################################
# Universal definitions for everything ###############################################
# ####################################################################################
option(TWIST_SANITIZE OFF)
option(TWIST_THREAD_SANITIZE OFF)
option(TWIST_PROFILING OFF)
option(BUILD_BENCHMARKS OFF)
option(BUILD_TESTS OFF)
option(WITH_WAVE_NUMBER OFF)
option(TWIST_GLOBAL_INSTALL ON)
option(WITH_LOCAL_CONTINUATION OFF)
option(WITH_TRAVELING_PULSE OFF)
option(USE_BETTER_AUX OFF)
option(WITH_GUI OFF)
option(TWIST_PORTABLE OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/bin")

if(TWIST_SANITIZE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=bounds")
elseif(TWIST_THREAD_SANITIZE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=thread")
endif()

if(NOT MSVC)
    if(NOT TWIST_PORTABLE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
    endif()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fdiagnostics-color=always -Wall -Wextra")
    if (TWIST_CAN_DISABLE_VLA_WARNING)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-vla-cxx-extension")
    endif()
    if (TWIST_CAN_DISABLE_DEPRECATED_LITERAL_OP_WARNING)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-literal-operator")
    endif()
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release" OR "${CMAKE_BUILD_TYPE}" STREQUAL "MinSizeRel")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# ####################################################################################
# collect all static libs ############################################################
# ####################################################################################
file(GLOB_RECURSE SRC_FILES "${CMAKE_SOURCE_DIR}/src/*.cpp")
list(FILTER SRC_FILES EXCLUDE REGEX ".*/src/gui/.*")
set(static_libs
    ${CMAKE_SOURCE_DIR}/build/lib/libcholmod.a
    ${CMAKE_SOURCE_DIR}/build/lib/libamd.a
    ${CMAKE_SOURCE_DIR}/build/lib/libcamd.a
    ${CMAKE_SOURCE_DIR}/build/lib/libccolamd.a
    ${CMAKE_SOURCE_DIR}/build/lib/libcolamd.a
    ${CMAKE_SOURCE_DIR}/build/lib/libfmt.a
    ${CMAKE_SOURCE_DIR}/build/lib/libgmp.a
    ${CMAKE_SOURCE_DIR}/build/lib/libhdf5.a
    ${CMAKE_SOURCE_DIR}/build/lib/libhdf5_cpp.a
    ${CMAKE_SOURCE_DIR}/build/lib/libhdf5_hl.a
    ${CMAKE_SOURCE_DIR}/build/lib/libhdf5_hl_cpp.a
    ${CMAKE_SOURCE_DIR}/build/lib/libhdf5_tools.a
    ${CMAKE_SOURCE_DIR}/build/lib/libopenblas.a
    ${CMAKE_SOURCE_DIR}/build/lib/libsimdjson.a
    ${CMAKE_SOURCE_DIR}/build/lib/libsuitesparseconfig.a
    ${CMAKE_SOURCE_DIR}/build/lib/libsymengine.a
    ${CMAKE_SOURCE_DIR}/build/lib/libumfpack.a
    ${CMAKE_SOURCE_DIR}/build/lib/libfftw3.a
    ${CMAKE_SOURCE_DIR}/build/lib/libxtgevc3.a
)
if(TWIST_PROFILING)
    list(APPEND static_libs ${CMAKE_SOURCE_DIR}/build/lib/libcaliper.a)
endif()
if((UNIX AND NOT APPLE) OR MINGW)
    set(TWIST_STATIC_LIBS "$<LINK_GROUP:RESCAN,${static_libs}>")
else()
    set(TWIST_STATIC_LIBS ${static_libs})
endif()

# ####################################################################################
# define main libs and execs #########################################################
# ####################################################################################
find_package(OpenMP REQUIRED)

message("Fortran directories: ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES}")
message("Fortran libraries  : ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES}")

set(SCRIPT_FILES visualize plot interim animate simviz local_visualize)

foreach(script_file ${SCRIPT_FILES})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/include/_python_scripts/_${script_file}.py")
    file(READ "${CMAKE_SOURCE_DIR}/include/_python_scripts/_${script_file}.py" FILE_CONTENT)
    set(OUTPUT_FILE "${CMAKE_SOURCE_DIR}/src/misc/${script_file}_script.cpp")
    configure_file(
        "${CMAKE_SOURCE_DIR}/src/misc/${script_file}_script.cpp.in"
        ${OUTPUT_FILE}
        @ONLY
    )
    list(APPEND SRC_FILES ${OUTPUT_FILE})
endforeach()
list(REMOVE_DUPLICATES SRC_FILES)

add_executable(twist "${CMAKE_SOURCE_DIR}/twist.cpp")
add_library(_twistlib STATIC ${SRC_FILES})

target_compile_definitions(_twistlib PUBLIC
    PYTHON_EXEC="${PYTHON_EXEC}"
    TWIST_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    TWIST_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    TWIST_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

if(WITH_WAVE_NUMBER)
    target_compile_definitions(_twistlib PUBLIC TEST_WAVE_NUMBER_PARAM)
endif()
    
if (WITH_LOCAL_CONTINUATION)
    target_compile_definitions(_twistlib PUBLIC TWIST_INCLUDE_LOCAL_CONTINUATION)
endif()

if (WITH_TRAVELING_PULSE)
    target_compile_definitions(_twistlib PUBLIC TWIST_INCLUDE_TRAVELING_PULSE)
endif()

if (USE_BETTER_AUX)
    target_compile_definitions(_twistlib PUBLIC USE_BETTER_AUX)
endif()

if(TWIST_PROFILING)
    target_compile_definitions(_twistlib PUBLIC TWIST_PROFILING)
endif()

if(WITH_GUI)
    target_compile_definitions(_twistlib PUBLIC TWIST_WITH_GUI)
endif()

if(TWIST_PORTABLE)
    target_compile_definitions(_twistlib PUBLIC TWIST_PORTABLE)
endif()

# libs/includes for twist lib
target_link_directories(_twistlib PUBLIC ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
target_link_libraries(_twistlib ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})
target_link_libraries(_twistlib OpenMP::OpenMP_CXX)
target_link_libraries(_twistlib ${TWIST_STATIC_LIBS})

# target_link_libraries(_twistlib ${LIBGFORTRAN_PATH})
target_include_directories(_twistlib PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_include_directories(_twistlib SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include")
target_include_directories(_twistlib SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include/magic_enum")

# link/includes for twist executable
target_link_libraries(twist PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(twist PRIVATE _twistlib)
target_include_directories(twist PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_include_directories(twist SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include")
target_include_directories(twist SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include/magic_enum")

if(TWIST_GLOBAL_INSTALL AND NOT WIN32)
    set_target_properties(twist PROPERTIES RUNTIME_OUTPUT_DIRECTORY "/usr/local/bin")
endif()

install(TARGETS twist)

# ####################################################################################
# opt-in native C++ GUI (Dear ImGui + ImPlot + GLFW) #################################
# ####################################################################################
if(WITH_GUI)
    set(TWIST_GUI_DEPS_DIR "${CMAKE_SOURCE_DIR}/build/gui_deps")
    set(TWIST_IMGUI_DIR "${TWIST_GUI_DEPS_DIR}/imgui")
    set(TWIST_IMPLOT_DIR "${TWIST_GUI_DEPS_DIR}/implot")

    add_library(_twist_imgui STATIC
        "${TWIST_IMGUI_DIR}/imgui.cpp"
        "${TWIST_IMGUI_DIR}/imgui_draw.cpp"
        "${TWIST_IMGUI_DIR}/imgui_tables.cpp"
        "${TWIST_IMGUI_DIR}/imgui_widgets.cpp"
        "${TWIST_IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
        "${TWIST_IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
        "${TWIST_IMPLOT_DIR}/implot.cpp"
        "${TWIST_IMPLOT_DIR}/implot_items.cpp"
    )
    target_include_directories(_twist_imgui SYSTEM PUBLIC
        "${TWIST_IMGUI_DIR}"
        "${TWIST_IMGUI_DIR}/backends"
        "${TWIST_IMPLOT_DIR}"
        "${CMAKE_SOURCE_DIR}/build/include"
    )
    if(NOT MSVC)
        target_compile_options(_twist_imgui PRIVATE -w)
    endif()

    file(GLOB_RECURSE GUI_SRC_FILES "${CMAKE_SOURCE_DIR}/src/gui/*.cpp")
    add_executable(twist-gui ${GUI_SRC_FILES})
    target_compile_definitions(twist-gui PRIVATE TWIST_WITH_GUI)
    target_include_directories(twist-gui PUBLIC "${CMAKE_SOURCE_DIR}/include")
    target_include_directories(twist-gui SYSTEM PUBLIC
        "${CMAKE_SOURCE_DIR}/build/include"
        "${CMAKE_SOURCE_DIR}/build/include/magic_enum"
    )
    target_link_libraries(twist-gui PRIVATE
        _twistlib
        _twist_imgui
        "${CMAKE_SOURCE_DIR}/build/lib/libglfw3.a"
        OpenMP::OpenMP_CXX
    )

    if(APPLE)
        target_compile_definitions(twist-gui PRIVATE GL_SILENCE_DEPRECATION)
        target_link_libraries(twist-gui PRIVATE
            "-framework Cocoa"
            "-framework IOKit"
            "-framework CoreVideo"
            "-framework OpenGL"
        )
    elseif(WIN32)
        target_link_libraries(twist-gui PRIVATE opengl32 gdi32 user32 shell32)
    else()
        find_package(OpenGL REQUIRED)
        find_package(X11 REQUIRED)
        target_link_libraries(twist-gui PRIVATE OpenGL::GL ${X11_LIBRARIES} dl pthread)
    endif()

    if(TWIST_GLOBAL_INSTALL AND NOT WIN32)
        set_target_properties(twist-gui PROPERTIES RUNTIME_OUTPUT_DIRECTORY "/usr/local/bin")
    endif()

    install(TARGETS twist-gui)
endif()

# ####################################################################################
# define any test execs ##############################################################
# ####################################################################################
if(BUILD_TESTS)
    add_subdirectory(test)
endif()

# ####################################################################################
# define any benchmark execs #########################################################
# ####################################################################################
if(BUILD_BENCHMARKS)
    if(NOT DEFINED ENV{TWIST_BENCHMARKS})
        # compile ALL benchmarks
        set(WHICH_BENCHMARKS
            bench_dggev
            bench_lu
            bench_colmat
            bench_btcolmat
            bench_colmat_efficiency
            bench_dlatrn
            bench_sparsemat_growth
            bench_scalability
            bench_hopf
            bench_spgemv
            bench_subsystem
        )
    else()
        set(WHICH_BENCHMARKS $ENV{TWIST_BENCHMARKS})
    endif()

    foreach(benchmark_name ${WHICH_BENCHMARKS})
        if(NOT EXISTS "${CMAKE_SOURCE_DIR}/benchmarks/${benchmark_name}.cpp")
            message("${benchmark_name} is not a valid benchmark")
            continue()
        endif()

        add_executable(${benchmark_name} "${CMAKE_SOURCE_DIR}/benchmarks/${benchmark_name}.cpp")
        target_compile_definitions(${benchmark_name} PUBLIC PYTHON_EXEC="${PYTHON_EXEC}")
        target_link_libraries(${benchmark_name} OpenMP::OpenMP_CXX)
        target_link_libraries(${benchmark_name} ${TWIST_STATIC_LIBS})
        target_link_libraries(${benchmark_name} _twistlib)
        target_link_libraries(${benchmark_name} ${CMAKE_SOURCE_DIR}/build/lib/libbenchmark.a)
        target_include_directories(${benchmark_name} PUBLIC "${CMAKE_SOURCE_DIR}/include")
        target_include_directories(${benchmark_name} SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include")
        target_include_directories(${benchmark_name} SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/build/include/magic_enum")
    endforeach()
endif()