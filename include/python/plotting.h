#pragma once

// #include "Python.h"
#include "shared.h"
#include <cassert>
#include <string>
#include <vector>

void solve_plot(bool plot_after_solve_init, bool plot_dense, bool spectrum, int N, int node, int ncol, int nnodes, double *t, double *tc, double *y, double *td, double *yd, const std::vector<double> &alphar, const std::vector<double> &alphai, const std::vector<double> &beta, const std::vector<std::string> &var_names, const std::vector<double> &ess_real = {}, const std::vector<double> &ess_imag = {});

// NEW
int run_python_script(const std::string_view &script, const std::vector<std::string> &args, const bool escape = true);

namespace TWIST::Python::plot
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::plot

namespace TWIST::Python::interim
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::interim

namespace TWIST::Python::animate
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::animate

namespace TWIST::Python::visualize
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::visualize

namespace TWIST::Python::simviz
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::simviz

namespace TWIST::Python::local_visualize
{
    void set_script(const std::string &script_path);
    const std::string_view get_script();
} // namespace TWIST::Python::local_visualize