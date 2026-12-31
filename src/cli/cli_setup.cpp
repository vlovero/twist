#include "H5Cpp.h"
#include "cli/colors.h"
#include "fmt/core.h"
#include "fmt/ranges.h"
#include "magic_enum.hpp"
#include "serialize.h"
#include "shared.h"

#include <string>
#include <string_view>
#include <vector>

std::vector<std::string_view> split(const std::string &text, const std::string &delimeter)
{
    std::vector<std::string_view> tokens;
    size_t start = 0;
    size_t pos;
    while ((pos = text.find(delimeter, start)) != std::string::npos) {
        tokens.emplace_back(&text[start], pos - start);
        start = pos + delimeter.size();
    }
    tokens.emplace_back(&text[start], text.size() - start);
    return tokens;
}

int parse_part(std::string_view sv, int default_val)
{
    return sv.empty() ? default_val : std::stoi(std::string{ sv });
}

std::vector<int> parse_indices_and_slices(const std::vector<std::string> &inputs, const int high)
{
    std::vector<int> all_indices;
    int i, start, stop, step, nparts;

    for (const auto &input : inputs) {
        std::vector<std::string_view> split_input{ split(input, ":") };
        nparts = split_input.size();

        stop = high;
        step = 1;

        if ((nparts == 0) || (nparts > 3)) {
            throw std::runtime_error(fmt::format("invalid slice entry: '{}'", input));
        }
        if (nparts == 1) {
            all_indices.emplace_back(std::stoi(input));
            continue;
        }

        try {
            start = parse_part(split_input[0], 0);
            if (nparts == 1) {
                stop = high;
            }
            else {
                stop = parse_part(split_input[1], high);
                if (nparts == 3) {
                    step = parse_part(split_input[2], 1);
                }
            }
        }
        catch (...) {
            throw std::runtime_error(fmt::format("invalid slice entry: '{}'", input));
        }

        if (step <= 0) {
            throw std::runtime_error(fmt::format("slice step must be positive in '{}'", input));
        }
        if (high <= 0) {
            continue;
        }

        start = ((start % high) + high) % high;
        stop = ((stop % (high + 1)) + (high + 1)) % (high + 1);
        for (i = start; i < stop; i += step) {
            all_indices.emplace_back(i);
        }
    }
    return all_indices;
}

std::pair<double, size_t> aargmin_and_shift(RP(double) alphar, RP(double) alphai, RP(double) beta, const size_t N)
{
    size_t i;
    size_t imin = (size_t)-1;
    double dmin = std::numeric_limits<double>::infinity();
    double val;
    const double cutoff = N * std::numeric_limits<double>::epsilon();

    // find where smallest finite eigenvalue is
    for (i = 0; i < N; i++) {
        if (std::abs(beta[i]) < cutoff) {
            continue;
        }
        val = std::hypot(alphar[i] / beta[i], alphai[i] / beta[i]);
        if (val < dmin) {
            imin = i;
            dmin = val;
        }
    }
    if (imin == (size_t)-1) {
        return { dmin, imin };
    }

    // Save shift before mutating alphar[imin] / alphai[imin]
    const double shift_r = alphar[imin] / beta[imin];
    const double shift_i = alphai[imin] / beta[imin];

    // shift all finite eigenvalues to center smallest at the origin
    for (i = 0; i < N; i++) {
        if (std::abs(beta[i]) < cutoff) {
            continue;
        }
        if (i == imin) {
            alphar[i] = 0.0;
            alphai[i] = 0.0;
            continue;
        }
        alphar[i] -= beta[i] * shift_r;
        alphai[i] -= beta[i] * shift_i;
    }
    return { dmin, imin };
}

static uint64_t read_sol_stype_u64(const H5::Group &sol_group)
{
    uint64_t stype = 0;
    if (sol_group.attrExists("solution_type_id")) {
        read_attr<uint64_t>(sol_group, "solution_type_id", stype);
    }
    else if (sol_group.nameExists("stype")) {
        H5::Group g = sol_group;
        deserialize(g, "stype", stype);
    }
    return stype;
}

template <typename T>
static bool read_sol_scalar(const H5::Group &sol_group, const std::string &name, T &out)
{
    if (sol_group.attrExists(name)) {
        read_attr<T>(sol_group, name, out);
        return true;
    }
    if (sol_group.nameExists(name)) {
        H5::Group g = sol_group;
        deserialize(g, name, out);
        return true;
    }
    return false;
}

void print_spectrum_info(const H5::Group &sols_root, const std::vector<int> &indices, const int ngroups, const std::optional<std::vector<TWIST::SolutionTypes>> &stype_filter)
{
    size_t dim;
    size_t i;
    uint64_t stype;
    double cutoff;
    double *alphar = nullptr, *alphai = nullptr, *beta = nullptr;
    std::vector<std::string> gz;
    for (const int index : indices) {
        if (index < 0 || (ngroups <= index)) {
            continue;
        }
        H5::Group sol_group = sols_root.openGroup(fmt::format("{}", index));
        stype = read_sol_stype_u64(sol_group);
        if (stype_filter) {
            const auto &filters = stype_filter.value();
            if (std::find(filters.begin(), filters.end(), (TWIST::SolutionTypes)stype) == filters.end()) {
                continue;
            }
        }
        if (!sol_group.nameExists("spectrum")) {
            fmt::println(COLOR_BLUE "[{:4d}]" COLOR_RESET COLOR_GREEN, index);
            fmt::println("{:<25s}: {}", "type", magic_enum::enum_name((TWIST::SolutionTypes)stype));
            fmt::println("{:<25s}: not computed", "spectrum");
            puts(COLOR_RESET);
            continue;
        }
        H5::Group group = sol_group.openGroup("spectrum");
        deserialize(group, "alphar", alphar, dim);
        deserialize(group, "alphai", alphai, dim);
        deserialize(group, "beta", beta, dim);

        cutoff = std::numeric_limits<double>::epsilon() * dim;
        auto [dmin, imin] = aargmin_and_shift(alphar, alphai, beta, dim);
        gz.clear();
        for (i = 0; i < (size_t)dim; i++) {
            if (std::abs(beta[i]) < cutoff) {
                continue;
            }
            const double lam_r = alphar[i] / beta[i];
            const double lam_i = alphai[i] / beta[i];
            if (lam_r > 0.0) {
                gz.emplace_back(fmt::format("{}{:+g}i", lam_r, lam_i));
            }
        }
        fmt::println(COLOR_BLUE "[{:4d}]" COLOR_RESET COLOR_GREEN, index);
        fmt::println("{:<25s}: {}", "size", dim);
        fmt::println("{:<25s}: {}", "type", magic_enum::enum_name((TWIST::SolutionTypes)stype));
        fmt::println("{:<25s}: {}", "min|\u03BB|", dmin);
        fmt::println("{:<25s}: [{}]", "Re(\u03BB) > 0 (shifted)", fmt::join(gz, ", "));
        fmt::println("{:<25s}: {}", "# Re(\u03BB) > 0 (shifted)", gz.size());
        puts(COLOR_RESET);
    }
    free(alphar);
    free(alphai);
    free(beta);
}

void print_floquet_info(const H5::Group &root, const std::vector<int> &indices, const int ngroups, const std::optional<std::vector<TWIST::SolutionTypes>> &stype_filter, const std::string &file_label)
{
    double *mu_real = nullptr, *mu_imag = nullptr;
    size_t dim = 0;
    uint64_t stype = 0;
    std::vector<std::pair<double, std::string>> unst_entries;

    for (const int index : indices) {
        if (index < 0 || (ngroups <= index)) {
            continue;
        }
        H5::Group sol_group = root.openGroup(fmt::format("{}", index));
        stype = read_sol_stype_u64(sol_group);
        if (stype_filter) {
            const auto &filters = stype_filter.value();
            if (std::find(filters.begin(), filters.end(), (TWIST::SolutionTypes)stype) == filters.end()) {
                continue;
            }
        }

        double T = 0.0, amp = 0.0;
        size_t nt = 0;
        read_sol_scalar(sol_group, "T", T);
        read_sol_scalar(sol_group, "amplitude", amp);
        read_sol_scalar(sol_group, "nt", nt);

        fmt::println(COLOR_BLUE "[{:4d}]" COLOR_RESET COLOR_GREEN, index);
        fmt::println("{:<25s}: {}", "type", magic_enum::enum_name((TWIST::SolutionTypes)stype));
        fmt::println("{:<25s}: {:.6f}", "T", T);
        fmt::println("{:<25s}: {:.6e}", "amplitude", amp);
        fmt::println("{:<25s}: {}", "nt", nt);

        if (!sol_group.nameExists("floquet")) {
            const std::string target_hint = file_label.empty() ? "<file>" : file_label;
            fmt::println("{:<25s}: not computed (run `twist postprocess {} -f`)", "floquet", target_hint);
            puts(COLOR_RESET);
            continue;
        }

        H5::Group fg = sol_group.openGroup("floquet");
        deserialize(fg, "mu_real", mu_real, dim);
        deserialize(fg, "mu_imag", mu_imag, dim);
        int n_unstable = 0;
        double trivial_err = 0.0;
        int trivial_idx[2] = { -1, -1 };
        read_sol_scalar(fg, "n_unstable", n_unstable);
        read_sol_scalar(fg, "trivial_err", trivial_err);
        deserialize(fg, "trivial_idx", trivial_idx);

        unst_entries.clear();
        double max_nontriv_mag = 0.0;
        for (size_t i = 0; i < dim; i++) {
            if ((int)i == trivial_idx[0] || (int)i == trivial_idx[1]) {
                continue;
            }
            const double mag = std::hypot(mu_real[i], mu_imag[i]);
            if (mag > max_nontriv_mag) {
                max_nontriv_mag = mag;
            }
            if (mag > 1.0) {
                if (std::abs(mu_imag[i]) > 1e-12) {
                    unst_entries.emplace_back(mag, fmt::format("{:.6g}{:+.6g}i (|\u03BC|={:.6g})", mu_real[i], mu_imag[i], mag));
                }
                else {
                    unst_entries.emplace_back(mag, fmt::format("{:.6g} (|\u03BC|={:.6g})", mu_real[i], mag));
                }
            }
        }
        std::sort(unst_entries.begin(), unst_entries.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        std::vector<std::string> unst_strs;
        unst_strs.reserve(unst_entries.size());
        for (const auto &entry : unst_entries) {
            unst_strs.emplace_back(entry.second);
        }

        fmt::println("{:<25s}: {}", "multipliers", dim);
        fmt::println("{:<25s}: [{}, {}]", "trivial_idx", trivial_idx[0], trivial_idx[1]);
        fmt::println("{:<25s}: {:.6e}", "trivial_err", trivial_err);
        fmt::println("{:<25s}: {:.6f}", "max nontrivial |\u03BC|", max_nontriv_mag);
        fmt::println("{:<25s}: {}", "# |\u03BC| > 1", n_unstable);
        fmt::println("{:<25s}: [{}]", "|\u03BC| > 1", fmt::join(unst_strs, ", "));
        puts(COLOR_RESET);
    }

    free(mu_real);
    free(mu_imag);
}

void print_parameter_values(const H5::Group &sols_root, const std::vector<int> &indices, const int ngroups, const std::vector<std::string> &param_names, const std::vector<int> &param_indices, const std::optional<std::vector<TWIST::SolutionTypes>> &stype_filter)
{
    size_t dim;
    uint64_t stype;
    double *p = nullptr;
    const size_t nspace = param_names.empty() ? 6 : std::max<size_t>(6, std::max_element(param_names.begin(), param_names.end(), [](const std::string &a, const std::string &b) { return a.size() < b.size(); })->size());
    for (const int index : indices) {
        if (index < 0 || (ngroups <= index)) {
            continue;
        }
        H5::Group group = sols_root.openGroup(fmt::format("{}", index));
        stype = read_sol_stype_u64(group);
        if (stype_filter) {
            const auto &filters = stype_filter.value();
            if (std::find(filters.begin(), filters.end(), (TWIST::SolutionTypes)stype) == filters.end()) {
                continue;
            }
        }
        deserialize(group, "p", p, dim);

        fmt::println(COLOR_BLUE "[{:4d}]" COLOR_RESET COLOR_GREEN, index);
        fmt::println("{:>{}s} : {}", "type", nspace, magic_enum::enum_name((TWIST::SolutionTypes)stype));
        for (size_t j = 0; j < param_names.size(); j++) {
            if (param_indices[j] >= 0 && (size_t)param_indices[j] < dim) {
                fmt::println("{:>{}s} : {}", param_names[j], nspace, p[param_indices[j]]);
            }
        }
        puts(COLOR_RESET);
    }
    free(p);
}

void print_hopf_parameter_values(const H5::Group &root, const std::vector<int> &indices, const int ngroups, const std::vector<std::string> &param_names, const std::vector<int> &param_indices, const std::vector<std::string> &hopf_fields, const std::optional<std::vector<TWIST::SolutionTypes>> &stype_filter)
{
    size_t dim = 0;
    uint64_t stype = 0;
    double *p = nullptr;
    size_t nspace = 13;
    for (const auto &pn : param_names) {
        nspace = std::max(nspace, pn.size());
    }
    for (const auto &hf : hopf_fields) {
        nspace = std::max(nspace, hf.size());
    }

    for (const int index : indices) {
        if (index < 0 || (ngroups <= index)) {
            continue;
        }
        H5::Group group = root.openGroup(fmt::format("{}", index));
        stype = read_sol_stype_u64(group);
        if (stype_filter) {
            const auto &filters = stype_filter.value();
            if (std::find(filters.begin(), filters.end(), (TWIST::SolutionTypes)stype) == filters.end()) {
                continue;
            }
        }
        deserialize(group, "p", p, dim);

        fmt::println(COLOR_BLUE "[{:4d}]" COLOR_RESET COLOR_GREEN, index);
        fmt::println("{:>{}s} : {}", "type", nspace, magic_enum::enum_name((TWIST::SolutionTypes)stype));
        for (size_t j = 0; j < param_names.size(); j++) {
            if (param_indices[j] >= 0 && (size_t)param_indices[j] < dim) {
                fmt::println("{:>{}s} : {}", param_names[j], nspace, p[param_indices[j]]);
            }
        }

        for (const auto &hf : hopf_fields) {
            if (hf == "T") {
                double T = 0.0;
                if (read_sol_scalar(group, "T", T)) {
                    fmt::println("{:>{}s} : {}", "T", nspace, T);
                }
            }
            else if (hf == "amplitude") {
                double amp = 0.0;
                if (read_sol_scalar(group, "amplitude", amp)) {
                    fmt::println("{:>{}s} : {}", "amplitude", nspace, amp);
                }
            }
            else if (hf == "norm_l2") {
                double l2 = 0.0;
                if (read_sol_scalar(group, "norm_l2", l2)) {
                    fmt::println("{:>{}s} : {}", "norm_l2", nspace, l2);
                }
            }
            else if (hf == "nt") {
                size_t nt = 0;
                if (read_sol_scalar(group, "nt", nt)) {
                    fmt::println("{:>{}s} : {}", "nt", nspace, nt);
                }
            }
            else if (hf == "spatial_nodes") {
                size_t nt = 0;
                const bool has_solver_el = group.nameExists("solver") && group.openGroup("solver").nameExists("elements");
                const bool has_el = group.nameExists("elements") || has_solver_el;
                if (read_sol_scalar(group, "nt", nt) && has_el) {
                    H5::Group elems = has_solver_el ? group.openGroup("solver/elements") : group.openGroup("elements");
                    size_t nn_min = std::numeric_limits<size_t>::max();
                    size_t nn_max = 0;
                    for (size_t e = 0; e < nt; e++) {
                        const std::string ename = fmt::format("{}", e);
                        if (!elems.nameExists(ename)) {
                            continue;
                        }
                        H5::Group el = elems.openGroup(ename);
                        size_t nn = 0;
                        deserialize(el, "nnodes", nn);
                        nn_min = std::min(nn_min, nn);
                        nn_max = std::max(nn_max, nn);
                    }
                    if (nn_min <= nn_max) {
                        if (nn_min == nn_max) {
                            fmt::println("{:>{}s} : {}", "spatial_nodes", nspace, nn_min);
                        }
                        else {
                            fmt::println("{:>{}s} : {}..{}", "spatial_nodes", nspace, nn_min, nn_max);
                        }
                    }
                }
            }
        }
        puts(COLOR_RESET);
    }
    free(p);
}
