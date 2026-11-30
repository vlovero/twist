#pragma once

#include "H5Cpp.h"
#include "linalg.h"
#include "simdjson.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <omp.h>
#include <string>
#include <type_traits>
#include <vector>

template <typename data_t = double>
inline int choose_omp_threads(const ptrdiff_t nblocks, const double flops_per_block, const double min_flops_per_thread = 8.0e5)
{
    if (nblocks <= 1 || omp_in_parallel()) {
        return 1;
    }
    const int max_t = omp_get_max_threads();
    if (max_t <= 1) {
        return 1;
    }
    const double type_scale = std::is_same_v<data_t, std::complex<double>> ? 4.0 : 1.0;
    const double total_flops = (double)nblocks * type_scale * flops_per_block;
    const int nt = (int)(total_flops / min_flops_per_thread);
    return std::clamp(nt, 1, (int)std::min<ptrdiff_t>(max_t, nblocks));
}


class OpenBLASThreadContext
{
    int m_nwanted;
    int m_ndefault;

public:
    OpenBLASThreadContext() = delete;
    OpenBLASThreadContext(const int nwanted);
    ~OpenBLASThreadContext();
};

int get_number_of_solutions(const std::string &path);
int get_number_of_solutions(H5::H5File &h5_file);
int get_number_of_solutions(const H5::Group &group);
std::vector<std::string> get_hopf_branch_names(H5::H5File &h5_file);

void verified_json_load(const std::string &path, simdjson::dom::element &doc, simdjson::dom::parser &parser);
void verify_basic_info(const H5::H5File &file1, const H5::H5File &file2);
void copy_dataset(const H5::Group &group_src, H5::Group &group_dst, const std::string_view &name);
void check_export_path(const std::filesystem::path &path);
void verify_hdf5_file(const std::string &path);
void get_group_hierarchy(const H5::Group &group, std::vector<std::string> &names, const std::string &base, int recurse_level = 0);
