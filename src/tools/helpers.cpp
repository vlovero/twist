#include "tools/helpers.h"
#include "fmt/core.h"
#include "h5_archive.h"
#include "serialize.h"
#include "shared.h"


#include <omp.h>

OpenBLASThreadContext::OpenBLASThreadContext(const int nwanted) : m_nwanted(nwanted), m_ndefault(1)
{
    if (omp_in_parallel()) {
        m_nwanted = 1;
        return;
    }
    m_ndefault = openblas_get_num_threads();
    if (m_nwanted != m_ndefault) {
        openblas_set_num_threads_(&m_nwanted);
    }
}

OpenBLASThreadContext::~OpenBLASThreadContext()
{
    if (m_nwanted != m_ndefault) {
        openblas_set_num_threads_(&m_ndefault);
    }
}

static herr_t op_func(hid_t, const char *name, const H5L_info_t *, void *op_data)
{
    ((std::vector<std::string> *)op_data)->emplace_back(name);
    return 0;
}

std::vector<std::string> get_all_subgroup_names(const H5::Group &group)
{
    std::vector<std::string> names;
    H5Literate(group.getId(), H5_INDEX_NAME, H5_ITER_INC, NULL, op_func, &names);
    return names;
}

void get_group_hierarchy(const H5::Group &group, std::vector<std::string> &names, const std::string &base, int recurse_level)
{
    if (recurse_level == 0) {
        names.clear();
    }
    std::vector<std::string> sub_names{ get_all_subgroup_names(group) };
    for (const auto &sub_name : sub_names) {
        const auto next = fmt::format("{}/{}", base, sub_name);
        // fmt::println("{}", next);
        H5O_type_t child_type = group.childObjType(next);
        if (child_type == H5O_type_t::H5O_TYPE_GROUP) {
            get_group_hierarchy(group.openGroup(sub_name.data()), names, next, recurse_level + 1);
            continue;
        }
        names.emplace_back(next);
    }
}

template <typename T>
inline void verify_same(const std::string &name, const T a, const T b)
{
    if (a != b) {
        throw std::runtime_error(name);
    }
}

void verify_basic_info(const H5::H5File &file1, const H5::H5File &file2)
{
    if (TWIST::detect_archive_format(file1) == TWIST::ArchiveFormat::legacy_v1 && file1.nameExists("meta_data") && file1.openGroup("meta_data").nameExists("file_type")) {
        TWIST::FileType file_type;
        H5::Group group = file1.openGroup("meta_data");
        deserialize(group, "file_type", file_type);
        if (file_type == TWIST::FileType::spectrum) {
            return;
        }
    }

    const TWIST::ArchiveInfo info1 = TWIST::read_archive_info(file1);
    const TWIST::ArchiveInfo info2 = TWIST::read_archive_info(file2);
    TWIST::verify_model_and_param_compatibility(info1, info2, false);
}

void copy_dataset(const H5::Group &group_src, H5::Group &group_dst, const std::string_view &name)
{
    hsize_t dim;
    std::string buffer;
    H5::DataSet dataset_src = group_src.openDataSet(name.data());
    H5::DataSpace dataspace_src = dataset_src.getSpace();
    dataspace_src.getSimpleExtentDims(&dim);
    H5::DataSpace dataspace_dst(1, &dim);
    H5::DataType dtype = dataset_src.getDataType();
    H5::DataSet dataset_dst = group_dst.createDataSet(name.data(), dtype, dataspace_dst);
    dataset_src.read(buffer, dtype);
    dataset_dst.write(buffer, dtype);
}

void check_export_path(const std::filesystem::path &path)
{
    if (path.string().empty()) {
        throw std::runtime_error("A path must be provided when exporting data");
    }
    else if (path.has_parent_path()) {
        const auto &parent_path = path.parent_path();
        if (!std::filesystem::is_directory(parent_path)) {
            std::filesystem::create_directories(parent_path);
        }
    }
}

void verify_hdf5_file(const std::string &path)
{
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error(fmt::format("file {} does not exist", path));
    }
    else if (!H5::H5File::isHdf5(path)) {
        throw std::runtime_error(fmt::format("{} is not a valid hdf5 file", path));
    }
}

void verified_json_load(const std::string &path, simdjson::dom::element &doc, simdjson::dom::parser &parser)
{
    try {
        doc = parser.load(path);
    }
    catch (simdjson::simdjson_error &e) {
        throw std::runtime_error(fmt::format("failed to parse '{}' with error: {}", path, e.what()));
    }
}
