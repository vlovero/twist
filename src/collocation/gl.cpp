#include "fmt/core.h"
#include "h5_archive.h"
#include "serialize.h"


size_t extract_nstages(const H5::H5File &file, const std::string &branch_path)
{
    if (TWIST::detect_archive_format(file) == TWIST::ArchiveFormat::multi_branch_v2) {
        if (!branch_path.empty()) {
            H5::Group bg = file.openGroup(branch_path);
            size_t ncol = 0;
            read_attr<size_t>(bg, "nstages", ncol);
            return ncol;
        }
        TWIST::BranchInfo br = TWIST::resolve_branch(file, std::nullopt);
        return br.nstages;
    }

    size_t ncol;
    if (!branch_path.empty() && file.nameExists(branch_path)) {
        H5::Group bg = file.openGroup(branch_path);
        if (bg.nameExists("basic_info")) {
            H5::Group group = bg.openGroup("basic_info");
            deserialize(group, "nstages", ncol);
            return ncol;
        }
    }
    if (!file.exists("basic_info")) {
        throw std::runtime_error(fmt::format("basic_info is not present. {} was not created by TWIST's continuation command or has been corrupted", file.getFileName()));
    }
    H5::Group group = file.openGroup("basic_info");
    deserialize(group, "nstages", ncol);
    return ncol;
}

size_t extract_nstages(const H5::H5File &file)
{
    return extract_nstages(file, "");
}

size_t extract_nstages(const std::string &h5data_path, const std::string &branch_path)
{
    return extract_nstages(H5::H5File(h5data_path, H5F_ACC_RDONLY), branch_path);
}

size_t extract_nstages(const std::string &h5data_path)
{
    return extract_nstages(H5::H5File(h5data_path, H5F_ACC_RDONLY), "");
}
