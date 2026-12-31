#pragma once

#include "H5Cpp.h"
#include <array>
#include <vector>

template <typename data_t>
constexpr const H5::PredType &get_h5_type()
{
    if constexpr (std::is_same_v<data_t, double>) {
        return H5::PredType::NATIVE_DOUBLE;
    }
    else if constexpr (std::is_same_v<data_t, int>) {
        return H5::PredType::NATIVE_INT;
    }
    else if constexpr (std::is_same_v<data_t, int64_t>) {
        return H5::PredType::NATIVE_INT64;
    }
    else if constexpr (std::is_same_v<data_t, size_t>) {
        if constexpr (sizeof(size_t) == 8) {
            return H5::PredType::NATIVE_UINT64;
        }
        else {
            return H5::PredType::NATIVE_UINT32;
        }
    }
    else if constexpr (std::is_same_v<data_t, uint64_t>) {
        return H5::PredType::NATIVE_UINT64;
    }
    else if constexpr (std::is_same_v<data_t, char>) {
        return H5::PredType::NATIVE_CHAR;
    }
    else if constexpr (std::is_enum_v<data_t>) {
        return get_h5_type<std::underlying_type_t<data_t>>();
    }
    else {
        static_assert(!sizeof(data_t), "data type is not implemented");
    }
}

template <typename data_t>
void serialize(H5::Group &group, const std::string &name, data_t value)
{
    hsize_t len[1] = { 1 };
    H5::DataSpace dataspace(1, len);
    auto h5_type = get_h5_type<data_t>();
    H5::DataSet dataset{ group.createDataSet(name, h5_type, dataspace) };
    dataset.write(&value, h5_type);
}

template <typename data_t, hsize_t nelements>
void serialize(H5::Group &group, const std::string &name, const data_t *values, const std::array<hsize_t, nelements> &length)
{
    H5::DataSpace dataspace(length.size(), length.data());
    auto h5_type = get_h5_type<data_t>();
    H5::DataSet dataset{ group.createDataSet(name, h5_type, dataspace) };
    dataset.write(values, h5_type);
}

template <typename data_t>
void deserialize(H5::Group &group, const std::string &name, data_t &values)
{
    size_t i, ndim, size;
    H5::DataSet dataset = group.openDataSet(name);
    H5::DataSpace dataspace = dataset.getSpace();
    auto h5_type = get_h5_type<std::remove_pointer_t<data_t>>();

    if constexpr (std::is_pointer_v<data_t>) {
        ndim = dataspace.getSimpleExtentNdims();
        std::vector<hsize_t> dims(ndim);
        dataspace.getSimpleExtentDims(dims.data());

        for (i = 0, size = 1; i < ndim; i++) {
            size *= dims[i];
        }

        if (values != nullptr) {
            free(values);
        }
        if constexpr (std::is_same_v<char *, data_t>) {
            values = (data_t)calloc(size + 1, sizeof(char));
        }
        else {
            size *= sizeof(std::remove_pointer_t<data_t>);
            values = (data_t)malloc(size);
        }
        dataset.read(values, h5_type);
    }
    else {
        dataset.read(&values, h5_type);
    }
}

template <typename data_t>
void deserialize(H5::Group &group, const std::string &name, data_t &values, size_t &size)
{
    size_t i, ndim;
    H5::DataSet dataset = group.openDataSet(name);
    H5::DataSpace dataspace = dataset.getSpace();
    auto h5_type = get_h5_type<std::remove_pointer_t<data_t>>();

    size = 1;
    if constexpr (std::is_pointer_v<data_t>) {
        ndim = dataspace.getSimpleExtentNdims();
        std::vector<hsize_t> dims(ndim);
        dataspace.getSimpleExtentDims(dims.data());

        for (i = 0, size = 1; i < ndim; i++) {
            size *= dims[i];
        }

        if (values != nullptr) {
            free(values);
        }
        if constexpr (std::is_same_v<char *, data_t>) {
            values = (data_t)calloc(size + 1, sizeof(char));
        }
        else {
            size *= sizeof(std::remove_pointer_t<data_t>);
            values = (data_t)malloc(size);
            size /= sizeof(std::remove_pointer_t<data_t>);
        }
        dataset.read(values, h5_type);
    }
    else {
        dataset.read(&values, h5_type);
    }
}

template <typename data_t, size_t __size>
void deserialize(H5::Group &group, const std::string &name, data_t (&values)[__size])
{
    H5::DataSet dataset = group.openDataSet(name);
    H5::DataSpace dataspace = dataset.getSpace();
    auto h5_type = get_h5_type<std::remove_pointer_t<data_t>>();

    dataset.read(&values, h5_type);
}

/// @brief Create a variable-length UTF-8 HDF5 string datatype.
inline H5::StrType make_utf8_str_type()
{
    H5::StrType stype(H5::PredType::C_S1, H5T_VARIABLE);
    stype.setCset(H5T_CSET_UTF8);
    return stype;
}

/// @brief Write or overwrite a scalar numeric attribute on an HDF5 object (File, Group, or DataSet).
template <typename data_t>
void write_attr(const H5::H5Object &obj, const std::string &name, data_t value)
{
    H5::DataSpace space(H5S_SCALAR);
    const auto &h5_type = get_h5_type<data_t>();
    if (obj.attrExists(name)) {
        obj.removeAttr(name);
    }
    H5::Attribute attr = obj.createAttribute(name, h5_type, space);
    attr.write(h5_type, &value);
}

/// @brief Read a scalar numeric attribute from an HDF5 object.
template <typename data_t>
void read_attr(const H5::H5Object &obj, const std::string &name, data_t &value)
{
    H5::Attribute attr = obj.openAttribute(name);
    const auto &h5_type = get_h5_type<data_t>();
    attr.read(h5_type, &value);
}

/// @brief Write or overwrite a UTF-8 string attribute on an HDF5 object.
inline void write_attr_str(const H5::H5Object &obj, const std::string &name, const std::string &value)
{
    H5::DataSpace space(H5S_SCALAR);
    H5::StrType stype = make_utf8_str_type();
    if (obj.attrExists(name)) {
        obj.removeAttr(name);
    }
    H5::Attribute attr = obj.createAttribute(name, stype, space);
    attr.write(stype, value);
}

/// @brief Read a UTF-8 string attribute from an HDF5 object.
inline std::string read_attr_str(const H5::H5Object &obj, const std::string &name)
{
    H5::Attribute attr = obj.openAttribute(name);
    H5::StrType stype = attr.getStrType();
    std::string out;
    attr.read(stype, out);
    return out;
}

/// @brief Write a 1D dataset of UTF-8 strings (readable via h5py `.asstr()[:]` and MATLAB `h5read`).
inline void write_string_array(H5::Group &group, const std::string &name, const std::vector<std::string> &values)
{
    H5::StrType stype = make_utf8_str_type();
    const hsize_t dim[1] = { (hsize_t)values.size() };
    H5::DataSpace space(1, dim);
    if (group.nameExists(name)) {
        group.unlink(name);
    }
    H5::DataSet dset = group.createDataSet(name, stype, space);
    if (!values.empty()) {
        std::vector<const char *> ptrs(values.size());
        for (size_t i = 0; i < values.size(); i++) {
            ptrs[i] = values[i].c_str();
        }
        dset.write(ptrs.data(), stype);
    }
}

/// @brief Read a 1D dataset of UTF-8 strings.
inline std::vector<std::string> read_string_array(const H5::Group &group, const std::string &name)
{
    std::vector<std::string> out;
    if (!group.nameExists(name)) {
        return out;
    }
    H5::DataSet dset = group.openDataSet(name);
    H5::DataSpace space = dset.getSpace();
    hsize_t dim = 0;
    if (space.getSimpleExtentNdims() == 1) {
        space.getSimpleExtentDims(&dim);
    }
    if (dim == 0) {
        return out;
    }
    H5::StrType stype = make_utf8_str_type();
    std::vector<char *> raw((size_t)dim, nullptr);
    dset.read(raw.data(), stype);
    out.reserve((size_t)dim);
    for (hsize_t i = 0; i < dim; i++) {
        out.emplace_back(raw[(size_t)i] ? raw[(size_t)i] : "");
    }
    H5Dvlen_reclaim(stype.getId(), space.getId(), H5P_DEFAULT, raw.data());
    return out;
}

/// @brief Create an empty 1D chunked extendable dataset for streaming branch summaries.
template <typename data_t>
void create_extendable_1d(H5::Group &group, const std::string &name, hsize_t chunk_len = 128)
{
    const hsize_t init_dims[1] = { 0 };
    const hsize_t max_dims[1] = { H5S_UNLIMITED };
    const hsize_t chunk_dims[1] = { chunk_len };
    H5::DataSpace space(1, init_dims, max_dims);
    H5::DSetCreatPropList props;
    props.setChunk(1, chunk_dims);
    if (group.nameExists(name)) {
        group.unlink(name);
    }
    group.createDataSet(name, get_h5_type<data_t>(), space, props);
}

/// @brief Append a single scalar value to a 1D extendable dataset.
template <typename data_t>
void append_extendable_1d(H5::Group &group, const std::string &name, data_t value)
{
    H5::DataSet dset = group.openDataSet(name);
    H5::DataSpace fspace = dset.getSpace();
    hsize_t cur_dim[1] = { 0 };
    fspace.getSimpleExtentDims(cur_dim);
    const hsize_t new_dim[1] = { cur_dim[0] + 1 };
    dset.extend(new_dim);

    fspace = dset.getSpace();
    const hsize_t offset[1] = { cur_dim[0] };
    const hsize_t count[1] = { 1 };
    fspace.selectHyperslab(H5S_SELECT_SET, count, offset);
    H5::DataSpace mspace(1, count);
    dset.write(&value, get_h5_type<data_t>(), mspace, fspace);
}

/// @brief Create an empty 2D chunked extendable dataset of shape (0, ncols) for streaming parameter tables.
template <typename data_t>
void create_extendable_2d(H5::Group &group, const std::string &name, hsize_t ncols, hsize_t chunk_rows = 128)
{
    const hsize_t init_dims[2] = { 0, ncols };
    const hsize_t max_dims[2] = { H5S_UNLIMITED, ncols };
    const hsize_t chunk_dims[2] = { chunk_rows, ncols };
    H5::DataSpace space(2, init_dims, max_dims);
    H5::DSetCreatPropList props;
    props.setChunk(2, chunk_dims);
    if (group.nameExists(name)) {
        group.unlink(name);
    }
    group.createDataSet(name, get_h5_type<data_t>(), space, props);
}

/// @brief Append a single row of length ncols to a 2D extendable dataset.
template <typename data_t>
void append_extendable_2d(H5::Group &group, const std::string &name, const data_t *row, hsize_t ncols)
{
    H5::DataSet dset = group.openDataSet(name);
    H5::DataSpace fspace = dset.getSpace();
    hsize_t cur_dims[2] = { 0, 0 };
    fspace.getSimpleExtentDims(cur_dims);
    const hsize_t new_dims[2] = { cur_dims[0] + 1, cur_dims[1] };
    dset.extend(new_dims);

    fspace = dset.getSpace();
    const hsize_t offset[2] = { cur_dims[0], 0 };
    const hsize_t count[2] = { 1, ncols };
    fspace.selectHyperslab(H5S_SELECT_SET, count, offset);
    H5::DataSpace mspace(2, count);
    dset.write(row, get_h5_type<data_t>(), mspace, fspace);
}

/// @brief Create an empty 1D chunked extendable dataset of variable-length UTF-8 strings.
inline void create_extendable_string_1d(H5::Group &group, const std::string &name, hsize_t chunk_len = 16)
{
    const hsize_t init_dims[1] = { 0 };
    const hsize_t max_dims[1] = { H5S_UNLIMITED };
    const hsize_t chunk_dims[1] = { chunk_len };
    H5::DataSpace space(1, init_dims, max_dims);
    H5::DSetCreatPropList props;
    props.setChunk(1, chunk_dims);
    if (group.nameExists(name)) {
        group.unlink(name);
    }
    group.createDataSet(name, make_utf8_str_type(), space, props);
}

/// @brief Append a single UTF-8 string to a 1D extendable string dataset (creating it if missing).
inline void append_extendable_string_1d(H5::Group &group, const std::string &name, const std::string &value)
{
    if (!group.nameExists(name)) {
        create_extendable_string_1d(group, name);
    }
    H5::DataSet dset = group.openDataSet(name);
    H5::DataSpace fspace = dset.getSpace();
    hsize_t cur_dim[1] = { 0 };
    fspace.getSimpleExtentDims(cur_dim);
    const hsize_t new_dim[1] = { cur_dim[0] + 1 };
    dset.extend(new_dim);

    fspace = dset.getSpace();
    const hsize_t offset[1] = { cur_dim[0] };
    const hsize_t count[1] = { 1 };
    fspace.selectHyperslab(H5S_SELECT_SET, count, offset);
    H5::DataSpace mspace(1, count);
    const char *cstr = value.c_str();
    dset.write(&cstr, make_utf8_str_type(), mspace, fspace);
}