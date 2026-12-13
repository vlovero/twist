#pragma once

#include "H5Cpp.h"
#include "h5_archive.h"


void insert_data(H5::H5File &main_file, H5::H5File &other_file);
void insert_data(H5::H5File &main_file, const TWIST::BranchInfo &main_br, H5::H5File &other_file, const TWIST::BranchInfo &other_br);
