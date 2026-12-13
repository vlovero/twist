#pragma once

#include "H5Cpp.h"
#include "h5_archive.h"


void refine_between_solutions(H5::H5File &data, const int index1, const int index2, const double dsabs);
void refine_between_solutions(H5::H5File &data, const TWIST::BranchInfo &branch, const int index1, const int index2, const double dsabs);
