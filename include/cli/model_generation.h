#pragma once

#include "simdjson.h"
#include "tsl/ordered_map.h"
#include <utility>
#include <vector>

std::vector<std::pair<int, double>> load_diffusion(const simdjson::dom::element &doc);
tsl::ordered_map<std::string, std::pair<double, double>> load_transforms(const simdjson::dom::element &doc);
/// @brief Generate C++ source and optionally compile a shared library from a model JSON spec.
/// @param path Path to the model JSON specification file.
/// @param compiler C++ compiler executable (e.g. "g++", "clang++").
/// @param source_only If true, write only the generated C++ source file without compiling.
/// @param overwrite If true, overwrite an existing compiled model library without prompting on stdin.
void compile_model(const char *path, const char *compiler, const bool source_only, const bool overwrite = false);