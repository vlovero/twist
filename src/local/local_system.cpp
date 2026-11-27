#include "local/local_system.h"
#include "cli/load.h"
#include "cli/model_generation.h"
#include "fmt/core.h"
#include "fmt/ranges.h"
#include "libloader.h"
#include "tools/helpers.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace TWIST::Local
{
    static std::vector<int> indices_to_insert(const diffusion_t &diffusion)
    {
        int offset = 1;
        std::vector<int> to_insert;
        to_insert.reserve(diffusion.size());
        for (const auto &[k, _] : diffusion) {
            to_insert.push_back(k + offset);
            offset++;
        }
        return to_insert;
    }

    LocalODESystem::LocalODESystem(LocalODESystem &&other) noexcept
        : m_func(other.m_func),
          m_fjac(other.m_fjac),
          m_pjac(other.m_pjac),
          m_lib(other.m_lib),
          m_mode(other.m_mode),
          m_nsys(other.m_nsys),
          m_np(other.m_np),
          m_pindex(other.m_pindex),
          m_wave_speed(other.m_wave_speed),
          m_y_init(other.m_y_init),
          m_p_init(other.m_p_init),
          m_name(std::move(other.m_name)),
          m_parameter_set(std::move(other.m_parameter_set)),
          m_parameter_name(std::move(other.m_parameter_name)),
          m_spec_path(std::move(other.m_spec_path)),
          m_state_names(std::move(other.m_state_names)),
          m_param_names(std::move(other.m_param_names)),
          m_transforms(std::move(other.m_transforms))
    {
        other.m_func = nullptr;
        other.m_fjac = nullptr;
        other.m_pjac = nullptr;
        other.m_lib = nullptr;
        other.m_y_init = nullptr;
        other.m_p_init = nullptr;
        other.m_nsys = 0;
        other.m_np = 0;
    }

    LocalODESystem &LocalODESystem::operator=(LocalODESystem &&other) noexcept
    {
        if (this != &other) {
            clear();
            m_func = other.m_func;
            m_fjac = other.m_fjac;
            m_pjac = other.m_pjac;
            m_lib = other.m_lib;
            m_mode = other.m_mode;
            m_nsys = other.m_nsys;
            m_np = other.m_np;
            m_pindex = other.m_pindex;
            m_wave_speed = other.m_wave_speed;
            m_y_init = other.m_y_init;
            m_p_init = other.m_p_init;
            m_name = std::move(other.m_name);
            m_parameter_set = std::move(other.m_parameter_set);
            m_parameter_name = std::move(other.m_parameter_name);
            m_spec_path = std::move(other.m_spec_path);
            m_state_names = std::move(other.m_state_names);
            m_param_names = std::move(other.m_param_names);
            m_transforms = std::move(other.m_transforms);

            other.m_func = nullptr;
            other.m_fjac = nullptr;
            other.m_pjac = nullptr;
            other.m_lib = nullptr;
            other.m_y_init = nullptr;
            other.m_p_init = nullptr;
            other.m_nsys = 0;
            other.m_np = 0;
        }
        return *this;
    }

    LocalODESystem::~LocalODESystem()
    {
        clear();
    }

    void LocalODESystem::clear()
    {
        if (m_y_init) {
            free(m_y_init);
            m_y_init = nullptr;
        }
        if (m_p_init) {
            free(m_p_init);
            m_p_init = nullptr;
        }
        if (m_lib) {
            dlclose(m_lib);
            m_lib = nullptr;
        }
        m_func = nullptr;
        m_fjac = nullptr;
        m_pjac = nullptr;
        m_nsys = 0;
        m_np = 0;
    }

    void LocalODESystem::loadFromSpec(
        const std::string &spec_path,
        const std::string &parameter_name,
        const std::string &parameter_set,
        const LocalMode mode,
        const double wave_speed
    )
    {
        clear();

        if (!std::filesystem::exists(spec_path)) {
            throw std::runtime_error(fmt::format("Model spec file '{}' does not exist", spec_path));
        }

        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        verified_json_load(spec_path, doc, parser);

        auto system_map = entry_to_map("system", doc);
        const size_t node = system_map.size();
        m_name = std::string(get_json_string(doc, "name"));
        m_parameter_set = parameter_set;
        m_parameter_name = parameter_name;
        m_spec_path = spec_path;
        m_mode = mode;
        m_wave_speed = wave_speed;

        const std::string lib_path = fmt::format(".cache/models/lib/{}{}", m_name, TWIST_LIB_EXT);
        if (!std::filesystem::exists(lib_path)) {
            throw std::runtime_error(fmt::format(
                "{} model does not have a compiled library at '{}'. Run `twist build {}` first.",
                m_name, lib_path, spec_path
            ));
        }

        m_lib = dlopen(lib_path.c_str(), RTLD_LAZY);
        if (!m_lib) {
            const char *err = dlerror();
            throw std::runtime_error(fmt::format(
                "Failed to load compiled library '{}': {}",
                lib_path, err ? err : "unknown error"
            ));
        }

        const char *sym_func = (mode == LocalMode::ode) ? "func_ode" : "func";
        const char *sym_fjac = (mode == LocalMode::ode) ? "fjac_ode" : "fjac";
        const char *sym_pjac = (mode == LocalMode::ode) ? "pjac_ode" : "pjac";

        m_func = (func_t)dlsym(m_lib, sym_func);
        m_fjac = (func_t)dlsym(m_lib, sym_fjac);
        m_pjac = (pjac_t)dlsym(m_lib, sym_pjac);

        if (!m_func || !m_fjac || !m_pjac) {
            std::string missing;
            if (!m_func) missing += sym_func;
            if (!m_fjac) {
                if (!missing.empty()) missing += ", ";
                missing += sym_fjac;
            }
            if (!m_pjac) {
                if (!missing.empty()) missing += ", ";
                missing += sym_pjac;
            }
            clear();
            throw std::runtime_error(fmt::format(
                "Compiled model '{}' is missing symbol(s): [{}]. Rebuild it with `twist build {}`.",
                lib_path, missing, spec_path
            ));
        }

        auto params = entry_to_list<std::string>("params", doc, false);
        auto rest_state = entry_to_list<double>("rest_state", doc, false);
        if (rest_state.size() != node) {
            throw std::runtime_error(fmt::format(
                "Number of states in 'rest_state' ({}) does not match number of states in 'system' ({})",
                rest_state.size(), node
            ));
        }

        m_state_names.clear();
        m_state_names.reserve(node);
        for (const auto &[key, _] : system_map) {
            m_state_names.emplace_back(key);
        }

        auto transforms = load_transforms(doc);
        m_transforms.clear();
        for (const auto &[var_name, shift_and_scale] : transforms) {
            const auto [shift, scale] = shift_and_scale;
            auto where = std::find(m_state_names.begin(), m_state_names.end(), var_name);
            if (where == m_state_names.end()) {
                continue;
            }
            const ptrdiff_t i = where - m_state_names.begin();
            rest_state[i] = (rest_state[i] + shift) / scale;
            m_transforms.push_back({ (int)i, shift, scale });
        }

        if (mode == LocalMode::twave) {
            auto diffusion = load_diffusion(doc);
            auto indices = indices_to_insert(diffusion);
            for (const int idx : indices) {
                const std::string vel_name = fmt::format("d({})/dxi", m_state_names[idx - 1]);
                rest_state.insert(rest_state.begin() + idx, 0.0);
                m_state_names.insert(m_state_names.begin() + idx, vel_name);
            }
            for (auto &tr : m_transforms) {
                int shift_idx = 0;
                for (const int idx : indices) {
                    if (idx <= tr.index + shift_idx) {
                        shift_idx++;
                    }
                }
                tr.index += shift_idx;
            }
        }

        // Build full parameter list [c, params..., sps, (wave_number)]
        m_param_names.clear();
        m_param_names.push_back("c");
        for (const auto &pn : params) {
            m_param_names.push_back(pn);
        }
        m_param_names.push_back("sps");
#ifdef TEST_WAVE_NUMBER_PARAM
        m_param_names.push_back("wave_number");
#endif

        // Resolve pindex
        auto loc = std::find(params.begin(), params.end(), parameter_name);
        if ((parameter_name == "sps") || (parameter_name == "spatial_period_scale")) {
            m_pindex = (int)params.size() + 1;
        }
        else if (parameter_name == "c") {
            if (mode == LocalMode::ode) {
                throw std::runtime_error("Parameter 'c' (wave speed) is only valid with --twave-coords.");
            }
            m_pindex = 0;
        }
#ifdef TEST_WAVE_NUMBER_PARAM
        else if (parameter_name == "wave_number") {
            m_pindex = (int)params.size() + 2;
        }
#endif
        else if (loc == params.end()) {
            throw std::runtime_error(fmt::format(
                "'{}' is not a valid parameter name. Valid parameters: [{}]",
                parameter_name, fmt::join(params, ", ")
            ));
        }
        else {
            m_pindex = 1 + (int)(loc - params.begin());
        }

        // Populate p array from parameter_sets
        auto parameter_sets = get_json_object(doc, "parameter_sets");
        auto pset_obj_ref = get_json_object(parameter_sets.value(), parameter_set.c_str());
        if (pset_obj_ref.size() != params.size()) {
            throw std::runtime_error(fmt::format(
                "Size of '{}' parameter set ({}) does not match number of model parameters ({})",
                parameter_set, pset_obj_ref.size(), params.size()
            ));
        }

        m_nsys = (ptrdiff_t)rest_state.size();
#ifdef TEST_WAVE_NUMBER_PARAM
        m_np = (ptrdiff_t)params.size() + 3;
#else
        m_np = (ptrdiff_t)params.size() + 2;
#endif
        m_y_init = (double *)malloc((size_t)m_nsys * sizeof(double));
        m_p_init = (double *)malloc((size_t)m_np * sizeof(double));
        memcpy(m_y_init, rest_state.data(), (size_t)m_nsys * sizeof(double));

        m_p_init[0] = (mode == LocalMode::twave) ? wave_speed : 0.0;
        for (auto [pname, value] : pset_obj_ref) {
            auto where = std::find(params.begin(), params.end(), pname);
            if (!value.is_double()) {
                throw std::runtime_error(fmt::format(
                    "Provided value for parameter_sets/{}/{} is not a number",
                    parameter_set, pname
                ));
            }
            if (where != params.end()) {
                m_p_init[1 + (where - params.begin())] = value.get_double();
            }
            else {
                throw std::runtime_error(fmt::format(
                    "Parameter '{}' does not match any parameters from ({})",
                    pname, fmt::join(params, ", ")
                ));
            }
        }
        m_p_init[params.size() + 1] = 1.0;
#ifdef TEST_WAVE_NUMBER_PARAM
        m_p_init[params.size() + 2] = 1.0;
#endif
    }

    void LocalODESystem::initFromFunctions(
        func_t func,
        func_t fjac,
        pjac_t pjac,
        const ptrdiff_t nsys,
        const ptrdiff_t np,
        const int pindex,
        const double *y_init,
        const double *p_init,
        const std::string &name,
        const std::string &parameter_set,
        const std::string &parameter_name,
        const LocalMode mode
    )
    {
        clear();
        if (!func || !fjac || !pjac) {
            throw std::runtime_error("LocalODESystem::initFromFunctions received null function pointer");
        }
        m_func = func;
        m_fjac = fjac;
        m_pjac = pjac;
        m_nsys = nsys;
        m_np = np;
        m_pindex = pindex;
        m_mode = mode;
        m_name = name;
        m_parameter_set = parameter_set;
        m_parameter_name = parameter_name;

        m_y_init = (double *)malloc((size_t)m_nsys * sizeof(double));
        m_p_init = (double *)malloc((size_t)m_np * sizeof(double));
        memcpy(m_y_init, y_init, (size_t)m_nsys * sizeof(double));
        memcpy(m_p_init, p_init, (size_t)m_np * sizeof(double));

        m_state_names.clear();
        for (ptrdiff_t i = 0; i < m_nsys; i++) {
            m_state_names.push_back(fmt::format("u_{}", i));
        }
        m_param_names.clear();
        for (ptrdiff_t i = 0; i < m_np; i++) {
            if (i == pindex) {
                m_param_names.push_back(parameter_name);
            }
            else {
                m_param_names.push_back(fmt::format("p_{}", i));
            }
        }
    }

    void LocalODESystem::overrideInitialState(const double *y, const ptrdiff_t len)
    {
        if (len != m_nsys) {
            throw std::runtime_error(fmt::format(
                "Initial state dimension ({}) does not match system dimension ({})",
                len, m_nsys
            ));
        }
        memcpy(m_y_init, y, (size_t)m_nsys * sizeof(double));
    }

    void LocalODESystem::overrideParameterValue(const int idx, const double val)
    {
        if ((idx < 0) || (idx >= (int)m_np)) {
            throw std::runtime_error(fmt::format("Parameter index {} out of range [0, {})", idx, m_np));
        }
        m_p_init[idx] = val;
    }
} // namespace TWIST::Local
