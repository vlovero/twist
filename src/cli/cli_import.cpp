#include "cli/cli_import.h"
#include "libloader.h"
#include "python/npy_array.h"
#include "serialize.h"

extern double *add_velocities(const int nside, const double *x, const double *y, const ptrdiff_t Nx, const ptrdiff_t node, const diffusion_t &diffusion);

int seek_next_line(FILE *file)
{
    int current_char, count;

    count = 0;

    while (true) {
        current_char = fgetc(file);
        if ((current_char == EOF) || (current_char == '\n')) {
            break;
        }
        count++;
    }

    return count;
}

std::tuple<ptrdiff_t, double *, double *> load_profiles_from_npy(const std::string &path, const int nstates)
{
    npy_array_t *npy_arr;
    ptrdiff_t nx, i, j;
    double *raw_data, *t, *y;

    npy_arr = npy_array_load(path.c_str());
    if (npy_arr == NULL) {
        throw std::runtime_error(fmt::format("Could not load {} as npy file. Check if file format is correct.", path));
    }

    if (2 != npy_arr->ndim) {
        throw std::runtime_error(fmt::format("data must have two dimensions ({} provided)", npy_arr->ndim));
    }
    if (npy_arr->shape[1] != (size_t)(1 + nstates)) {
        throw std::runtime_error(fmt::format("number of columns must be {} not {}", 1 + nstates, npy_arr->shape[1]));
    }
    if ((npy_arr->elem_size != 8) || (npy_arr->typechar != 'f')) {
        throw std::runtime_error("data type must be double/float64");
    }

    raw_data = (double *)npy_arr->data;
    nx = npy_arr->shape[0];
    t = (double *)malloc(nx * sizeof(double));
    y = (double *)malloc(nx * nstates * sizeof(double));
    if (npy_arr->fortran_order) {
        memcpy(t, raw_data, nx * sizeof(double));
        for (i = 0; i < nx; i++) {
            for (j = 0; j < nstates; j++) {
                y[i * nstates + j] = raw_data[(j + 1) * nx + i];
            }
        }
    }
    else {
        for (i = 0; i < nx; i++) {
            t[i] = raw_data[i * (nstates + 1)];
            for (j = 0; j < nstates; j++) {
                y[i * nstates + j] = raw_data[i * (nstates + 1) + (j + 1)];
            }
        }
    }

    npy_array_free(npy_arr);

    return { nx, t, y };
}

std::tuple<ptrdiff_t, double *, double *> load_profiles_from_hdf5(const std::string &path, const int nstates)
{
    if (!H5::H5File::isHdf5(path)) {
        throw std::runtime_error(fmt::format("{} is not a valid hdf5 file", path));
    }

    size_t nx, ntotal;
    double *x = NULL, *y = NULL;
    H5::H5File file(path, H5F_ACC_RDONLY);
    H5::Group group = file.openGroup("data");

    deserialize(group, "x", x, nx);
    deserialize(group, "y", y, ntotal);
    if ((ntotal / nx) != (size_t)nstates) {
        throw std::runtime_error(fmt::format("number of columns in 'data/y' must be {} not {}", nstates, ntotal / nx));
    }

    return { (ptrdiff_t)nx, x, y };
}

template <const char delimiter>
std::tuple<ptrdiff_t, double *, double *> load_profiles_from_delimited(const std::string &path, const int nstates)
{
    FILE *file;
    double *x, *y;
    ptrdiff_t nx, nxcap, ntext;
    int line_length, total_read, i, tmp, line_num;
    char *text;
    std::vector<char> buff;
    std::vector<double> row;

    if (!std::filesystem::exists(path)) {
        throw std::runtime_error(fmt::format("file {} does not exist", path));
    }

    file = (FILE *)fopen(path.c_str(), "r");
    if (file == NULL) {
        throw std::runtime_error(fmt::format("could not open file {}", path));
    }
    fseek(file, 0, SEEK_END);
    ntext = ftell(file);
    text = (char *)calloc(ntext + 1, 1);
    fseek(file, 0, SEEK_SET);
    fread(text, 1, ntext, file);
    fclose(file);

    nx = 0;
    nxcap = 1000;
    x = (double *)malloc(nxcap * sizeof(double));
    y = (double *)malloc(nxcap * nstates * sizeof(double));

    total_read = 0;
    line_num = 0;
    while (total_read < ntext) {
        const int line_start = total_read;
        while ((total_read < ntext) && (text[total_read] != '\n') && (text[total_read] != '\0')) {
            total_read++;
        }
        line_length = total_read - line_start;
        if ((total_read < ntext) && (text[total_read] == '\n')) {
            total_read++;
        }
        // Strip optional trailing '\r' for CRLF files
        if ((line_length > 0) && (text[line_start + line_length - 1] == '\r')) {
            line_length--;
        }
        line_num++;

        buff.reserve((size_t)line_length + 1);
        buff.clear();
        row.clear();

        // Loop over row and parse doubles
        for (i = 0; i < line_length; i++) {
            tmp = text[line_start + i];
            if (tmp == delimiter) {
                if constexpr (delimiter == ' ') {
                    // Coalesce consecutive/leading spaces in whitespace-delimited .dat files
                    if (buff.empty()) {
                        continue;
                    }
                }
                buff.emplace_back('\0');
                row.emplace_back(atof(buff.data()));
                buff.clear();
                continue;
            }
            buff.emplace_back(tmp);
        }
        // Parse final token on the line
        if (!buff.empty()) {
            buff.emplace_back('\0');
            row.emplace_back(atof(buff.data()));
            buff.clear();
        }
        // Skip empty / blank lines
        if (row.empty()) {
            continue;
        }

        // Make sure row matches expected dimensions
        if (row.size() != (size_t)(nstates + 1)) {
            free(text);
            free(x);
            free(y);
            throw std::runtime_error(fmt::format("on line {} there were {} entries (expected {})", line_num, row.size(), nstates + 1));
        }

        // Add data to x and y
        nx++;
        if (nxcap < nx) {
            nxcap = std::max(nx, 2 * nxcap);
            x = (double *)realloc(x, nxcap * sizeof(double));
            y = (double *)realloc(y, nxcap * nstates * sizeof(double));
        }
        x[nx - 1] = row[0];
        memcpy(&y[(nx - 1) * nstates], &row[1], nstates * sizeof(double));
    }

    free(text);
    fmt::println("loaded {} data points", nx);

    return { nx, x, y };
}

auto load_needed_data(const std::string &spec_path, const std::string &parameter_set, const double wave_speed)
{
    bool is_missing;
    TWIST::LibHandle lib;
    std::string lib_path;
    func_t func_ode;
    diffusion_t diffusion;
    size_t node;
    double L;
    std::vector<std::string> params;
    std::vector<double> p = { wave_speed };
    json_res_t name;
    simdjson::dom::parser parser;
    simdjson::dom::element doc;

    if (!std::filesystem::exists(spec_path)) {
        throw std::runtime_error(fmt::format("file {} does not exist", spec_path));
    }

    try {
        doc = parser.load(spec_path);
    }
    catch (simdjson::simdjson_error &e) {
        throw std::runtime_error(fmt::format("Could not parse file {} ({})", spec_path, e.what()));
    }

    // get name and libpath
    name = get_json_entry(doc, "name", false, is_missing);
    lib_path = fmt::format(".cache/models/lib/{}{}", std::string_view{ name.get_c_str() }, TWIST_LIB_EXT);
    if (!std::filesystem::exists(lib_path)) {
        throw std::runtime_error(fmt::format("{} model does not have a compiled library. Make sure to create it with `twist build <path to model spec>`", std::string_view{ name.get_c_str() }));
    }

    // load ode rhs (needed if estimating wave speed)
    lib = TWIST::open_shared_library(lib_path);
    func_ode = TWIST::load_symbol<func_t>(lib, "func_ode");

    // load misc things
    diffusion = load_diffusion(doc);
    node = entry_to_map("system", doc).size();
    L = get_json_double(doc, "spatial_period");

    // load parameter related things
    params = entry_to_list<std::string>("params", doc, false);

    {
        auto parameter_sets = get_json_object(doc, "parameter_sets");
        auto pset_obj_ref = get_json_object(parameter_sets.value(), parameter_set.c_str());

        if (pset_obj_ref.size() != params.size()) {
            throw std::runtime_error(fmt::format("size of '{}' parameter set ({}) does not match number of model paramters ({})", parameter_set, pset_obj_ref.size(), params.size()));
        }
#ifdef TEST_WAVE_NUMBER_PARAM
        p.resize(params.size() + 3);
#else
        p.resize(params.size() + 2);
#endif
        for (auto [pname, value] : pset_obj_ref) {
            auto where = std::find(params.begin(), params.end(), pname);
            if (where != params.end()) {
                p[1 + where - params.begin()] = value;
            }
            else {
                throw std::runtime_error(fmt::format("parameter '{}' does not match any paramters from ({})", pname, fmt::join(params, ", ")));
            }
        }
        // default scaling of 1
        p[params.size() + 1] = 1.0;
#ifdef TEST_WAVE_NUMBER_PARAM
        p[params.size() + 2] = 1.0;
#endif
    }

    return std::make_tuple(std::string{ name.get_c_str() }, node, diffusion, L, func_ode, p, lib);
}

void store_initial_wave(const std::string &name, const std::string &parameter_set, const double *t, const double *u, const size_t node, const size_t Nx, const double wave_speed, const diffusion_t &diffusion)
{
    std::filesystem::create_directories(".cache/models/init_data");
    std::string file_path = fmt::format(".cache/models/init_data/{}-{}.h5", name, parameter_set);
    H5::H5File file(file_path, H5F_ACC_TRUNC);
    {
        H5::Group group(file.createGroup("meta_data"));
        const std::string program_argv{ get_program_argv() };
        const std::string cwd = std::filesystem::current_path().string();
        serialize<int>(group, "file_type", 1);
        serialize<char, 1>(group, "cmdline", program_argv.c_str(), { program_argv.size() });
        serialize<char, 1>(group, "directory", cwd.c_str(), { cwd.size() });
    }
    H5::Group group(file.createGroup("data"));
    serialize<double, 1>(group, "y", u, { Nx * (node + diffusion.size()) });
    serialize<size_t>(group, "nnodes", Nx);
    serialize<double>(group, "wave_speed", wave_speed);
    serialize<double, 1>(group, "t", t, { Nx });
}

/**
 * @brief Estimate the traveling wave speed c via L2 projection of c * U_x = D * U_xx + f(U; p).
 *
 * Resamples the periodic profile onto a uniform grid of (nx - 1) unique periodic points.
 * When @p derivatives_included is true, @p y uses TWIST's interleaved layout (each diffusive
 * variable immediately followed by its physical spatial derivative dU/dx); those derivatives
 * are used directly for U_x and differentiated once for U_xx.
 */
double estimate_wave_speed(func_t func, const ptrdiff_t nx, const ptrdiff_t n_ode, const double *x, const double *y, const double *p, const diffusion_t &diffusion, const bool derivatives_included)
{
    const ptrdiff_t n_cols = derivatives_included ? (n_ode + (ptrdiff_t)diffusion.size()) : n_ode;
    const ptrdiff_t n_per = nx - 1;
    double wave_speed, num, den, L, dx;
    double *x_interp, *y_interp, *G;
    double first[n_ode];
    double state_i[n_ode];
    ptrdiff_t state_col[n_ode];
    double diff_coeff[n_ode];
    bool is_diff[n_ode];
    ptrdiff_t i, j, jl, jc, jr;

    fmt::println(COLOR_YELLOW "[Warning]: estimating the wave speed from only data can lead to bad initial approximations" COLOR_RESET);

    for (j = 0; j < n_ode; j++) {
        is_diff[j] = false;
        diff_coeff[j] = 0.0;
    }
    for (const auto &[index, coeff] : diffusion) {
        is_diff[index] = true;
        diff_coeff[index] = coeff;
    }
    {
        ptrdiff_t col = 0;
        for (j = 0; j < n_ode; j++) {
            state_col[j] = col;
            col += (derivatives_included && is_diff[j]) ? 2 : 1;
        }
    }

    L = x[nx - 1] - x[0];
    x_interp = (double *)malloc(n_per * sizeof(double));
    y_interp = (double *)malloc(n_per * n_cols * sizeof(double));
    G = (double *)malloc(n_per * n_ode * sizeof(double));

    // Uniform periodic grid excluding the duplicated right endpoint x = L
    dx = L / (double)n_per;
    for (i = 0; i < n_per; i++) {
        x_interp[i] = x[0] + (double)i * dx;
    }
    interp(y_interp, n_per, x_interp, x, y, nx, n_cols);

    for (i = 0; i < n_per; i++) {
        if (derivatives_included) {
            for (j = 0; j < n_ode; j++) {
                state_i[j] = y_interp[i * n_cols + state_col[j]];
            }
            func(state_i, p, &G[i * n_ode]);
        }
        else {
            func(&y_interp[i * n_ode], p, &G[i * n_ode]);
        }
    }

    num = 0.0;
    den = 0.0;
    for (i = 0; i < n_per; i++) {
        jl = (i - 1 + n_per) % n_per;
        jc = i;
        jr = (i + 1) % n_per;

        if (derivatives_included) {
            for (j = 0; j < n_ode; j++) {
                const ptrdiff_t scol = state_col[j];
                if (is_diff[j]) {
                    const ptrdiff_t dcol = scol + 1;
                    first[j] = y_interp[jc * n_cols + dcol];
                    G[jc * n_ode + j] += diff_coeff[j] * (y_interp[jr * n_cols + dcol] - y_interp[jl * n_cols + dcol]) / (2.0 * dx);
                }
                else {
                    first[j] = (y_interp[jr * n_cols + scol] - y_interp[jl * n_cols + scol]) / (2.0 * dx);
                }
            }
        }
        else {
            // Centered first derivative on uniform periodic grid
            for (j = 0; j < n_ode; j++) {
                first[j] = (y_interp[jr * n_ode + j] - y_interp[jl * n_ode + j]) / (2.0 * dx);
            }
            // Centered second derivative for diffusive variables
            for (const auto &[index, coeff] : diffusion) {
                G[jc * n_ode + index] += coeff * (y_interp[jl * n_ode + index] - 2.0 * y_interp[jc * n_ode + index] + y_interp[jr * n_ode + index]) / (dx * dx);
            }
        }

        num += inner(&G[jc * n_ode], first, n_ode);
        den += inner(first, first, n_ode);
    }

    free(x_interp);
    free(y_interp);
    free(G);

    if (den <= 0.0 || !std::isfinite(den)) {
        throw std::runtime_error("Cannot estimate wave speed from a spatially constant profile; pass -c/--wave-speed explicitly");
    }

    wave_speed = num / den;
    return wave_speed;
}

int ImportArgs::run()
{
    double *x, *y, *u;
    ptrdiff_t i, nx;
    std::tuple<long, double *, double *> res;

    // get needed info from spec file (name, diffusion, num states)
    auto [name, n_ode, diffusion, L, func_ode, p, lib_handle] = load_needed_data(spec_path, parameter_set, wave_speed);
    const size_t n_cols = derivatives_included ? (n_ode + diffusion.size()) : n_ode;

    if (!std::filesystem::exists(data_path)) {
        throw std::runtime_error(fmt::format("{} does not exist", data_path));
    }

    switch (file_type) {
    case TWIST::TextFileTypes::csv:
        res = load_profiles_from_delimited<','>(data_path, (int)n_cols);
        break;
    case TWIST::TextFileTypes::tsv:
        res = load_profiles_from_delimited<'\t'>(data_path, (int)n_cols);
        break;
    case TWIST::TextFileTypes::dat:
        res = load_profiles_from_delimited<' '>(data_path, (int)n_cols);
        break;
    case TWIST::TextFileTypes::npy:
        res = load_profiles_from_npy(data_path, (int)n_cols);
        break;
    case TWIST::TextFileTypes::h5:
        res = load_profiles_from_hdf5(data_path, (int)n_cols);
        break;
    default:
        throw std::runtime_error("Unsupported import file type");
    }

    nx = std::get<0>(res);
    x = std::get<1>(res);
    y = std::get<2>(res);

    if (nx < 2) {
        free(x);
        free(y);
        throw std::runtime_error(fmt::format("Imported data file '{}' must contain at least 2 spatial points (found {})", data_path, nx));
    }

    // Shift spatial grid so x[0] == 0 across all import formats
    const double x0 = x[0];
    for (i = 0; i < nx; i++) {
        x[i] -= x0;
    }

    // Verify domain length matches JSON spatial_period within floating-point text tolerance
    const double domain_len = x[nx - 1];
    const double domain_tol = 1e-6 * std::max(1.0, std::abs(L));
    if (domain_len <= 0.0 || std::abs(domain_len - L) > domain_tol) {
        free(x);
        free(y);
        throw std::runtime_error(fmt::format("Domain length in data file ({:.12g}) does not match spatial period in JSON file ({:.12g})", domain_len, L));
    }

    // Estimate wave speed if not supplied on CLI
    if (!std::isfinite(wave_speed)) {
        wave_speed = estimate_wave_speed(func_ode, nx, (ptrdiff_t)n_ode, x, y, p.data(), diffusion, derivatives_included);
        fmt::println("estimated wave speed: {:.8e}", wave_speed);
    }

    // Generate profile to store (interleaved with diffusive derivatives)
    if (derivatives_included) {
        u = y;
    }
    else {
        u = add_velocities(2, x, y, nx, (ptrdiff_t)n_ode, diffusion);
    }
    for (i = 0; i < nx; i++) {
        x[i] /= domain_len;
    }
    x[0] = 0.0;
    x[nx - 1] = 1.0;

    store_initial_wave(name, parameter_set, x, u, n_ode, (size_t)nx, wave_speed, diffusion);

    free(x);
    free(y);
    if (!derivatives_included) {
        delete[] u;
    }

    return 0;
}

void ImportArgs::welcome()
{
    fmt::println("Import data and generate an initial guess to a traveling wave");
}