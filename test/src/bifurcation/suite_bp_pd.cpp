#include "H5Cpp.h"
#include "collocator.h"
#include "h5_archive.h"
#include "libloader.h"
#include "postprocess.h"
#include "serialize.h"
#include "shared.h"
#include "suites.h"
#include "test_process.h"
#include "tools/helpers.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        int run_cmd_checked(const std::string &cmd)
        {
            std::string out;
            const int rc = run_command_capture(cmd, out);
            if (rc != 0) {
                fmt::println("Command failed (rc={}): {}\n{}", rc, cmd, out);
            }
            return rc;
        }

        void test_diffusive_lorenz_branch_point(TestContext &ctx)
        {
            const std::string tmp_spec = (ctx.tempRoot() / "__twist_test_lorenz_sym.json").string();
            const std::string tag = "__test_bp_det";
            const std::string h5_path = fmt::format(".cache/continuation_data/__twist_test_lorenz_sym-default-rho-{}.h5", tag);
            const std::string lib_path = fmt::format(".cache/models/lib/__twist_test_lorenz_sym{}", TWIST_LIB_EXT);
            std::error_code ec;
            std::filesystem::remove(lib_path, ec);

            ctx.trackPath(tmp_spec);
            ctx.trackPath(h5_path);
            ctx.trackPath(".cache/models/src/__twist_test_lorenz_sym.cpp");
            ctx.trackPath(lib_path);
            ctx.trackPath(".cache/models/init_data/__twist_test_lorenz_sym-default.h5");

            const std::string json_src = R"JSON({
    "name": "__twist_test_lorenz_sym",
    "system": {
        "x": "sigma * (y - x)",
        "y": "x * (rho - z) - y",
        "z": "x * y - beta * z"
    },
    "transforms": {
        "x": [ 0.0, 50.0 ],
        "y": [ 0.0, 100.0 ],
        "z": [ 0.0, 200.0 ]
    },
    "params": [ "sigma", "rho", "beta" ],
    "diffusion": { "x": 0.2, "y": 0.2, "z": 0.2 },
    "spatial_period": 10.0,
    "rest_state": [ 40.1819852209376, 103.74069216258577, 348.9997264255059 ],
    "parameter_sets": {
        "default": { "sigma": 10.0, "rho": 350.0, "beta": 2.6666666666666665 }
    }
})JSON";
            TWIST_TEST_CHECK(write_text_file(tmp_spec, json_src));

            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("printf 'y\\n' | {} build {} 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} initialize {} --time-ode 0.3986 --time-pde 2.0 --steady-tol 1e-4 -c --max-steps 500 --min-nodes 30 < /dev/null 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} continuation {} --parameter-set default --solve-init -b -p rho --ds 1.0 --dsmin 1e-4 --dsmax 2.0 --parmin 335 --parmax 355 -t {} --solve-min-nodes 15 --solve-geps 1e-12 < /dev/null 2>&1", ctx.twistBin(), tmp_spec, tag)) == 0);
            TWIST_TEST_CHECK(std::filesystem::exists(h5_path));

            {
                H5::H5File h5(h5_path, H5F_ACC_RDONLY);
                const size_t nsol = (size_t)get_number_of_solutions(h5);
                TWIST_TEST_CHECK(nsol >= 6);
                bool saw_amr_change = false;
                size_t nn0 = 0;
                for (size_t k = 0; k < nsol; k++) {
                    TWIST::Collocator col(h5, (int)k);
                    if (k == 0) {
                        nn0 = col.getNNodes();
                    }
                    else if (col.getNNodes() != nn0) {
                        saw_amr_change = true;
                    }
                    const SpatialFloquetPDInfo pd = evaluate_spatial_floquet_pd(col);
                    TWIST_TEST_CHECK(pd.valid);
                    TWIST_TEST_CHECK(pd.trivial_log_err < 1e-4);
                }
                TWIST_TEST_CHECK(saw_amr_change);
            }

            const std::vector<StandardBifurcationBracket> bp = detect_all_branch_points_inplace(h5_path, true);
            const std::vector<StandardBifurcationBracket> pd = detect_all_period_doubling_inplace(h5_path, true);

            TWIST_TEST_CHECK(bp.size() == 1);
            TWIST_TEST_CHECK(pd.empty());
            TWIST_TEST_CHECK(bp[0].type == TWIST::SolutionTypes::branchPoint);
            TWIST_TEST_CHECK(bp[0].index_left >= 0);
            TWIST_TEST_CHECK(bp[0].index_right == bp[0].index_left + 1);
            TWIST_TEST_CHECK(bp[0].param_left > 340.0 && bp[0].param_right < 346.0);
            TWIST_TEST_CHECK(std::abs(bp[0].speed_left) > 1.0);

            {
                H5::H5File h5(h5_path, H5F_ACC_RDONLY);
                const TWIST::BranchInfo br = TWIST::resolve_branch(h5, std::nullopt);
                H5::Group sg = TWIST::open_solutions_group(h5, br).openGroup(fmt::format("{}", bp[0].tag_index));
                uint64_t st = 0;
                if (sg.attrExists("solution_type_id")) {
                    read_attr<uint64_t>(sg, "solution_type_id", st);
                }
                else {
                    deserialize(sg, "stype", st);
                }
                TWIST_TEST_CHECK(st == (uint64_t)TWIST::SolutionTypes::branchPoint);
            }
        }

        void test_diffusive_lorenz_period_doubling(TestContext &ctx)
        {
            const std::string tmp_spec = (ctx.tempRoot() / "__twist_test_lorenz_asym.json").string();
            const std::string tag = "__test_pd_det";
            const std::string h5_path = fmt::format(".cache/continuation_data/__twist_test_lorenz_asym-default-rho-{}.h5", tag);
            const std::string lib_path = fmt::format(".cache/models/lib/__twist_test_lorenz_asym{}", TWIST_LIB_EXT);
            std::error_code ec;
            std::filesystem::remove(lib_path, ec);

            ctx.trackPath(tmp_spec);
            ctx.trackPath(h5_path);
            ctx.trackPath(".cache/models/src/__twist_test_lorenz_asym.cpp");
            ctx.trackPath(lib_path);
            ctx.trackPath(".cache/models/init_data/__twist_test_lorenz_asym-default.h5");

            const std::string json_src = R"JSON({
    "name": "__twist_test_lorenz_asym",
    "system": {
        "x": "sigma * (y - x)",
        "y": "x * (rho - z) - y",
        "z": "x * y - beta * z"
    },
    "transforms": {
        "x": [ 0.0, 50.0 ],
        "y": [ 0.0, 100.0 ],
        "z": [ 0.0, 200.0 ]
    },
    "params": [ "sigma", "rho", "beta" ],
    "diffusion": { "x": 0.2, "y": 0.2, "z": 0.2 },
    "spatial_period": 10.0,
    "rest_state": [ 38.56358947040279, 96.87384393148801, 238.99982076052052 ],
    "parameter_sets": {
        "default": { "sigma": 10.0, "rho": 240.0, "beta": 2.6666666666666665 }
    }
})JSON";
            TWIST_TEST_CHECK(write_text_file(tmp_spec, json_src));

            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("printf 'y\\n' | {} build {} 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} initialize {} --time-ode 0.45 --time-pde 2.0 --steady-tol 1e-4 -c --max-steps 500 --min-nodes 30 < /dev/null 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} continuation {} --parameter-set default --solve-init -f -p rho --ds 1.0 --dsmin 1e-4 --dsmax 2.0 --parmin 238 --parmax 272 -t {} --solve-min-nodes 20 --solve-geps 1e-11 < /dev/null 2>&1", ctx.twistBin(), tmp_spec, tag)) == 0);
            TWIST_TEST_CHECK(std::filesystem::exists(h5_path));

            {
                H5::H5File h5(h5_path, H5F_ACC_RDONLY);
                const size_t nsol = (size_t)get_number_of_solutions(h5);
                TWIST_TEST_CHECK(nsol >= 10);
                for (size_t k = 0; k < nsol; k++) {
                    TWIST::Collocator col(h5, (int)k);
                    const SpatialFloquetPDInfo pd_k = evaluate_spatial_floquet_pd(col);
                    TWIST_TEST_CHECK(pd_k.valid);
                    TWIST_TEST_CHECK(pd_k.trivial_log_err < 1e-4);
                }
            }

            const std::vector<StandardBifurcationBracket> pd = detect_all_period_doubling_inplace(h5_path, true);
            const std::vector<StandardBifurcationBracket> bp = detect_all_branch_points_inplace(h5_path, true);

            TWIST_TEST_CHECK(pd.size() == 1);
            TWIST_TEST_CHECK(bp.empty());
            TWIST_TEST_CHECK(pd[0].type == TWIST::SolutionTypes::periodDoubling);
            TWIST_TEST_CHECK(pd[0].index_left >= 0);
            TWIST_TEST_CHECK(pd[0].index_right == pd[0].index_left + 1);
            TWIST_TEST_CHECK(pd[0].param_left > 255.0 && pd[0].param_right < 261.0);
            TWIST_TEST_CHECK(std::abs(pd[0].speed_left) > 1.0);
            const bool crosses_minus_one = ((pd[0].metric_left < -1.0 && pd[0].metric_right > -1.0) || (pd[0].metric_left > -1.0 && pd[0].metric_right < -1.0));
            TWIST_TEST_CHECK(crosses_minus_one);

            {
                H5::H5File h5(h5_path, H5F_ACC_RDONLY);
                const TWIST::BranchInfo br = TWIST::resolve_branch(h5, std::nullopt);
                H5::Group sg = TWIST::open_solutions_group(h5, br).openGroup(fmt::format("{}", pd[0].tag_index));
                uint64_t st = 0;
                if (sg.attrExists("solution_type_id")) {
                    read_attr<uint64_t>(sg, "solution_type_id", st);
                }
                else {
                    deserialize(sg, "stype", st);
                }
                TWIST_TEST_CHECK(st == (uint64_t)TWIST::SolutionTypes::periodDoubling);
            }
        }

        void test_saddle_node_negative_control(TestContext &ctx)
        {
            const std::string tmp_spec = (ctx.tempRoot() / "__twist_test_fhn_sn.json").string();
            const std::string tag = "__test_sn_neg";
            const std::string h5_full = fmt::format(".cache/continuation_data/__twist_test_fhn_sn-default-sps-{}.h5", tag);
            const std::string h5_fold_window = (ctx.tempRoot() / "__twist_test_fhn_sn_window.h5").string();
            const std::string lib_path = fmt::format(".cache/models/lib/__twist_test_fhn_sn{}", TWIST_LIB_EXT);
            std::error_code ec;
            std::filesystem::remove(lib_path, ec);

            ctx.trackPath(tmp_spec);
            ctx.trackPath(h5_full);
            ctx.trackPath(h5_fold_window);
            ctx.trackPath(".cache/models/src/__twist_test_fhn_sn.cpp");
            ctx.trackPath(lib_path);
            ctx.trackPath(".cache/models/init_data/__twist_test_fhn_sn-default.h5");

            const std::string json_src = R"JSON({
    "name": "__twist_test_fhn_sn",
    "system": { "v": "f(v) - w", "w": "eps * (v - gamma * w)" },
    "params": [ "alpha", "gamma", "eps" ],
    "aux": { "f(v)": "v * (v - alpha) * (1 - v)" },
    "diffusion": { "v": 1.0 },
    "spatial_period": 200.0,
    "rest_state": [ 0, 0 ],
    "parameter_sets": { "default": { "alpha": 0.25, "gamma": 5.0, "eps": 0.003 } }
})JSON";
            TWIST_TEST_CHECK(write_text_file(tmp_spec, json_src));

            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("printf 'y\\n' | {} build {} 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} initialize {} --time-ode 500 --time-pde 4000 < /dev/null 2>&1", ctx.twistBin(), tmp_spec)) == 0);
            TWIST_TEST_CHECK(run_cmd_checked(fmt::format("{} continuation {} --solve-min-nodes 20 -b -p sps --parmin 0 --parmax 1 --ds 0.05 --dsmax 0.1 --dsmin 1e-6 -t {} < /dev/null 2>&1", ctx.twistBin(), tmp_spec, tag)) == 0);
            TWIST_TEST_CHECK(std::filesystem::exists(h5_full));

            int fold_idx = -1;
            {
                H5::H5File h5(h5_full, H5F_ACC_RDONLY);
                const size_t nsol = (size_t)get_number_of_solutions(h5);
                double prev_p = 1e30;
                for (size_t k = 0; k < nsol; k++) {
                    TWIST::Collocator col(h5, (int)k);
                    const double p = col.getContinuationParameterValue();
                    if (k > 0 && p > prev_p) {
                        fold_idx = (int)(k - 1);
                        break;
                    }
                    prev_p = p;
                }
                TWIST_TEST_CHECK(fold_idx > 2);
                const size_t start_idx = (fold_idx > 8) ? (size_t)(fold_idx - 8) : 0;
                const size_t end_idx = std::min(nsol, (size_t)(fold_idx + 5));

                H5::H5File h5_dst(h5_fold_window, H5F_ACC_TRUNC);
                const TWIST::BranchInfo br = TWIST::resolve_branch(h5, std::nullopt);
                if (TWIST::detect_archive_format(h5) == TWIST::ArchiveFormat::multi_branch_v2) {
                    const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5);
                    H5::Group dst_root = h5_dst.openGroup("/");
                    write_attr<int>(dst_root, "format_version", (int)TWIST::ArchiveFormat::multi_branch_v2);
                    write_attr_str(dst_root, "schema", "twist_branches_v2");
                    H5Ocopy(h5.getId(), "meta_data", h5_dst.getId(), "meta_data", H5P_DEFAULT, H5P_DEFAULT);
                    H5Ocopy(h5.getId(), "model", h5_dst.getId(), "model", H5P_DEFAULT, H5P_DEFAULT);
                    H5::Group dst_branches = h5_dst.createGroup("branches");
                    H5::Group dst_br = dst_branches.createGroup(br.name);
                    write_attr_str(dst_br, "branch_type", TWIST::branch_type_name(br.type));
                    write_attr<int>(dst_br, "branch_type_id", (int)br.type);
                    write_attr<size_t>(dst_br, "nstages", br.nstages);
                    write_attr<int>(dst_br, "standing_wave", br.standing_wave ? 1 : 0);
                    write_attr_str(dst_br, "parent_branch", br.parent_branch);
                    write_attr<int>(dst_br, "parent_index", br.parent_index);
                    H5Ocopy(h5.getId(), (br.group_path + "/discretization").c_str(), dst_br.getId(), "discretization", H5P_DEFAULT, H5P_DEFAULT);
                    H5::Group dst_sols = dst_br.createGroup("solutions");
                    H5::Group src_sols = TWIST::open_solutions_group(h5, br);
                    for (size_t k = start_idx, out_k = 0; k < end_idx; k++, out_k++) {
                        const std::string src_g = fmt::format("{}", k);
                        const std::string dst_g = fmt::format("{}", out_k);
                        H5Ocopy(src_sols.getId(), src_g.c_str(), dst_sols.getId(), dst_g.c_str(), H5P_DEFAULT, H5P_DEFAULT);
                    }
                    TWIST::rebuild_branch_summary(dst_br, ainfo.continuation_param_idx, ainfo.np);
                }
                else {
                    H5Ocopy(h5.getId(), "meta_data", h5_dst.getId(), "meta_data", H5P_DEFAULT, H5P_DEFAULT);
                    if (h5.nameExists("basic_info")) {
                        H5Ocopy(h5.getId(), "basic_info", h5_dst.getId(), "basic_info", H5P_DEFAULT, H5P_DEFAULT);
                    }
                    for (size_t k = start_idx, out_k = 0; k < end_idx; k++, out_k++) {
                        const std::string src_g = fmt::format("{}", k);
                        const std::string dst_g = fmt::format("{}", out_k);
                        H5Ocopy(h5.getId(), src_g.c_str(), h5_dst.getId(), dst_g.c_str(), H5P_DEFAULT, H5P_DEFAULT);
                    }
                }
            }

            const std::vector<StandardBifurcationBracket> bp_full = detect_all_branch_points_inplace(h5_full, false);
            TWIST_TEST_CHECK(bp_full.empty());

            {
                H5::H5File h5_w(h5_fold_window, H5F_ACC_RDWR);
                TWIST::Collocator col_cache(h5_w, 0);
                h5_w.close();
                locate_all_saddle_nodes_inplace(h5_fold_window, col_cache);
            }
            const std::vector<StandardBifurcationBracket> bp_win = detect_all_branch_points_inplace(h5_fold_window, true);
            const std::vector<StandardBifurcationBracket> pd_win = detect_all_period_doubling_inplace(h5_fold_window, true);
            TWIST_TEST_CHECK(bp_win.empty());
            TWIST_TEST_CHECK(pd_win.empty());
        }

        void write_minimal_hopf_branch_group(H5::Group &root, const int source_index)
        {
            {
                H5::Group meta = root.createGroup("meta_data");
                const std::string cmd = "twist hopf example_models/fhn.json --index 0 -t test";
                const std::string dir = std::filesystem::current_path().string();
                serialize<int>(meta, "file_type", (int)TWIST::FileType::hopf_continuation);
                serialize<char, 1>(meta, "cmdline", cmd.c_str(), { cmd.size() });
                serialize<char, 1>(meta, "directory", dir.c_str(), { dir.size() });
                if (source_index >= 0) {
                    serialize<int>(meta, "source_index", source_index);
                }
            }
            {
                H5::Group basic = root.createGroup("basic_info");
                const std::string name = "fhn";
                const size_t node = 2;
                const size_t np = 5;
                const size_t nstages = 3;
                const size_t ncol_time = 2;
                const double half_L = 100.0;
                const int pmask[2] = { 0, 1 };
                serialize<char, 1>(basic, "name", name.c_str(), { name.size() });
                serialize<size_t>(basic, "node", node);
                serialize<size_t>(basic, "np", np);
                serialize<size_t>(basic, "nstages", nstages);
                serialize<size_t>(basic, "ncol_time", ncol_time);
                serialize<double>(basic, "spatial_period", half_L);
                serialize<int, 1>(basic, "pmask", pmask, { 2 });
            }
            for (int k = 0; k < 2; k++) {
                H5::Group sg = root.createGroup(fmt::format("{}", k));
                const uint64_t st = (k == 0) ? (uint64_t)TWIST::SolutionTypes::torusPoint : (uint64_t)TWIST::SolutionTypes::periodDoubling;
                const double p[5] = { 0.28 + 0.01 * k, 0.25 + 0.02 * k, 5.0, 0.003, 1.0 };
                serialize<uint64_t>(sg, "stype", st);
                serialize<double, 1>(sg, "p", p, { 5 });
                serialize<double>(sg, "T", 12.5 + 0.3 * k);
                serialize<double>(sg, "amplitude", 0.05 * (k + 1));
                serialize<double>(sg, "norm_l2", 1.2 + 0.1 * k);
                serialize<size_t>(sg, "nt", 16);
                serialize<size_t>(sg, "spatial_nodes", 20);

                H5::Group fl = sg.createGroup("floquet");
                const double mu_r[3] = { 1.0, -0.5 * (k + 1), 0.25 };
                const double mu_i[3] = { 0.0, 0.0, 0.0 };
                const int n_unstable = 0;
                const double trivial_err = 1e-12;
                const int trivial_idx[2] = { 0, -1 };
                serialize<double, 1>(fl, "mu_real", mu_r, { 3 });
                serialize<double, 1>(fl, "mu_imag", mu_i, { 3 });
                serialize<int>(fl, "n_unstable", n_unstable);
                serialize<double>(fl, "trivial_err", trivial_err);
                serialize<int, 1>(fl, "trivial_idx", trivial_idx, { 2 });
            }
        }

        void test_info_hopf_cli(TestContext &ctx)
        {
            const std::string standalone_h5 = (ctx.tempRoot() / "__twist_test_hopf_standalone.h5").string();
            const std::string embedded_h5 = (ctx.tempRoot() / "__twist_test_hopf_embedded.h5").string();
            ctx.trackPath(standalone_h5);
            ctx.trackPath(embedded_h5);

            {
                H5::H5File f(standalone_h5, H5F_ACC_TRUNC);
                H5::Group root = f.openGroup("/");
                write_minimal_hopf_branch_group(root, 42);
            }
            {
                H5::H5File f(embedded_h5, H5F_ACC_TRUNC);
                {
                    H5::Group meta = f.createGroup("meta_data");
                    const std::string cmd = "twist continuation example_models/fhn.json -p sps -b";
                    const std::string dir = std::filesystem::current_path().string();
                    serialize<int>(meta, "file_type", (int)TWIST::FileType::continuation);
                    serialize<char, 1>(meta, "cmdline", cmd.c_str(), { cmd.size() });
                    serialize<char, 1>(meta, "directory", dir.c_str(), { dir.size() });
                }
                {
                    H5::Group hb = f.createGroup("hopf_branches");
                    H5::Group br = hb.createGroup("from_42");
                    write_minimal_hopf_branch_group(br, 42);
                }
            }

            std::string out;
            TWIST_TEST_CHECK(run_command_capture(fmt::format("{} info {} -l -m -p -w --floquet 2>&1", ctx.twistBin(), standalone_h5), out) == 0);
            TWIST_TEST_CHECK(out.find("modulating") != std::string::npos);
            TWIST_TEST_CHECK(out.find("hopf_continuation") != std::string::npos);
            TWIST_TEST_CHECK(out.find("floquet") != std::string::npos);
            TWIST_TEST_CHECK(out.find("alpha") != std::string::npos);
            TWIST_TEST_CHECK(out.find("periodDoubling") != std::string::npos);

            TWIST_TEST_CHECK(run_command_capture(fmt::format("{} info {} -l -m 2>&1", ctx.twistBin(), embedded_h5), out) == 0);
            TWIST_TEST_CHECK(out.find("modulating") != std::string::npos);
            TWIST_TEST_CHECK(out.find("from_42") != std::string::npos);

            TWIST_TEST_CHECK(run_command_capture(fmt::format("{} info {} -b 42 -l -m -p T -p amplitude -w --floquet -i 0:2 2>&1", ctx.twistBin(), embedded_h5), out) == 0);
            TWIST_TEST_CHECK(out.find("from_42") != std::string::npos);
            TWIST_TEST_CHECK(out.find("amplitude") != std::string::npos);
            TWIST_TEST_CHECK(out.find("floquet") != std::string::npos);

            TWIST_TEST_CHECK(run_command_capture(fmt::format("{} info {} -b all -l -p -i 1 2>&1", ctx.twistBin(), embedded_h5), out) == 0);
            TWIST_TEST_CHECK(out.find("from_42") != std::string::npos);
        }
    } // namespace

    TestSuite make_bp_pd_suite()
    {
        return TestSuite{
            "bp_pd",
            "Branch-point and period-doubling detection, saddle-node negative control, and twist info Hopf CLI",
            {
            { "diffusive_lorenz_branch_point", test_diffusive_lorenz_branch_point, true },
            { "diffusive_lorenz_period_doubling", test_diffusive_lorenz_period_doubling, true },
            { "saddle_node_negative_control", test_saddle_node_negative_control, true },
            { "info_hopf_cli", test_info_hopf_cli, true },
            },
        };
    }
} // namespace TWIST::Tests
