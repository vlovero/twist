#include "H5Cpp.h"
#include "collocator.h"
#include "h5_archive.h"
#include "serialize.h"
#include "shared.h"
#include "suites.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        // Simple 2D analytic ODE for testing Collocator serialization/reload without external .so:
        // u_xx - c * u_x + mu * u - u^3 = 0 => y0' = y1, y1' = c * y1 - mu * y0 + y0^3
        // with p = [c, mu, sps]
        void toy_func(const double *y, const double *p, double *out)
        {
            const double c = p[0];
            const double mu = p[1];
            const double sps = p[2];
            out[0] = sps * y[1];
            out[1] = sps * (c * y[1] - mu * y[0] + y[0] * y[0] * y[0]);
        }

        void toy_fjac(const double *y, const double *p, double *out)
        {
            const double c = p[0];
            const double mu = p[1];
            const double sps = p[2];
            out[0] = 0.0;
            out[1] = sps;
            out[2] = sps * (-mu + 3.0 * y[0] * y[0]);
            out[3] = sps * c;
        }

        void toy_pjac(const double *y, const double *p, const int *pmask, const int nparam, double *out)
        {
            const double sps = p[2];
            for (int k = 0; k < nparam; k++) {
                const int par = pmask[k];
                if (par == 0) {
                    out[0 * nparam + k] = 0.0;
                    out[1 * nparam + k] = sps * y[1];
                }
                else if (par == 1) {
                    out[0 * nparam + k] = 0.0;
                    out[1 * nparam + k] = -sps * y[0];
                }
                else {
                    out[0 * nparam + k] = y[1];
                    out[1 * nparam + k] = p[0] * y[1] - p[1] * y[0] + y[0] * y[0] * y[0];
                }
            }
        }

        TWIST::Collocator make_toy_collocator(const size_t ncol, const size_t nnodes, const double c, const double mu)
        {
            const double L = 12.0;
            std::vector<double> t(nnodes);
            std::vector<double> y0(nnodes * 2);
            for (size_t k = 0; k < nnodes; k++) {
                t[k] = (double)k / (double)(nnodes - 1);
                const double th = 2.0 * M_PI * t[k];
                y0[k * 2 + 0] = std::cos(th);
                y0[k * 2 + 1] = -(2.0 * M_PI / L) * std::sin(th);
            }
            double p[3] = { c, mu, 1.0 };
            diffusion_t diff = { { 0, 1.0 } };
            TWIST::Collocator col(ncol, toy_func, toy_fjac, toy_pjac, 2, nnodes, t.data(), y0.data(), 3, p, diff, 0.5 * L);
            col.setContinuationParameter(1);
            TWIST::ModelMetadata meta;
            meta.name = "toy_model";
            meta.parameter_set = "default";
            meta.continuation_parameter = "mu";
            meta.ode_state_names = { "u" };
            meta.state_names = { "u", "du" };
            meta.ode_state_indices = { 0 };
            meta.param_names = { "c", "mu", "sps" };
            meta.transforms = { { 0, 1.5, 2.0 } };
            col.setModelMetadata(meta);
            return col;
        }

        void test_v2_serialize_and_schema(TestContext &ctx)
        {
            const std::string tmp_dir = ctx.makeTempSubdir("h5_v2_schema").string();
            TWIST::Collocator col = make_toy_collocator(4, 15, 0.35, 1.2);
            col.serialize("toy_model", "default", "mu", "v2test", tmp_dir, TWIST::SolutionTypes::regular);
            col.setWaveSpeed(0.42);
            col.setContinuationParameterValue(1.35);
            col.serialize("toy_model", "default", "mu", "v2test", tmp_dir, TWIST::SolutionTypes::torusPoint);

            const std::string h5_path = tmp_dir + "/toy_model-default-mu-v2test.h5";
            TWIST_TEST_EXPECT(ctx, std::filesystem::exists(h5_path), "v2 HDF5 file created");

            H5::H5File h5(h5_path, H5F_ACC_RDONLY);
            TWIST_TEST_EXPECT(ctx, TWIST::detect_archive_format(h5) == TWIST::ArchiveFormat::multi_branch_v2, "detect_archive_format returns multi_branch_v2");

            const TWIST::ArchiveInfo ainfo = TWIST::read_archive_info(h5);
            TWIST_TEST_EXPECT(ctx, ainfo.model_name == "toy_model", "ArchiveInfo model_name matches");
            TWIST_TEST_EXPECT(ctx, ainfo.history.size() == 1, "Initial v2 archive has 1 history entry");
            TWIST_TEST_EXPECT(ctx, !ainfo.history.empty() && !ainfo.history[0].timestamp.empty(), "Initial history entry has UTC timestamp");
            TWIST_TEST_EXPECT(ctx, ainfo.parameter_set == "default", "ArchiveInfo parameter_set matches");
            TWIST_TEST_EXPECT(ctx, ainfo.continuation_parameter == "mu", "ArchiveInfo continuation_parameter matches");
            TWIST_TEST_EXPECT(ctx, ainfo.node == 2 && ainfo.np == 3, "ArchiveInfo node/np match");
            TWIST_TEST_EXPECT(ctx, ainfo.state_names.size() == 2 && ainfo.state_names[0] == "u" && ainfo.state_names[1] == "du", "ArchiveInfo state_names persisted");
            TWIST_TEST_EXPECT(ctx, ainfo.param_names.size() == 3 && ainfo.param_names[1] == "mu", "ArchiveInfo param_names persisted");
            TWIST_TEST_EXPECT(ctx, ainfo.transforms.size() == 1 && std::abs(ainfo.transforms[0].shift - 1.5) < 1e-12 && std::abs(ainfo.transforms[0].scale - 2.0) < 1e-12, "ArchiveInfo transforms persisted");

            const auto branches = TWIST::list_branches(h5);
            TWIST_TEST_CHECK_MSG(branches.size() == 1, "Single branch listed");
            TWIST_TEST_EXPECT(ctx, branches[0].name == "branch_0", "Default branch named branch_0");
            TWIST_TEST_EXPECT(ctx, branches[0].nsolutions == 2, "Branch reports 2 solutions");
            TWIST_TEST_EXPECT(ctx, branches[0].type == TWIST::BranchType::periodic, "Branch type is periodic");

            // Verify external-UX datasets: summary/, x, 2D u, solver/
            H5::Group bg = TWIST::open_branch_group(h5, branches[0]);
            TWIST_TEST_EXPECT(ctx, bg.nameExists("summary/parameter") && bg.nameExists("summary/wave_speed") && bg.nameExists("summary/solution_type") && bg.nameExists("summary/p"), "summary datasets exist");
            {
                H5::Group sum = bg.openGroup("summary");
                double *pvals = nullptr;
                double *cvals = nullptr;
                int *stypes = nullptr;
                size_t npv = 0, ncv = 0, nsv = 0;
                deserialize(sum, "parameter", pvals, npv);
                deserialize(sum, "wave_speed", cvals, ncv);
                deserialize(sum, "solution_type", stypes, nsv);
                TWIST_TEST_EXPECT(ctx, npv == 2 && ncv == 2 && nsv == 2, "summary arrays have length 2");
                TWIST_TEST_EXPECT(ctx, std::abs(pvals[0] - 1.2) < 1e-12 && std::abs(pvals[1] - 1.35) < 1e-12, "summary/parameter values match");
                TWIST_TEST_EXPECT(ctx, std::abs(cvals[0] - 0.35) < 1e-12 && std::abs(cvals[1] - 0.42) < 1e-12, "summary/wave_speed values match");
                TWIST_TEST_EXPECT(ctx, stypes[0] == (int)TWIST::SolutionTypes::regular && stypes[1] == (int)TWIST::SolutionTypes::torusPoint, "summary/solution_type values match");
                free(pvals);
                free(cvals);
                free(stypes);
            }

            H5::Group sol0 = TWIST::open_solutions_group(h5, branches[0]).openGroup("0");
            TWIST_TEST_EXPECT(ctx, sol0.nameExists("x") && sol0.nameExists("u") && sol0.nameExists("p") && sol0.nameExists("solver/t"), "solution group contains x, u, p, and solver/t");
            {
                H5::DataSet uds = sol0.openDataSet("u");
                H5::DataSpace dsp = uds.getSpace();
                hsize_t dims[2] = { 0, 0 };
                TWIST_TEST_EXPECT(ctx, dsp.getSimpleExtentNdims() == 2, "u dataset is 2D [npts, node]");
                dsp.getSimpleExtentDims(dims);
                const size_t expected_npts = (15 - 1) * (4 + 1) + 1;
                TWIST_TEST_EXPECT(ctx, dims[0] == expected_npts && dims[1] == 2, "u dataset dimensions match [npts, node]");
            }
        }

        void test_compatibility_and_merge(TestContext &ctx)
        {
            const std::string tmp_dir = ctx.makeTempSubdir("h5_compat_merge").string();
            const std::string path_a = tmp_dir + "/toy_model-default-mu-branchA.h5";
            const std::string path_b = tmp_dir + "/toy_model-default-mu-branchB.h5";
            const std::string path_bad_param = tmp_dir + "/toy_model-default-sps-badparam.h5";

            {
                TWIST::Collocator ca = make_toy_collocator(4, 15, 0.35, 1.2);
                ca.serialize("toy_model", "default", "mu", "branchA", tmp_dir);
                ca.setContinuationParameterValue(1.4);
                ca.serialize("toy_model", "default", "mu", "branchA", tmp_dir);
            }
            {
                TWIST::Collocator cb = make_toy_collocator(6, 21, -0.25, 1.1);
                cb.serialize("toy_model", "default", "mu", "branchB", tmp_dir);
            }
            {
                TWIST::Collocator cbad = make_toy_collocator(4, 15, 0.35, 1.2);
                cbad.setContinuationParameter(2); // sps instead of mu
                TWIST::ModelMetadata meta;
                meta.name = "toy_model";
                meta.parameter_set = "default";
                meta.continuation_parameter = "sps";
                meta.param_names = { "c", "mu", "sps" };
                cbad.setModelMetadata(meta);
                cbad.serialize("toy_model", "default", "sps", "badparam", tmp_dir);
            }

            H5::H5File fa(path_a, H5F_ACC_RDWR);
            H5::H5File fb(path_b, H5F_ACC_RDONLY);
            H5::H5File fbad(path_bad_param, H5F_ACC_RDONLY);

            const TWIST::ArchiveInfo ia = TWIST::read_archive_info(fa);
            const TWIST::ArchiveInfo ib = TWIST::read_archive_info(fb);
            const TWIST::ArchiveInfo ibad = TWIST::read_archive_info(fbad);

            bool compat_ok = true;
            try {
                TWIST::verify_model_and_param_compatibility(ia, ib, false);
            }
            catch (const std::exception &) {
                compat_ok = false;
            }
            TWIST_TEST_EXPECT(ctx, compat_ok, "verify_model_and_param_compatibility accepts matching model+param with different ncol");

            bool caught_param_mismatch = false;
            try {
                TWIST::verify_model_and_param_compatibility(ia, ibad, false);
            }
            catch (const std::exception &) {
                caught_param_mismatch = true;
            }
            TWIST_TEST_EXPECT(ctx, caught_param_mismatch, "verify_model_and_param_compatibility rejects mismatched continuation parameter");

            TWIST::ArchiveInfo imod = ib;
            imod.model_name = "other_model";
            bool caught_model_mismatch = false;
            try {
                TWIST::verify_model_and_param_compatibility(ia, imod, false);
            }
            catch (const std::exception &) {
                caught_model_mismatch = true;
            }
            TWIST_TEST_EXPECT(ctx, caught_model_mismatch, "verify_model_and_param_compatibility rejects mismatched model name");

            TWIST::ArchiveInfo idiff = ib;
            idiff.diffusion = { { 0, 2.5 } };
            bool caught_diff_mismatch = false;
            try {
                TWIST::verify_model_and_param_compatibility(ia, idiff, false);
            }
            catch (const std::exception &) {
                caught_diff_mismatch = true;
            }
            TWIST_TEST_EXPECT(ctx, caught_diff_mismatch, "verify_model_and_param_compatibility rejects mismatched diffusion");

            const TWIST::BranchInfo br_b = TWIST::resolve_branch(fb, std::nullopt);
            const std::string dst_name = TWIST::allocate_unique_branch_name(fa, "branch_0", br_b.type);
            TWIST_TEST_EXPECT(ctx, dst_name != "branch_0", "allocate_unique_branch_name avoids collision with branch_0");
            TWIST::copy_branch_to_v2(fb, br_b, fa, dst_name);

            const auto merged_branches = TWIST::list_branches(fa);
            TWIST_TEST_CHECK_MSG(merged_branches.size() == 2, "Merged archive has 2 branches");
            TWIST_TEST_EXPECT(ctx, merged_branches[0].nstages == 4 && merged_branches[1].nstages == 6, "Merged branches preserve distinct nstages");

            bool caught_ambig = false;
            try {
                (void)TWIST::resolve_branch(fa, std::nullopt);
            }
            catch (const std::exception &) {
                caught_ambig = true;
            }
            TWIST_TEST_EXPECT(ctx, caught_ambig, "resolve_branch throws on ambiguous multi-branch archive when no branch specified");

            const TWIST::BranchInfo r1 = TWIST::resolve_branch(fa, dst_name);
            TWIST_TEST_EXPECT(ctx, r1.name == dst_name && r1.nsolutions == 1, "Explicit resolve_branch selects target branch");

            {
                H5::Group bg = TWIST::open_branch_group(fa, r1);
                write_attr_str(bg, "parent_branch", "branch_0");
                write_attr<int>(bg, "parent_index", 1);
            }
            TWIST::update_child_parent_indices(fa, "branch_0", 1);
            const TWIST::BranchInfo r1_after = TWIST::resolve_branch(fa, dst_name);
            TWIST_TEST_EXPECT(ctx, r1_after.parent_index == 2, "update_child_parent_indices incremented child parent_index from 1 to 2");

            TWIST::append_v2_history(fa, "twist postprocess toy.h5 -s", "/tmp/other_dir", "2026-12-12T22:00:00Z");
            const TWIST::ArchiveInfo ia_after = TWIST::read_archive_info(fa);
            TWIST_TEST_CHECK_MSG(ia_after.history.size() == 2, "append_v2_history appended second entry");
            TWIST_TEST_EXPECT(ctx, ia_after.history[1].cmdline == "twist postprocess toy.h5 -s", "History entry 2 cmdline matches");
            TWIST_TEST_EXPECT(ctx, ia_after.history[1].directory == "/tmp/other_dir", "History entry 2 directory matches");
            TWIST_TEST_EXPECT(ctx, ia_after.history[1].timestamp == "2026-12-12T22:00:00Z", "History entry 2 timestamp matches");
        }

        void test_v1_upgrade_with_hopf_branches(TestContext &ctx)
        {
            const std::string tmp_dir = ctx.makeTempSubdir("h5_v1_upgrade").string();
            const std::string v1_path = tmp_dir + "/legacy_v1_upgrade.h5";
            {
                H5::H5File f(v1_path, H5F_ACC_TRUNC);
                {
                    H5::Group meta = f.createGroup("meta_data");
                    const std::string cmd = "twist continuation toy.json -p mu -f";
                    const std::string dir = tmp_dir;
                    serialize<int>(meta, "file_type", (int)TWIST::FileType::continuation);
                    serialize<char, 1>(meta, "cmdline", cmd.c_str(), { cmd.size() });
                    serialize<char, 1>(meta, "directory", dir.c_str(), { dir.size() });
                }
                {
                    H5::Group basic = f.createGroup("basic_info");
                    const std::string name = "toy_legacy";
                    const size_t node = 2, np = 3, nstages = 2;
                    const int pmask[2] = { 0, 1 };
                    const int diff_idx[1] = { 0 };
                    const double diff_val[1] = { 1.0 };
                    const double P[4] = { 1.0, 0.0, 0.0, 1.0 };
                    serialize<char, 1>(basic, "name", name.c_str(), { name.size() });
                    serialize<size_t>(basic, "node", node);
                    serialize<size_t>(basic, "np", np);
                    serialize<size_t>(basic, "nstages", nstages);
                    serialize<double>(basic, "spatial_period", 6.0);
                    serialize<int, 1>(basic, "pmask", pmask, { 2 });
                    serialize<int, 1>(basic, "diffusion_index", diff_idx, { 1 });
                    serialize<double, 1>(basic, "diffusion_val", diff_val, { 1 });
                    serialize<double, 2>(basic, "P", P, { 2, 2 });
                }
                for (int k = 0; k < 2; k++) {
                    H5::Group sg = f.createGroup(fmt::format("{}", k));
                    const size_t nnodes = 3;
                    const size_t npts = (nnodes - 1) * (2 + 1) + 1;
                    const double t[3] = { 0.0, 0.5, 1.0 };
                    const double h[2] = { 0.5, 0.5 };
                    const double p[3] = { 0.3 + 0.1 * k, 1.0 + 0.2 * k, 1.0 };
                    std::vector<double> state(npts * 2 + 2, 0.25 * (k + 1));
                    serialize<size_t>(sg, "nnodes", nnodes);
                    serialize<uint64_t>(sg, "stype", (uint64_t)((k == 1) ? TWIST::SolutionTypes::torusPoint : TWIST::SolutionTypes::regular));
                    serialize<double, 1>(sg, "t", t, { nnodes });
                    serialize<double, 1>(sg, "h", h, { nnodes - 1 });
                    serialize<double, 1>(sg, "p", p, { 3 });
                    serialize<double, 1>(sg, "state_curr", state.data(), { state.size() });
                    serialize<double, 1>(sg, "state_prev", state.data(), { state.size() });
                    serialize<double, 1>(sg, "state_next", state.data(), { state.size() });
                    serialize<double, 1>(sg, "nullspacev", state.data(), { state.size() });
                    serialize<double, 1>(sg, "ypold", state.data(), { state.size() });
                }
                {
                    H5::Group hb = f.createGroup("hopf_branches");
                    H5::Group br = hb.createGroup("from_1");
                    H5::Group bm = br.createGroup("meta_data");
                    serialize<int>(bm, "file_type", (int)TWIST::FileType::hopf_continuation);
                    serialize<int>(bm, "source_index", 1);
                    H5::Group bb = br.createGroup("basic_info");
                    const std::string name = "toy_legacy";
                    const int pmask[2] = { 0, 1 };
                    serialize<char, 1>(bb, "name", name.c_str(), { name.size() });
                    serialize<size_t>(bb, "node", (size_t)2);
                    serialize<size_t>(bb, "np", (size_t)3);
                    serialize<size_t>(bb, "nstages", (size_t)2);
                    serialize<size_t>(bb, "ncol_time", (size_t)2);
                    serialize<double>(bb, "spatial_period", 6.0);
                    serialize<int, 1>(bb, "pmask", pmask, { 2 });

                    H5::Group sg = br.createGroup("0");
                    const double p[3] = { 0.4, 1.25, 1.0 };
                    serialize<uint64_t>(sg, "stype", (uint64_t)TWIST::SolutionTypes::regular);
                    serialize<double, 1>(sg, "p", p, { 3 });
                    serialize<double>(sg, "T", 10.5);
                    serialize<double>(sg, "amplitude", 0.08);
                    serialize<double>(sg, "norm_l2", 1.1);
                    serialize<size_t>(sg, "nt", (size_t)12);
                    serialize<size_t>(sg, "spatial_nodes", (size_t)3);
                }
            }

            {
                H5::H5File f(v1_path, H5F_ACC_RDONLY);
                TWIST_TEST_EXPECT(ctx, TWIST::detect_archive_format(f) == TWIST::ArchiveFormat::legacy_v1, "Pre-upgrade file detected as legacy_v1");
                const auto brs = TWIST::list_branches(f);
                TWIST_TEST_EXPECT(ctx, brs.size() == 2, "Pre-upgrade list_branches finds root + hopf branch");
            }

            TWIST::upgrade_v1_to_v2(v1_path, true);

            {
                H5::H5File f(v1_path, H5F_ACC_RDONLY);
                TWIST_TEST_EXPECT(ctx, TWIST::detect_archive_format(f) == TWIST::ArchiveFormat::multi_branch_v2, "Post-upgrade file detected as multi_branch_v2");
                const TWIST::ArchiveInfo up_info = TWIST::read_archive_info(f);
                TWIST_TEST_CHECK_MSG(up_info.history.size() == 2, "Upgraded v1 file has 2 history entries (original + upgrade)");
                TWIST_TEST_EXPECT(ctx, up_info.history[0].cmdline == "twist continuation toy.json -p mu -f", "Upgraded history[0] preserves legacy v1 cmdline");
                TWIST_TEST_EXPECT(ctx, up_info.history[0].timestamp.empty() && !up_info.history[1].timestamp.empty(), "Upgraded history[0] has empty timestamp, history[1] has UTC timestamp");
                const auto brs = TWIST::list_branches(f);
                TWIST_TEST_EXPECT(ctx, brs.size() == 2, "Post-upgrade archive has 2 branches");
                bool found_root = false;
                bool found_hopf = false;
                for (const auto &br : brs) {
                    if (br.type == TWIST::BranchType::periodic) {
                        found_root = (br.nsolutions == 2);
                        H5::Group sol0 = TWIST::open_solutions_group(f, br).openGroup("0");
                        TWIST_TEST_EXPECT(ctx, sol0.nameExists("x") && sol0.nameExists("u"), "Upgraded steady branch has x and 2D u");
                    }
                    else if (br.type == TWIST::BranchType::modulating) {
                        found_hopf = (br.nsolutions == 1 && br.parent_branch == "branch_0" && br.parent_index == 1);
                    }
                }
                TWIST_TEST_EXPECT(ctx, found_root, "Upgraded root periodic branch preserved with 2 solutions");
                TWIST_TEST_EXPECT(ctx, found_hopf, "Upgraded Hopf branch preserved with parent_branch=branch_0 and parent_index=1");
            }
        }

        void test_filtered_shifted_spectrum(TestContext &ctx)
        {
            const double ar[5] = { 1e-8, 0.25, -0.5, 1.0, -0.1 };
            const double ai[5] = { 0.0, 0.4, 0.0, 0.0, 0.2 };
            const double bt[5] = { 1.0, 1.0, 1.0, 0.0, 1.0 }; // index 3 is infinite (beta == 0)
            std::vector<double> lr, li;
            int n_unstable = -1;
            double min_abs = -1.0;
            TWIST::compute_filtered_shifted_spectrum(ar, ai, bt, 5, lr, li, n_unstable, min_abs);
            TWIST_TEST_EXPECT(ctx, lr.size() == 4 && li.size() == 4, "Infinite eigenvalue filtered out (5 -> 4)");
            TWIST_TEST_EXPECT(ctx, std::abs(min_abs - 1e-8) < 1e-15, "min_abs_lambda matches smallest eigenvalue");
            TWIST_TEST_EXPECT(ctx, n_unstable == 1, "Unstable count equals 1 (0.25 + 0.4i)");
            TWIST_TEST_EXPECT(ctx, std::abs(lr[0]) < 1e-15 && std::abs(li[0]) < 1e-15, "Smallest eigenvalue shifted to exact 0");
        }
    } // namespace

    TestSuite make_h5_branches_suite()
    {
        return TestSuite{
            "h5_branches",
            "HDF5 v2 archive schema, branch compatibility/merge, legacy v1 upgrade, and spectrum filtering",
            {
            { "v2_serialize_and_schema", test_v2_serialize_and_schema, false },
            { "compatibility_and_merge", test_compatibility_and_merge, false },
            { "v1_upgrade_with_hopf_branches", test_v1_upgrade_with_hopf_branches, false },
            { "filtered_shifted_spectrum", test_filtered_shifted_spectrum, false },
            },
        };
    }
} // namespace TWIST::Tests
