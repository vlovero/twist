#include "GL/gl.h"
#include "H5Cpp.h"
#include "collocator.h"
#include "continuation.h"
#include "gui/archive_document.h"
#include "gui/compute_backend.h"
#include "gui/plot_shortcuts.h"
#include "h5_archive.h"
#include "modulating/radau_dg.h"
#include "observer.h"
#include "serialize.h"
#include "suites.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        /// @brief Lightweight recording observer that requests stop after a fixed step count.
        class TestContinuationObserver : public TWIST::RunObserver
        {
        public:
            explicit TestContinuationObserver(int stop_after) : m_stop_after(stop_after)
            {
            }

            bool shouldStop() const override
            {
                return m_stop_requested.load();
            }

            void onProgress(const TWIST::ProgressEvent &event) override
            {
                progress_events.push_back(event);
            }

            void onStep(const TWIST::LiveStepEvent &event) override
            {
                steps.push_back(event);
                if (m_stop_after > 0 && (int)steps.size() >= m_stop_after) {
                    m_stop_requested.store(true);
                }
            }

            void onLog(const std::string &line, bool is_error) override
            {
                logs.push_back({ line, is_error });
            }

            bool flushEachStep() const override
            {
                return true;
            }

            std::vector<TWIST::LiveStepEvent> steps;
            std::vector<TWIST::ProgressEvent> progress_events;
            std::vector<std::pair<std::string, bool>> logs;

        private:
            int m_stop_after = 0;
            std::atomic<bool> m_stop_requested{ false };
        };

        void test_archive_document_derived_data(TestContext &)
        {
            TWIST::Gui::BranchPlotData br;
            br.parameter = { 0.5, 0.6, 0.7, 0.8, 0.9 };
            br.wave_speed = { 1.0, 1.1, 1.2, 1.15, 1.05 };
            br.domain_length = { 100.0, 100.0, 100.0, 100.0, 100.0 };
            br.norm_l2 = { 0.4, 0.45, 0.5, 0.48, 0.42 };
            br.solution_type = { (int)TWIST::SolutionTypes::regular, (int)TWIST::SolutionTypes::regular, (int)TWIST::SolutionTypes::saddleNode, (int)TWIST::SolutionTypes::torusPoint, (int)TWIST::SolutionTypes::regular };
            br.n_unstable = { 0, 0, 1, 2, 0 };

            TWIST::Gui::ArchiveDocument::rebuildBranchDerivedData(br);

            TWIST_TEST_CHECK(br.has_stability);
            TWIST_TEST_CHECK(br.segments.size() == (size_t)3);
            TWIST_TEST_CHECK(br.segments[0].stability == 1);
            TWIST_TEST_CHECK(br.segments[1].stability == 2);
            TWIST_TEST_CHECK(br.segments[2].stability == 1);
            TWIST_TEST_CHECK(br.markers.size() == (size_t)2);
            TWIST_TEST_CHECK((int)br.markers[0].type == (int)TWIST::SolutionTypes::saddleNode);
            TWIST_TEST_CHECK(br.markers[0].solution_index == 2);
            TWIST_TEST_CHECK((int)br.markers[1].type == (int)TWIST::SolutionTypes::torusPoint);
            TWIST_TEST_CHECK(br.markers[1].solution_index == 3);
        }

        void test_archive_document_v2_roundtrip(TestContext &)
        {
            const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "twist_gui_test";
            std::filesystem::create_directories(tmp_dir);
            const std::string h5_path = (tmp_dir / "synthetic_v2.h5").string();

            // Create a minimal valid v2 archive with 3 solutions + summary + spectrum
            {
                H5::H5File file(h5_path, H5F_ACC_TRUNC);
                const diffusion_t diff = { { 0, 1.0 } };
                TWIST::ModelMetadata meta = TWIST::complete_model_metadata({}, "toy_gui", "default", "sps", 2, 3, diff);
                TWIST::init_v2_file_header(file, meta, TWIST::FileType::continuation, 2, 3, diff, 10.0, 2);

                const double P[4] = { 1.0, 0.0, 0.0, 1.0 };
                const int pmask[2] = { 0, 2 };
                H5::Group bg = TWIST::init_v2_branch_group(file, "branch_0", TWIST::BranchType::periodic, 2, P, pmask, 3);
                H5::Group sols = bg.openGroup("solutions");

                for (int k = 0; k < 3; k++) {
                    H5::Group sg = sols.createGroup(fmt::format("{}", k));
                    const double param = 1.0 + 0.1 * (double)k;
                    const double speed = 0.5 + 0.05 * (double)k;
                    const double p_vec[3] = { speed, 0.25, param };
                    const double x_vec[4] = { 0.0, 3.0, 6.0, 10.0 };
                    const double u_vec[8] = { 0.0, 0.1, 0.5, 0.2, 0.8, 0.1, 0.0, 0.1 };
                    ::serialize<double, 1>(sg, "p", p_vec, { 3 });
                    ::serialize<double, 1>(sg, "x", x_vec, { 4 });
                    ::serialize<double, 2>(sg, "u", u_vec, { 4, 2 });

                    H5::Group spg = sg.createGroup("spectrum");
                    const double lr[2] = { -0.2, (k == 2) ? 0.1 : -0.05 };
                    const double li[2] = { 0.0, 0.5 };
                    ::serialize<double, 1>(spg, "lambda_real", lr, { 2 });
                    ::serialize<double, 1>(spg, "lambda_imag", li, { 2 });

                    TWIST::BranchSummaryStep step;
                    step.parameter = param;
                    step.wave_speed = speed;
                    step.domain_length = 10.0 * param;
                    step.norm_l2 = 0.5 + 0.1 * (double)k;
                    step.solution_type = (k == 1) ? (int)TWIST::SolutionTypes::saddleNode : (int)TWIST::SolutionTypes::regular;
                    step.n_unstable = (k == 2) ? 1 : 0;
                    step.p = p_vec;
                    TWIST::append_v2_branch_summary(bg, TWIST::BranchType::periodic, step, 3);
                }
                file.close();
            }

            TWIST::Gui::ArchiveDocument doc;
            std::string err;
            const int ai = doc.openArchive(h5_path, &err);
            TWIST_TEST_CHECK_MSG(ai == 0, err);
            TWIST_TEST_CHECK(doc.archives().size() == (size_t)1);
            TWIST_TEST_CHECK(doc.archives()[0].branches.size() == (size_t)1);
            const auto &br = doc.archives()[0].branches[0];
            TWIST_TEST_CHECK(br.info.nsolutions == (size_t)3);
            TWIST_TEST_CHECK(br.has_stability);
            TWIST_TEST_CHECK(br.markers.size() == (size_t)1);

            const auto *sol = doc.loadSolution(0, 0, 2, &err);
            TWIST_TEST_CHECK_MSG(sol != nullptr, err);
            TWIST_TEST_CHECK(sol->npts == (size_t)4);
            TWIST_TEST_CHECK(sol->node == (size_t)2);
            TWIST_TEST_CHECK(sol->has_spectrum);
            TWIST_TEST_CHECK(sol->lambda_real.size() == (size_t)2);

            std::vector<double> px, py;
            TWIST::Gui::ArchiveDocument::extractProfileSeries(*sol, doc.archives()[0].info, 0, TWIST::Gui::ProfileXAxis::normalized_0_1, false, px, py);
            TWIST_TEST_CHECK(px.size() == (size_t)4);
            TWIST_TEST_CHECK(std::abs(py[2] - 0.8) < 1e-12);

            std::error_code ec;
            std::filesystem::remove(h5_path, ec);
        }

        void test_close_first_archive_after_opening_second(TestContext &)
        {
            const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "twist_gui_close_test";
            std::filesystem::create_directories(tmp_dir);
            const std::string h5_a = (tmp_dir / "arc_a.h5").string();
            const std::string h5_b = (tmp_dir / "arc_b.h5").string();

            auto write_tiny_v2 = [](const std::string &path, double c0) {
                H5::H5File file(path, H5F_ACC_TRUNC);
                const diffusion_t diff = { { 0, 1.0 } };
                TWIST::ModelMetadata meta = TWIST::complete_model_metadata({}, "toy_gui", "default", "sps", 2, 3, diff);
                TWIST::init_v2_file_header(file, meta, TWIST::FileType::continuation, 2, 3, diff, 10.0, 2);
                const double P[4] = { 1.0, 0.0, 0.0, 1.0 };
                const int pmask[2] = { 0, 2 };
                H5::Group bg = TWIST::init_v2_branch_group(file, "branch_0", TWIST::BranchType::periodic, 2, P, pmask, 3);
                H5::Group sols = bg.openGroup("solutions");
                H5::Group sg = sols.createGroup("0");
                const double p_vec[3] = { c0, 0.25, 1.0 };
                const double x_vec[2] = { 0.0, 10.0 };
                const double u_vec[4] = { 0.0, 0.1, 1.0, 0.2 };
                ::serialize<double, 1>(sg, "p", p_vec, { 3 });
                ::serialize<double, 1>(sg, "x", x_vec, { 2 });
                ::serialize<double, 2>(sg, "u", u_vec, { 2, 2 });
                TWIST::BranchSummaryStep step;
                step.parameter = 1.0;
                step.wave_speed = c0;
                step.domain_length = 10.0;
                step.norm_l2 = 0.5;
                step.solution_type = (int)TWIST::SolutionTypes::regular;
                step.n_unstable = 0;
                step.p = p_vec;
                TWIST::append_v2_branch_summary(bg, TWIST::BranchType::periodic, step, 3);
                file.close();
            };

            write_tiny_v2(h5_a, 0.5);
            write_tiny_v2(h5_b, 1.25);

            TWIST::Gui::ArchiveDocument doc;
            std::string err;
            TWIST_TEST_CHECK_MSG(doc.openArchive(h5_a, &err) == 0, err);
            TWIST_TEST_CHECK(doc.loadSolution(0, 0, 0, &err) != nullptr);
            TWIST_TEST_CHECK_MSG(doc.openArchive(h5_b, &err) == 1, err);
            TWIST_TEST_CHECK(doc.loadSolution(1, 0, 0, &err) != nullptr);

            // Close first archive; second archive shifts to index 0 and must remain cleanly loadable
            doc.closeArchive(0);
            TWIST_TEST_CHECK(doc.archives().size() == (size_t)1);
            const auto *sol_b = doc.loadSolution(0, 0, 0, &err);
            TWIST_TEST_CHECK_MSG(sol_b != nullptr, err);
            TWIST_TEST_CHECK(std::abs(sol_b->wave_speed - 1.25) < 1e-12);

            std::error_code ec;
            std::filesystem::remove(h5_a, ec);
            std::filesystem::remove(h5_b, ec);
        }

        void test_delete_solution_and_branch_v2(TestContext &)
        {
            const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "twist_gui_delete_test";
            std::filesystem::create_directories(tmp_dir);
            const std::string h5_path = (tmp_dir / "delete_v2.h5").string();

            {
                H5::H5File file(h5_path, H5F_ACC_TRUNC);
                const diffusion_t diff = { { 0, 1.0 } };
                TWIST::ModelMetadata meta = TWIST::complete_model_metadata({}, "toy_gui", "default", "sps", 2, 3, diff);
                TWIST::init_v2_file_header(file, meta, TWIST::FileType::continuation, 2, 3, diff, 10.0, 2);
                const double P[4] = { 1.0, 0.0, 0.0, 1.0 };
                const int pmask[2] = { 0, 2 };

                for (const char *bname : { "branch_0", "branch_1" }) {
                    H5::Group bg = TWIST::init_v2_branch_group(file, bname, TWIST::BranchType::periodic, 2, P, pmask, 3);
                    H5::Group sols = bg.openGroup("solutions");
                    for (int k = 0; k < 3; k++) {
                        H5::Group sg = sols.createGroup(fmt::format("{}", k));
                        const double p_vec[3] = { 1.0 + (double)k, 0.25, 1.0 + 0.1 * (double)k };
                        const double x_vec[2] = { 0.0, 10.0 };
                        const double u_vec[4] = { 0.0, 0.1, 1.0, 0.2 };
                        ::serialize<double, 1>(sg, "p", p_vec, { 3 });
                        ::serialize<double, 1>(sg, "x", x_vec, { 2 });
                        ::serialize<double, 2>(sg, "u", u_vec, { 2, 2 });
                        TWIST::BranchSummaryStep step;
                        step.parameter = p_vec[2];
                        step.wave_speed = p_vec[0];
                        step.domain_length = 10.0;
                        step.norm_l2 = 0.5;
                        step.solution_type = (int)TWIST::SolutionTypes::regular;
                        step.n_unstable = 0;
                        step.p = p_vec;
                        TWIST::append_v2_branch_summary(bg, TWIST::BranchType::periodic, step, 3);
                    }
                }
                file.close();
            }

            TWIST::Gui::ArchiveDocument doc;
            std::string err;
            TWIST_TEST_CHECK_MSG(doc.openArchive(h5_path, &err) == 0, err);
            TWIST_TEST_CHECK(doc.archives()[0].branches.size() == (size_t)2);

            // Delete middle solution (index 1, wave_speed = 2.0) from branch_0
            TWIST_TEST_CHECK_MSG(doc.deleteSolution(0, 0, 1, &err), err);
            TWIST_TEST_CHECK(doc.archives()[0].branches[0].info.nsolutions == (size_t)2);
            TWIST_TEST_CHECK(std::abs(doc.archives()[0].branches[0].wave_speed[0] - 1.0) < 1e-12);
            TWIST_TEST_CHECK(std::abs(doc.archives()[0].branches[0].wave_speed[1] - 3.0) < 1e-12);

            // Delete branch_0; branch_1 should remain intact
            TWIST_TEST_CHECK_MSG(doc.deleteBranch(0, 0, &err), err);
            TWIST_TEST_CHECK(doc.archives()[0].branches.size() == (size_t)1);
            TWIST_TEST_CHECK(doc.archives()[0].branches[0].info.name == "branch_1");
            TWIST_TEST_CHECK(doc.archives()[0].branches[0].info.nsolutions == (size_t)3);

            std::error_code ec;
            std::filesystem::remove(h5_path, ec);
        }

        void test_observer_cancellation_contract(TestContext &)
        {
            TestContinuationObserver obs(2);
            TWIST_TEST_CHECK(!obs.shouldStop());
            TWIST::LiveStepEvent e;
            e.step_index = 0;
            obs.onStep(e);
            TWIST_TEST_CHECK(!obs.shouldStop());
            e.step_index = 1;
            obs.onStep(e);
            TWIST_TEST_CHECK(obs.shouldStop());
            TWIST_TEST_CHECK(obs.steps.size() == (size_t)2);
        }

        void test_modulating_kymograph_and_profile_reconstruction(TestContext &)
        {
            // Verify updated HopfRequest GUI defaults
            TWIST::Gui::HopfRequest req;
            TWIST_TEST_CHECK(std::abs(req.ds - 1e-2) < 1e-15);
            TWIST_TEST_CHECK(std::abs(req.dsmax - 1e-1) < 1e-15);
            TWIST_TEST_CHECK(req.ncol_time == 10);
            TWIST_TEST_CHECK(req.max_nt == 30);

            // Synthetic periodic-in-time degree-2 polynomial: u(xi, tau) = (1 + xi + 0.5*xi^2) * (1 + 4*tau*(1 - tau))
            // Exact for spatial GL nstages = 2 and temporal Radau IIA st = 3 on two non-uniform elements with distinct spatial meshes.
            auto exact_u = [](double xi, double tau) -> double { return (1.0 + xi + 0.5 * xi * xi) * (1.0 + 4.0 * tau * (1.0 - tau)); };

            TWIST::Gui::SolutionCacheEntry sol;
            sol.branch_type = TWIST::BranchType::modulating;
            sol.domain_length = 20.0;
            sol.period = 5.0;
            sol.node = 2;

            auto &st_data = sol.spacetime;
            st_data.valid = true;
            st_data.nt = 2;
            st_data.nstages = 2;
            st_data.ncol_time = 3;
            st_data.node = 2;
            st_data.tau = { 0.0, 0.4, 1.0 };
            st_data.elements.resize(2);

            const double *gl_c = std::get<3>(GL_methods[st_data.nstages]);
            const double *rad_c = TWIST::Modulating::get_radau_dg(st_data.ncol_time).c;
            const std::vector<std::vector<double>> meshes = { { 0.0, 0.35, 1.0 }, { 0.0, 0.25, 0.7, 1.0 } };

            for (size_t e = 0; e < 2; e++) {
                auto &el = st_data.elements[e];
                el.t = meshes[e];
                const size_t nsub = el.t.size() - 1;
                el.h.resize(nsub);
                for (size_t k = 0; k < nsub; k++) {
                    el.h[k] = el.t[k + 1] - el.t[k];
                }
                const size_t n_basis = st_data.nstages + 1;
                el.npts = nsub * n_basis + 1;
                el.y_stages.resize(st_data.ncol_time * el.npts * st_data.node, 0.0);

                std::vector<double> xi_pts(el.npts);
                size_t pos = 0;
                for (size_t k = 0; k < nsub; k++) {
                    xi_pts[pos++] = el.t[k];
                    for (size_t j = 0; j < st_data.nstages; j++) {
                        xi_pts[pos++] = el.t[k] + el.h[k] * gl_c[j];
                    }
                }
                xi_pts[pos] = el.t[nsub];

                const double dtau = st_data.tau[e + 1] - st_data.tau[e];
                for (size_t s = 0; s < st_data.ncol_time; s++) {
                    const double tau_s = st_data.tau[e] + dtau * rad_c[s];
                    for (size_t i = 0; i < el.npts; i++) {
                        el.y_stages[(s * el.npts + i) * st_data.node + 0] = exact_u(xi_pts[i], tau_s);
                        el.y_stages[(s * el.npts + i) * st_data.node + 1] = -2.0 * exact_u(xi_pts[i], tau_s);
                    }
                }
            }

            // Reconstruct high-res kymograph and verify exactness
            std::vector<double> kymo;
            const size_t nt_k = 64;
            const size_t nx_k = 96;
            TWIST_TEST_CHECK(TWIST::Gui::ArchiveDocument::reconstructModulatingKymograph(sol, 0, nt_k, nx_k, kymo));
            TWIST_TEST_CHECK(kymo.size() == nt_k * nx_k);
            double max_err = 0.0;
            for (size_t it = 0; it < nt_k; it++) {
                const double tau_v = (double)it / (double)(nt_k - 1);
                for (size_t ix = 0; ix < nx_k; ix++) {
                    const double xi_v = (double)ix / (double)(nx_k - 1);
                    max_err = std::max(max_err, std::abs(kymo[it * nx_k + ix] - exact_u(xi_v, tau_v)));
                }
            }
            TWIST_TEST_CHECK(max_err < 1e-12);

            // Sample exact spatial profile on native adaptive GL mesh across both elements (testing mesh transfer)
            std::vector<double> px, py;
            for (double tau_sample : { 0.0, 0.25, 0.73, 1.0 }) {
                TWIST_TEST_CHECK(TWIST::Gui::ArchiveDocument::sampleModulatingProfileExact(sol, 0, tau_sample, TWIST::Gui::ProfileXAxis::physical_0_L, 0.0, 1.0, false, px, py));
                TWIST_TEST_CHECK(!px.empty() && px.size() == py.size());
                double prof_err = 0.0;
                for (size_t i = 0; i < px.size(); i++) {
                    const double xi_v = px[i] / sol.domain_length;
                    prof_err = std::max(prof_err, std::abs(py[i] - exact_u(xi_v, tau_sample)));
                }
                TWIST_TEST_CHECK(prof_err < 1e-12);
            }
        }

        void test_plot_view_controller_shortcuts(TestContext &)
        {
            TWIST::Gui::PlotViewController ctrl;
            TWIST_TEST_CHECK(ctrl.mode() == TWIST::Gui::PlotInteractionMode::pan);
            TWIST_TEST_CHECK(ctrl.showGrid());
            TWIST_TEST_CHECK(!ctrl.showMinorGrid());
            TWIST_TEST_CHECK(!ctrl.logX());
            TWIST_TEST_CHECK(!ctrl.logY());
            TWIST_TEST_CHECK(!ctrl.canGoBack());
            TWIST_TEST_CHECK(!ctrl.canGoForward());

            // Push 3 distinct views and verify Back / Forward navigation
            const TWIST::Gui::PlotLimitsRect r0{ 0.0, 10.0, -1.0, 1.0, true };
            const TWIST::Gui::PlotLimitsRect r1{ 2.0, 8.0, -0.5, 0.5, true };
            const TWIST::Gui::PlotLimitsRect r2{ 4.0, 6.0, -0.2, 0.2, true };
            ctrl.pushHistory(r0);
            ctrl.pushHistory(r1);
            ctrl.pushHistory(r1); // duplicate should be ignored
            ctrl.pushHistory(r2);
            TWIST_TEST_CHECK(ctrl.historySize() == (size_t)3);
            TWIST_TEST_CHECK(ctrl.canGoBack());
            TWIST_TEST_CHECK(!ctrl.canGoForward());

            TWIST::Gui::PlotLimitsRect out;
            TWIST_TEST_CHECK(ctrl.stepBack(out));
            TWIST_TEST_CHECK(out.approxEquals(r1));
            TWIST_TEST_CHECK(ctrl.canGoBack());
            TWIST_TEST_CHECK(ctrl.canGoForward());

            TWIST_TEST_CHECK(ctrl.stepBack(out));
            TWIST_TEST_CHECK(out.approxEquals(r0));
            TWIST_TEST_CHECK(!ctrl.canGoBack());
            TWIST_TEST_CHECK(ctrl.canGoForward());

            TWIST_TEST_CHECK(ctrl.stepForward(out));
            TWIST_TEST_CHECK(out.approxEquals(r1));

            // Pushing a new view after stepping back truncates forward redo branch
            const TWIST::Gui::PlotLimitsRect r3{ 1.0, 5.0, 0.0, 2.0, true };
            ctrl.pushHistory(r3);
            TWIST_TEST_CHECK(ctrl.historySize() == (size_t)3);
            TWIST_TEST_CHECK(!ctrl.canGoForward());

            // Toggle modes, grid, minor grid, log scales, and resetAll
            ctrl.toggleZoomMode();
            TWIST_TEST_CHECK(ctrl.isZoomRectMode());
            ctrl.togglePanMode();
            TWIST_TEST_CHECK(!ctrl.isZoomRectMode());
            ctrl.toggleGrid();
            TWIST_TEST_CHECK(!ctrl.showGrid());
            ctrl.toggleMinorGrid(); // enables both grid and minor grid
            TWIST_TEST_CHECK(ctrl.showGrid());
            TWIST_TEST_CHECK(ctrl.showMinorGrid());
            ctrl.toggleLogX();
            ctrl.toggleLogY();
            TWIST_TEST_CHECK(ctrl.logX());
            TWIST_TEST_CHECK(ctrl.logY());

            ctrl.resetAll();
            TWIST_TEST_CHECK(ctrl.mode() == TWIST::Gui::PlotInteractionMode::pan);
            TWIST_TEST_CHECK(ctrl.showGrid());
            TWIST_TEST_CHECK(!ctrl.showMinorGrid());
            TWIST_TEST_CHECK(!ctrl.logX());
            TWIST_TEST_CHECK(!ctrl.logY());
            TWIST_TEST_CHECK(ctrl.historySize() == (size_t)0);
        }

        void test_write_rgba_png(TestContext &)
        {
            const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "twist_gui_test";
            std::filesystem::create_directories(tmp_dir);
            const std::string png_path = (tmp_dir / "test_plot.png").string();

            constexpr int w = 4;
            constexpr int h = 3;
            std::vector<uint8_t> rgba((size_t)w * (size_t)h * 4, 255u);
            for (int i = 0; i < w * h; i++) {
                rgba[(size_t)i * 4 + 0] = (uint8_t)(i * 20);
                rgba[(size_t)i * 4 + 1] = (uint8_t)(255 - i * 15);
                rgba[(size_t)i * 4 + 2] = 128u;
                rgba[(size_t)i * 4 + 3] = 255u;
            }

            std::string err;
            TWIST_TEST_CHECK(TWIST::Gui::write_rgba_png(png_path, w, h, rgba.data(), &err));
            TWIST_TEST_CHECK(std::filesystem::exists(png_path));

            FILE *fp = fopen(png_path.c_str(), "rb");
            TWIST_TEST_CHECK(fp != nullptr);
            uint8_t header[24] = { 0 };
            const size_t nread = fread(header, 1, sizeof(header), fp);
            fclose(fp);
            TWIST_TEST_CHECK(nread == sizeof(header));
            static const uint8_t kExpectedSig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
            TWIST_TEST_CHECK(memcmp(header, kExpectedSig, 8) == 0);
            TWIST_TEST_CHECK(memcmp(header + 12, "IHDR", 4) == 0);
            const uint32_t decoded_w = ((uint32_t)header[16] << 24) | ((uint32_t)header[17] << 16) | ((uint32_t)header[18] << 8) | (uint32_t)header[19];
            const uint32_t decoded_h = ((uint32_t)header[20] << 24) | ((uint32_t)header[21] << 16) | ((uint32_t)header[22] << 8) | (uint32_t)header[23];
            TWIST_TEST_CHECK(decoded_w == (uint32_t)w);
            TWIST_TEST_CHECK(decoded_h == (uint32_t)h);

            std::error_code ec;
            std::filesystem::remove(png_path, ec);

            // Verify BMP, TGA, PPM, and raster-embedded PDF via unified dispatcher
            const std::string bmp_path = (tmp_dir / "test_plot.bmp").string();
            const std::string tga_path = (tmp_dir / "test_plot.tga").string();
            const std::string ppm_path = (tmp_dir / "test_plot.ppm").string();
            const std::string pdf_path = (tmp_dir / "test_plot.pdf").string();

            TWIST_TEST_CHECK(TWIST::Gui::detect_image_export_format(bmp_path) == TWIST::Gui::ImageExportFormat::bmp);
            TWIST_TEST_CHECK(TWIST::Gui::detect_image_export_format(tga_path) == TWIST::Gui::ImageExportFormat::tga);
            TWIST_TEST_CHECK(TWIST::Gui::detect_image_export_format(ppm_path) == TWIST::Gui::ImageExportFormat::ppm);
            TWIST_TEST_CHECK(TWIST::Gui::detect_image_export_format(pdf_path) == TWIST::Gui::ImageExportFormat::pdf);

            TWIST_TEST_CHECK(TWIST::Gui::write_rgba_image(bmp_path, w, h, rgba.data(), &err));
            TWIST_TEST_CHECK(TWIST::Gui::write_rgba_image(tga_path, w, h, rgba.data(), &err));
            TWIST_TEST_CHECK(TWIST::Gui::write_rgba_image(ppm_path, w, h, rgba.data(), &err));
            TWIST_TEST_CHECK(TWIST::Gui::write_rgba_image(pdf_path, w, h, rgba.data(), &err));

            auto check_magic = [&](const std::string &p, const char *magic, size_t len) {
                FILE *f = fopen(p.c_str(), "rb");
                TWIST_TEST_CHECK(f != nullptr);
                char buf[16] = { 0 };
                TWIST_TEST_CHECK(fread(buf, 1, len, f) == len);
                fclose(f);
                TWIST_TEST_CHECK(memcmp(buf, magic, len) == 0);
            };
            check_magic(bmp_path, "BM", 2);
            check_magic(ppm_path, "P6\n", 3);
            check_magic(pdf_path, "%PDF-1.4", 8);
            TWIST_TEST_CHECK(std::filesystem::file_size(tga_path) == (uintmax_t)(18 + w * h * 4));

            std::filesystem::remove(bmp_path, ec);
            std::filesystem::remove(tga_path, ec);
            std::filesystem::remove(ppm_path, ec);
            std::filesystem::remove(pdf_path, ec);
        }
    } // namespace

    TestSuite make_gui_core_suite()
    {
        TestSuite s;
        s.name = "gui";
        s.description = "Headless GUI ArchiveDocument, HDF5 summary/LRU loader, and RunObserver contract tests";
        s.cases.push_back({ "archive_derived_stability_and_markers", test_archive_document_derived_data });
        s.cases.push_back({ "archive_document_v2_roundtrip", test_archive_document_v2_roundtrip });
        s.cases.push_back({ "close_first_archive_after_opening_second", test_close_first_archive_after_opening_second });
        s.cases.push_back({ "delete_solution_and_branch_v2", test_delete_solution_and_branch_v2 });
        s.cases.push_back({ "observer_cancellation_contract", test_observer_cancellation_contract });
        s.cases.push_back({ "modulating_kymograph_and_profile_reconstruction", test_modulating_kymograph_and_profile_reconstruction });
        s.cases.push_back({ "plot_view_controller_shortcuts", test_plot_view_controller_shortcuts });
        s.cases.push_back({ "write_rgba_png", test_write_rgba_png });
        return s;
    }
} // namespace TWIST::Tests
