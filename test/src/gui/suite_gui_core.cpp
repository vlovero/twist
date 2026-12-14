#include "H5Cpp.h"
#include "collocator.h"
#include "continuation.h"
#include "gui/archive_document.h"
#include "h5_archive.h"
#include "observer.h"
#include "serialize.h"
#include "suites.h"

#include <atomic>
#include <cmath>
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
        return s;
    }
} // namespace TWIST::Tests
