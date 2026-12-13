#include "colmat/tcolmat.h"
#include "modulating/coarse_tree_precond.h"
#include "modulating/spacetime_precond.h"
#include "modulating/spatial_slice.h"
#include "modulating/subinterval_condenser.h"
#include "suites.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace TWIST::Tests
{
    namespace
    {
        void test_factored_delta_j_condenser(TestContext &)
        {
            const size_t node = 3;
            const size_t ncol = 8;
            const size_t nnodes = 15;
            const size_t st = 3;
            const double L0 = 2.0;
            const double p[4] = { 1.35, 0.25, 2.0, 0.85 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };

            std::vector<double> t(nnodes), t2(nnodes + 4);
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
            }
            for (size_t i = 0; i < nnodes + 4; i++) {
                t2[i] = (double)i / (double)(nnodes + 3);
            }

            TWIST::Modulating::SpatialSlice sl_prev, sl_cur;
            sl_prev.init(ncol, node, nnodes, t.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 2.0 * L0);
            sl_cur.init(ncol, node, nnodes + 4, t2.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 2.0 * L0);
            sl_prev.updateMassMatrices(p[0], p[3]);
            sl_cur.updateMassMatrices(p[0], p[3]);

            TWIST::Modulating::SparseDenseOutputOp tr_id, tr_nonid;
            tr_id.build(sl_cur, sl_cur);
            tr_nonid.build(sl_prev, sl_cur);

            const size_t ns = sl_cur.n_space;
            const size_t ns_prev = sl_prev.n_space;
            std::vector<double> y_stages(st * ns);
            for (size_t l = 0; l < st; l++) {
                for (size_t i = 0; i < ns; i++) {
                    y_stages[l * ns + i] = 0.6 * std::sin(0.13 * (double)(i + 1) + 0.7 * (double)l);
                }
            }

            TWIST::Modulating::SubintervalCondenser cond;
            const double dtau_T = 1.5;
            cond.factor(&sl_cur, st, y_stages.data(), p, dtau_T, true);

            constexpr size_t K = 4;
            std::vector<double> rhs_batch(st * ns * K), dk_batch(st * ns * K);
            for (size_t c = 0; c < K; c++) {
                for (size_t l = 0; l < st; l++) {
                    for (size_t i = 0; i < ns; i++) {
                        rhs_batch[(l * K + c) * ns + i] = std::cos(0.19 * (double)(i + 1) + 0.5 * (double)(c + l));
                    }
                }
            }
            cond.solveLocalStagesBatch(K, rhs_batch.data(), dk_batch.data(), true, 1e-12);

            double max_batch_err = 0.0, max_res_err = 0.0;
            std::vector<double> rhs_1(st * ns), dk_1(st * ns), op_out(st * ns);
            for (size_t c = 0; c < K; c++) {
                for (size_t l = 0; l < st; l++) {
                    memcpy(&rhs_1[l * ns], &rhs_batch[(l * K + c) * ns], ns * sizeof(double));
                }
                cond.solveLocalStages(rhs_1.data(), dk_1.data(), true, 1e-12);
                cond.applyStageOperator(dk_1.data(), op_out.data());
                for (size_t l = 0; l < st; l++) {
                    for (size_t i = 0; i < ns; i++) {
                        max_batch_err = std::max(max_batch_err, std::abs(dk_batch[(l * K + c) * ns + i] - dk_1[l * ns + i]));
                        max_res_err = std::max(max_res_err, std::abs(op_out[l * ns + i] - rhs_1[l * ns + i]));
                    }
                }
            }
            TWIST_TEST_CHECK(max_batch_err < 1e-10);
            TWIST_TEST_CHECK(max_res_err < 1e-10);

            std::vector<double> C_id(ns * ns), C_nonid(ns * ns_prev);
            cond.computeCondensedMatrix(tr_id, C_id.data());
            cond.computeCondensedMatrix(tr_nonid, C_nonid.data());

            double max_cid_err = 0.0, max_cnonid_err = 0.0;
            std::vector<double> e_id(ns, 0.0), e_prev(ns_prev, 0.0), col_ref(ns);
            for (size_t j = 0; j < ns; j += 7) {
                e_id[j] = 1.0;
                cond.applyCondensedC(e_id.data(), tr_id, col_ref.data(), true, 1e-12);
                e_id[j] = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    max_cid_err = std::max(max_cid_err, std::abs(C_id[j * ns + i] - col_ref[i]));
                }
            }
            for (size_t j = 0; j < ns_prev; j += 7) {
                e_prev[j] = 1.0;
                cond.applyCondensedC(e_prev.data(), tr_nonid, col_ref.data(), true, 1e-12);
                e_prev[j] = 0.0;
                for (size_t i = 0; i < ns; i++) {
                    max_cnonid_err = std::max(max_cnonid_err, std::abs(C_nonid[j * ns + i] - col_ref[i]));
                }
            }
            fmt::println("factored DeltaJ condenser: batch={:.3e}, res={:.3e}, C_id={:.3e}, C_nonid={:.3e}", max_batch_err, max_res_err, max_cid_err, max_cnonid_err);
            TWIST_TEST_CHECK(max_cid_err < 1e-12);
            TWIST_TEST_CHECK(max_cnonid_err < 1e-12);
        }

        void test_parallel_precond_apply(TestContext &)
        {
            const size_t node = 3;
            const size_t ncol = 6;
            const size_t nnodes = 13;
            const size_t nt = 8;
            const double L0 = 2.0;
            const double c = 0.8;
            const double T = 3.5;
            const double p[4] = { c, 0.2, 2.0, 1.0 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };

            std::vector<double> t_grid(nnodes);
            for (size_t i = 0; i < nnodes; i++) {
                t_grid[i] = (double)i / (double)(nnodes - 1);
            }

            std::vector<TWIST::Modulating::SpatialSlice> slices(nt);
            for (size_t n = 0; n < nt; n++) {
                slices[n].init(ncol, node, nnodes, t_grid.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, L0);
                slices[n].updateMassMatrices(c, p[3]);
            }
            const size_t ns = slices[0].n_space;
            std::vector<double> y_end(nt * ns);
            for (size_t i = 0; i < ns; i++) {
                const double val = 0.25 + 0.05 * std::sin(0.21 * (double)i);
                for (size_t n = 0; n < nt; n++) {
                    y_end[n * ns + i] = val;
                }
            }

            TWIST::ColMat::BoundaryConditions bc;
            bc.makePeriodic((ptrdiff_t)node, 0);
            int pmask[2] = { 0, 0 };
            TWIST::ColMat::Matrix A_ref;
            A_ref.update(Models::mfg_rd_fjac, Models::mfg_rd_pjac, (ptrdiff_t)nnodes, (ptrdiff_t)node, (ptrdiff_t)ncol, 0, L0, slices[0].h, y_end.data(), p, pmask, nullptr, &bc);

            std::vector<double> r(nt * ns, 0.0), z(nt * ns, 0.0);
            for (size_t n = 0; n < nt; n++) {
                const double ph = std::cos(2.0 * M_PI * (double)n / (double)nt);
                for (size_t i = 0; i < ns; i++) {
                    r[n * ns + i] = ph * std::sin(0.17 * (double)(i + 1));
                }
            }

            for (int cs = 0; cs < 2; cs++) {
                std::vector<double> dtau(nt);
                double sum_dt = 0.0;
                for (size_t n = 0; n < nt; n++) {
                    dtau[n] = (cs == 0) ? 1.0 : (1.0 + 0.2 * std::sin(2.0 * M_PI * (double)n / (double)nt));
                    sum_dt += dtau[n];
                }
                for (size_t n = 0; n < nt; n++) {
                    dtau[n] /= sum_dt;
                }

                TWIST::Modulating::RealSchurSpaceTimePrecond pc;
                pc.update(nt, slices.data(), nullptr, y_end.data(), dtau.data(), T, p, 1.0);
                TWIST_TEST_CHECK(pc.isBlockDiag());
                pc.apply(r.data(), z.data());

                std::vector<double> bw(ns), aw(ns), br(ns), w_cur(ns), w_prev(ns);
                double err2 = 0.0, rhs2 = 0.0;
                for (size_t n = 0; n < nt; n++) {
                    const size_t prev = (n == 0) ? (nt - 1) : (n - 1);
                    for (size_t i = 0; i < ns; i++) {
                        w_cur[i] = z[n * ns + i] - r[n * ns + i];
                        w_prev[i] = z[prev * ns + i] - r[prev * ns + i];
                    }
                    std::vector<double> dw(ns);
                    for (size_t i = 0; i < ns; i++) {
                        dw[i] = (w_cur[i] - w_prev[i]) / dtau[n];
                    }
                    slices[0].applyMass(dw.data(), bw.data(), 1.0, 0.0, nullptr);
                    A_ref.gemv(0.0, aw.data(), T, w_cur.data());
                    slices[0].applyMass(&r[prev * ns], br.data(), 1.0 / dtau[n], 0.0, nullptr);
                    for (size_t i = 0; i < ns; i++) {
                        const double res_i = (bw[i] - aw[i]) - br[i];
                        err2 += res_i * res_i;
                        rhs2 += br[i] * br[i];
                    }
                }
                const double rel = std::sqrt(err2) / std::sqrt(rhs2);
                fmt::println("RealSchurSpaceTimePrecond parallel apply ({}) rel_res = {:.3e}", (cs == 0) ? "uniform" : "dtrevc3 non-uniform", rel);
                TWIST_TEST_CHECK(rel < 1e-11);
            }
        }

        void test_bgs_irk_and_umfpack_condenser(TestContext &)
        {
            const size_t node = 3;
            const size_t ncol = 8;
            const size_t nnodes = 14;
            const double L0 = 2.0;
            const double p[4] = { 0.85, 0.25, 2.0, 0.75 };
            const diffusion_t diff = { { 0, Models::MFG_RD_D } };

            auto stiff_jump_fjac = [](const double *z, const double *pp, double *out) {
                const double v = z[0], w = z[2];
                const double c = pp[0], sps = pp[3];
                const double exc = 1500.0 * std::exp(-25.0 * (v - 0.3) * (v - 0.3));
                const double df1_dv = exc - 50.0 - 3.0 * v * v;
                const double df1_dw = -4.0 - 2.0 * v * w;
                const double df2_dv = 3.0;
                const double df2_dw = -15.0 - 20.0 * w * w;
                out[0] = 0.0;
                out[1] = sps;
                out[2] = 0.0;
                out[3] = -sps * df1_dv / Models::MFG_RD_D;
                out[4] = sps * c / Models::MFG_RD_D;
                out[5] = -sps * df1_dw / Models::MFG_RD_D;
                out[6] = sps * df2_dv / c;
                out[7] = 0.0;
                out[8] = sps * df2_dw / c;
            };

            std::vector<double> t(nnodes);
            for (size_t i = 0; i < nnodes; i++) {
                t[i] = (double)i / (double)(nnodes - 1);
            }
            TWIST::Modulating::SpatialSlice sl;
            sl.init(ncol, node, nnodes, t.data(), Models::mfg_rd_func, +stiff_jump_fjac, Models::mfg_rd_pjac, diff, 2.0 * L0);
            sl.updateMassMatrices(p[0], p[3]);

            const size_t ns = sl.n_space;
            const double dtau_T = 12.0;

            for (size_t st : { (size_t)2, (size_t)3, (size_t)4 }) {
                std::vector<double> y_stages(st * ns);
                for (size_t l = 0; l < st; l++) {
                    for (size_t i = 0; i < ns; i++) {
                        const double xi = (double)(i / node) / (double)(sl.nPoints());
                        const size_t comp = i % node;
                        if (comp == 0) {
                            y_stages[l * ns + i] = -0.2 + 0.35 * (double)l + 0.4 * std::sin(2.0 * M_PI * xi);
                        }
                        else if (comp == 1) {
                            y_stages[l * ns + i] = 0.5 * std::cos(2.0 * M_PI * xi);
                        }
                        else {
                            y_stages[l * ns + i] = 0.2 * (double)l * std::cos(2.0 * M_PI * xi);
                        }
                    }
                }

                constexpr size_t K = 4;
                std::vector<double> rhs_1(st * ns), rhs_batch(st * ns * K);
                for (size_t c = 0; c < K; c++) {
                    for (size_t l = 0; l < st; l++) {
                        for (size_t i = 0; i < ns; i++) {
                            const double val = std::cos(0.17 * (double)(i + 1) + 0.6 * (double)(c + l));
                            rhs_batch[(l * K + c) * ns + i] = val;
                            if (c == 0) {
                                rhs_1[l * ns + i] = val;
                            }
                        }
                    }
                }

                TWIST::Modulating::SubintervalCondenser cond_umf;
                cond_umf.setMode(TWIST::Modulating::LocalStageSolverMode::Umfpack);
                cond_umf.factor(&sl, st, y_stages.data(), p, dtau_T, true);

                std::vector<double> dk_umf(st * ns), op_umf(st * ns);
                cond_umf.solveLocalStages(rhs_1.data(), dk_umf.data(), true, 1e-12);
                cond_umf.applyStageOperator(dk_umf.data(), op_umf.data());
                double umf_res = 0.0, rhs_nrm = 0.0;
                for (size_t i = 0; i < st * ns; i++) {
                    umf_res += (op_umf[i] - rhs_1[i]) * (op_umf[i] - rhs_1[i]);
                    rhs_nrm += rhs_1[i] * rhs_1[i];
                }
                const double rel_umf = std::sqrt(umf_res / rhs_nrm);
                TWIST_TEST_CHECK(rel_umf < 1e-12);

                for (auto mode : { TWIST::Modulating::LocalStageSolverMode::BlockGaussSeidel, TWIST::Modulating::LocalStageSolverMode::HybridUmfpack }) {
                    TWIST::Modulating::SubintervalCondenser cond;
                    cond.setMode(mode);
                    cond.factor(&sl, st, y_stages.data(), p, dtau_T, true);

                    std::vector<double> dk_1(st * ns), dk_b(st * ns * K), op_out(st * ns);
                    cond.solveLocalStages(rhs_1.data(), dk_1.data(), true, 1e-12);
                    if (mode == TWIST::Modulating::LocalStageSolverMode::HybridUmfpack) {
                        cond.factor(&sl, st, y_stages.data(), p, dtau_T, true);
                        cond.solveLocalStages(rhs_1.data(), dk_1.data(), true, 1e-12);
                    }
                    cond.applyStageOperator(dk_1.data(), op_out.data());

                    double res2 = 0.0, diff_umf = 0.0, umf_nrm = 0.0;
                    for (size_t i = 0; i < st * ns; i++) {
                        res2 += (op_out[i] - rhs_1[i]) * (op_out[i] - rhs_1[i]);
                        diff_umf += (dk_1[i] - dk_umf[i]) * (dk_1[i] - dk_umf[i]);
                        umf_nrm += dk_umf[i] * dk_umf[i];
                    }
                    const double rel_res = std::sqrt(res2 / rhs_nrm);
                    const double rel_sol = std::sqrt(diff_umf / umf_nrm);

                    cond.solveLocalStagesBatch(K, rhs_batch.data(), dk_b.data(), true, 1e-12);
                    double batch_diff = 0.0;
                    for (size_t l = 0; l < st; l++) {
                        for (size_t i = 0; i < ns; i++) {
                            batch_diff = std::max(batch_diff, std::abs(dk_b[(l * K + 0) * ns + i] - dk_1[l * ns + i]));
                        }
                    }
                    fmt::println("st={} {}: rel_res={:.2e}, rel_sol_vs_umf={:.2e}, batch_diff={:.2e}", st, TWIST::Modulating::local_stage_solver_mode_name(mode), rel_res, rel_sol, batch_diff);
                    TWIST_TEST_CHECK(rel_res < 1e-10);
                    TWIST_TEST_CHECK(rel_sol < 1e-10);
                    TWIST_TEST_CHECK(batch_diff < 1e-10);
                }
            }
        }

        void test_coarse_tree_precond(TestContext &)
        {
            // 1. CyclicWindowTree exact solve across both even (M=4) and odd (M=5) variable-dim cyclic systems
            for (size_t M : { (size_t)4, (size_t)5 }) {
                std::vector<size_t> dims(M);
                size_t tot = 0;
                for (size_t w = 0; w < M; w++) {
                    dims[w] = 5 + (w % 3) * 2;
                    tot += dims[w];
                }
                std::vector<std::vector<double>> B_mats(M);
                std::vector<const double *> B_ptrs(M);
                for (size_t w = 0; w < M; w++) {
                    const size_t prev = (w == 0) ? (M - 1) : (w - 1);
                    B_mats[w].resize(dims[w] * dims[prev]);
                    for (size_t c = 0; c < dims[prev]; c++) {
                        for (size_t r = 0; r < dims[w]; r++) {
                            B_mats[w][c * dims[w] + r] = ((r == c) ? 0.35 : 0.0) + 0.04 * std::sin((double)(w * 7 + r * 3 + c));
                        }
                    }
                    B_ptrs[w] = B_mats[w].data();
                }

                std::vector<double> u_exact(tot), f(tot), u_tree(tot);
                for (size_t i = 0; i < tot; i++) {
                    u_exact[i] = std::cos(0.4 * (double)i + 0.3);
                }
                std::vector<size_t> offs(M + 1, 0);
                for (size_t w = 0; w < M; w++) {
                    offs[w + 1] = offs[w] + dims[w];
                }
                for (size_t w = 0; w < M; w++) {
                    const size_t prev = (w == 0) ? (M - 1) : (w - 1);
                    for (size_t r = 0; r < dims[w]; r++) {
                        double bu = 0.0;
                        for (size_t c = 0; c < dims[prev]; c++) {
                            bu += B_mats[w][c * dims[w] + r] * u_exact[offs[prev] + c];
                        }
                        f[offs[w] + r] = u_exact[offs[w] + r] - bu;
                    }
                }

                TWIST::Modulating::CyclicWindowTree tree;
                tree.buildAndFactor(M, dims.data(), B_ptrs.data());
                TWIST_TEST_CHECK(tree.isReady());
                tree.apply(f.data(), u_tree.data());
                double max_err = 0.0;
                for (size_t i = 0; i < tot; i++) {
                    max_err = std::max(max_err, std::abs(u_tree[i] - u_exact[i]));
                }
                fmt::println("CyclicWindowTree M={} exact err = {:.3e}", M, max_err);
                TWIST_TEST_CHECK(max_err < 1e-13);
            }

            // 2. TwoLevelTreePrecond & DirectTreePrecond on time-varying stiff ADR with adaptivity
            const size_t nt = 8;
            const size_t st = 3;
            const size_t M = 4;
            std::vector<TWIST::Modulating::SpatialSlice> slices(nt);
            std::vector<TWIST::Modulating::SparseDenseOutputOp> transfers(nt);
            std::vector<TWIST::Modulating::SubintervalCondenser> condensers(nt);
            std::vector<double> dtau(nt, 1.0 / (double)nt);
            std::vector<size_t> w_start(M), w_end(M);
            for (size_t w = 0; w < M; w++) {
                w_start[w] = (w * nt) / M;
                w_end[w] = ((w + 1) * nt) / M;
            }
            std::vector<double> grid_a = { 0.0, 0.25, 0.5, 0.75, 1.0 };
            std::vector<double> grid_b = { 0.0, 0.2, 0.45, 0.7, 0.85, 1.0 };
            diffusion_t diff = { { 0, Models::MFG_RD_D } };
            const double p[4] = { 0.85, 0.25, 2.0, 0.75 };
            const double T = 4.0;
            for (size_t n = 0; n < nt; n++) {
                const auto &g = (n % 2 == 0) ? grid_a : grid_b;
                slices[n].init(3, 3, g.size(), g.data(), Models::mfg_rd_func, Models::mfg_rd_fjac, Models::mfg_rd_pjac, diff, 2.0);
                slices[n].updateMassMatrices(p[0], p[3]);
            }
            size_t tot_stages = 0, W_end = 0;
            for (size_t n = 0; n < nt; n++) {
                tot_stages += st * slices[n].n_space;
            }
            for (size_t w = 0; w < M; w++) {
                W_end += slices[w_end[w] - 1].n_space;
            }
            std::vector<double> y_stages(tot_stages);
            for (size_t i = 0; i < tot_stages; i++) {
                y_stages[i] = 0.2 * std::sin(0.15 * (double)i);
            }

            size_t soff = 0;
            for (size_t n = 0; n < nt; n++) {
                const size_t prev = (n == 0) ? (nt - 1) : (n - 1);
                transfers[n].build(slices[prev], slices[n]);
                condensers[n].factor(&slices[n], st, &y_stages[soff], p, dtau[n] * T, true);
                soff += st * slices[n].n_space;
            }

            TWIST::Modulating::TwoLevelTreePrecond two_lvl;
            two_lvl.update(nt, M, w_start.data(), w_end.data(), slices.data(), st, y_stages.data(), dtau.data(), T, p, true);
            TWIST_TEST_CHECK(two_lvl.isReady());

            TWIST::Modulating::DirectTreePrecond dir_pc;
            dir_pc.update(nt, M, w_start.data(), w_end.data(), slices.data(), condensers.data(), transfers.data(), false);
            TWIST_TEST_CHECK(dir_pc.isReady());

            std::vector<double> r(W_end), z_tl(W_end), z_dir(W_end);
            for (size_t i = 0; i < W_end; i++) {
                r[i] = std::sin(0.27 * (double)i + 0.1);
            }
            two_lvl.apply(r.data(), z_tl.data());
            dir_pc.apply(r.data(), z_dir.data());

            std::vector<double> Az(W_end);
            std::vector<size_t> w_offs(M + 1, 0);
            for (size_t w = 0; w < M; w++) {
                w_offs[w + 1] = w_offs[w] + slices[w_end[w] - 1].n_space;
            }
            for (size_t w = 0; w < M; w++) {
                const size_t prev_w = (w == 0) ? (M - 1) : (w - 1);
                const size_t e_prev = w_end[prev_w] - 1;
                const size_t e = w_end[w] - 1;
                std::vector<double> cur(z_dir.begin() + (ptrdiff_t)w_offs[prev_w], z_dir.begin() + (ptrdiff_t)(w_offs[prev_w] + slices[e_prev].n_space));
                for (size_t n = w_start[w]; n < w_end[w]; n++) {
                    std::vector<double> nxt(slices[n].n_space);
                    condensers[n].applyCondensedC(cur.data(), transfers[n], nxt.data(), true, 1e-12);
                    cur.swap(nxt);
                }
                for (size_t i = 0; i < slices[e].n_space; i++) {
                    Az[w_offs[w] + i] = z_dir[w_offs[w] + i] - cur[i];
                }
            }
            double dir_res = 0.0, r_nrm = 0.0, tl_nrm = 0.0;
            for (size_t i = 0; i < W_end; i++) {
                dir_res += (Az[i] - r[i]) * (Az[i] - r[i]);
                r_nrm += r[i] * r[i];
                tl_nrm += z_tl[i] * z_tl[i];
            }
            const double rel_dir = std::sqrt(dir_res / r_nrm);
            fmt::println("DirectTreePrecond exact A_win res={:.3e}, ||z_two_lvl||={:.3e}", rel_dir, std::sqrt(tl_nrm));
            TWIST_TEST_CHECK(rel_dir < 1e-10);
            TWIST_TEST_CHECK(std::isfinite(tl_nrm) && tl_nrm > 0.0);

            // 3. Stage-tangent reconstruction matches applyCondensedCAllStages endpoints
            const size_t ns0 = slices[0].n_space;
            std::vector<double> prop_all(tot_stages, 0.0), x_end(W_end, 0.0);
            for (size_t i = 0; i < W_end; i++) {
                x_end[i] = std::cos(0.19 * (double)i);
            }
            condensers[0].applyCondensedCAllStages(x_end.data(), transfers[0], prop_all.data(), true, 1e-12);
            std::vector<double> c_end(ns0);
            condensers[0].applyCondensedC(x_end.data(), transfers[0], c_end.data(), true, 1e-12);
            double stg_end_err = 0.0;
            for (size_t i = 0; i < ns0; i++) {
                stg_end_err = std::max(stg_end_err, std::abs(prop_all[(st - 1) * ns0 + i] - c_end[i]));
            }
            fmt::println("applyCondensedCAllStages endpoint match err={:.3e}", stg_end_err);
            TWIST_TEST_CHECK(stg_end_err < 1e-12);
        }
    } // namespace

    TestSuite make_spacetime_solvers_suite()
    {
        return TestSuite{
            "spacetime_solvers",
            "Space-time subinterval condensers (DeltaJ, BGS-IRK, UMFPACK) and parallel/tree preconditioners",
            {
            { "factored_delta_j_condenser", test_factored_delta_j_condenser, false },
            { "parallel_precond_apply", test_parallel_precond_apply, false },
            { "bgs_irk_and_umfpack_condenser", test_bgs_irk_and_umfpack_condenser, false },
            { "coarse_tree_precond", test_coarse_tree_precond, false },
            },
        };
    }
} // namespace TWIST::Tests
