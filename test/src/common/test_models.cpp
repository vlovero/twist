#include "test_models.h"
#include "numpy_like.h"
#include "preprocess/lsoda.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace TWIST::Tests::Models
{
    void fhn_func_ode(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double w = z[1];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        out[0] = v * (v - alpha) * (1.0 - v) - w;
        out[1] = eps * (v - gamma * w);
    }

    void fhn_fjac_ode(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        // Row-major 2x2 Jacobian
        out[0] = -3.0 * v * v + 2.0 * (1.0 + alpha) * v - alpha;
        out[1] = -1.0;
        out[2] = eps;
        out[3] = -eps * gamma;
    }

    void fhn_func(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double r = z[1];
        const double w = z[2];
        const double c = p[0];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        const double sps = p[4];

        const double f1 = v * (v - alpha) * (1.0 - v) - w;
        const double f2 = eps * (v - gamma * w);

        out[0] = sps * r;
        out[1] = sps * (c * r - f1) / FHN_D;
        out[2] = sps * f2 / c;
    }

    void fhn_fjac(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        const double c = p[0];
        const double sps = p[4];

        const double df1_dv = -3.0 * v * v + 2.0 * (1.0 + alpha) * v - alpha;
        out[0] = 0.0;
        out[1] = sps;
        out[2] = 0.0;
        out[3] = -sps * df1_dv / FHN_D;
        out[4] = sps * c / FHN_D;
        out[5] = sps / FHN_D;
        out[6] = sps * eps / c;
        out[7] = 0.0;
        out[8] = -sps * eps * gamma / c;
    }

    void fhn_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double v = z[0];
        const double r = z[1];
        const double w = z[2];
        const double c = p[0];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        const double sps = p[4];

        const double f1 = v * (v - alpha) * (1.0 - v) - w;
        const double f2 = eps * (v - gamma * w);

        for (int i = 0; i < nparam; i++) {
            const int pid = pmask[i];
            if (pid == 0) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = sps * r / FHN_D;
                out[2 * nparam + i] = -sps * f2 / (c * c);
            }
            else if (pid == 1) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = sps * v * (1.0 - v) / FHN_D;
                out[2 * nparam + i] = 0.0;
            }
            else if (pid == 2) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = 0.0;
                out[2 * nparam + i] = -sps * eps * w / c;
            }
            else if (pid == 3) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = 0.0;
                out[2 * nparam + i] = sps * (v - gamma * w) / c;
            }
            else if (pid == 4) {
                out[0 * nparam + i] = r;
                out[1 * nparam + i] = (c * r - f1) / FHN_D;
                out[2 * nparam + i] = f2 / c;
            }
            else {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = 0.0;
                out[2 * nparam + i] = 0.0;
            }
        }
    }

    void fhn_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double v = z[0];
        const double c = p[0];
        const double alpha = p[1];
        const double gamma = p[2];
        const double eps = p[3];
        const double sps = p[4];
        const double df1_dv = -3.0 * v * v + 2.0 * (1.0 + alpha) * v - alpha;

        memset(out, 0, (size_t)nparam * 9 * sizeof(double));
        for (int i = 0; i < nparam; i++) {
            double *blk = &out[(size_t)i * 9];
            const int pid = pmask[i];
            if (pid == 0) {
                blk[4] = sps / FHN_D;
                blk[6] = -sps * eps / (c * c);
                blk[8] = sps * eps * gamma / (c * c);
            }
            else if (pid == 1) {
                blk[3] = -sps * (2.0 * v - 1.0) / FHN_D;
            }
            else if (pid == 2) {
                blk[8] = -sps * eps / c;
            }
            else if (pid == 3) {
                blk[6] = sps / c;
                blk[8] = -sps * gamma / c;
            }
            else if (pid == 4) {
                blk[1] = 1.0;
                blk[3] = -df1_dv / FHN_D;
                blk[4] = c / FHN_D;
                blk[5] = 1.0 / FHN_D;
                blk[6] = eps / c;
                blk[8] = -eps * gamma / c;
            }
        }
    }

    void fhn_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        const double v = z[0];
        const double alpha = p[1];
        const double sps = p[4];
        memset(out, 0, 9 * sizeof(double));
        out[3] = sps * (6.0 * v - 2.0 * (1.0 + alpha)) * vec[0] / FHN_D;
    }

    void generate_fhn_ode_pulse(const size_t Nx, const double tf_ode, const double *p, std::vector<double> &x_out, std::vector<double> &y_out)
    {
        const double L = 200.0;
        const size_t node = 2;
        x_out = linspace(0.0, L, Nx);
        std::vector<double> teval = linspace(0.0, tf_ode, Nx);
        y_out.resize(Nx * node);

        const double stim_time = 0.1 * tf_ode;
        const double stim_dur = 2.0;
        const double stim_amp = 0.4;
        auto fstim = [=](double tt, double *z, double *res, const void *) {
            fhn_func_ode(z, p, res);
            if ((stim_time <= tt) && (tt <= (stim_time + stim_dur))) {
                res[0] += stim_amp;
            }
        };
        const double rest_state[2] = { 0.0, 0.0 };
        double max_norms[3] = { std::numeric_limits<double>::infinity(), 0.0, 0.0 };
        lsoda::integrate<double>(fstim, rest_state, teval.data(), y_out.data(), 0.0, std::min(stim_dur, 0.5 * tf_ode / (double)(Nx - 1)), 0.0, 1e-8, 1e-8, node, Nx, max_norms, nullptr);
    }

    void mfg_rd_func(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double r = z[1];
        const double w = z[2];
        const double c = p[0];
        const double growth = p[1];
        const double omega = p[2];
        const double sps = p[3];

        const double n2 = v * v + w * w;
        const double f1 = growth * v - omega * w - n2 * v;
        const double f2 = omega * v + growth * w - n2 * w;

        out[0] = sps * r;
        out[1] = sps * (c * r - f1) / MFG_RD_D;
        out[2] = sps * f2 / c;
    }

    void mfg_rd_fjac(const double *z, const double *p, double *out)
    {
        const double v = z[0];
        const double w = z[2];
        const double c = p[0];
        const double growth = p[1];
        const double omega = p[2];
        const double sps = p[3];

        const double df1_dv = growth - 3.0 * v * v - w * w;
        const double df1_dw = -omega - 2.0 * v * w;
        const double df2_dv = omega - 2.0 * v * w;
        const double df2_dw = growth - v * v - 3.0 * w * w;

        // 3x3 row-major Jacobian
        out[0] = 0.0;
        out[1] = sps;
        out[2] = 0.0;
        out[3] = -sps * df1_dv / MFG_RD_D;
        out[4] = sps * c / MFG_RD_D;
        out[5] = -sps * df1_dw / MFG_RD_D;
        out[6] = sps * df2_dv / c;
        out[7] = 0.0;
        out[8] = sps * df2_dw / c;
    }

    void mfg_rd_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double v = z[0];
        const double r = z[1];
        const double w = z[2];
        const double c = p[0];
        const double growth = p[1];
        const double omega = p[2];
        const double sps = p[3];
        const double n2 = v * v + w * w;
        const double f1 = growth * v - omega * w - n2 * v;
        const double f2 = omega * v + growth * w - n2 * w;

        for (int i = 0; i < nparam; i++) {
            const int pid = pmask[i];
            if (pid == 0) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = sps * r / MFG_RD_D;
                out[2 * nparam + i] = -sps * f2 / (c * c);
            }
            else if (pid == 1) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = -sps * v / MFG_RD_D;
                out[2 * nparam + i] = sps * w / c;
            }
            else if (pid == 2) {
                out[0 * nparam + i] = 0.0;
                out[1 * nparam + i] = sps * w / MFG_RD_D;
                out[2 * nparam + i] = sps * v / c;
            }
            else {
                out[0 * nparam + i] = r;
                out[1 * nparam + i] = (c * r - f1) / MFG_RD_D;
                out[2 * nparam + i] = f2 / c;
            }
        }
    }
} // namespace TWIST::Tests::Models
