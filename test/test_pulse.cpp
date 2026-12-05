#include "cli/load.h"
#include "collocator.h"
#include "libloader.h"
#include "numpy_like.h"
#include "preprocess/radau_ivp_init.h"
#include "pulse/projection_bc.h"
#include "pulse/pulse_collocator.h"
#include "serialize.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fmt/core.h>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
    void require(bool cond, const std::string &msg)
    {
        if (!cond) {
            throw std::runtime_error("TEST FAILED: " + msg);
        }
    }

    // -------------------------------------------------------------------------
    // Model 1: 3D synthetic traveling-wave system with moving equilibrium,
    // quadratic nonlinearities, explicit parameter derivatives, and sps scaling.
    // p = [c, mu, gamma, sps], sps_idx = 3, node = 3
    // Equilibrium: yhat(mu) = [r(mu), 0, mu], r(mu) = 0.3*mu + 0.1*mu^2
    // -------------------------------------------------------------------------
    inline double m1_r(double mu) { return 0.3 * mu + 0.1 * mu * mu; }
    inline double m1_rp(double mu) { return 0.3 + 0.2 * mu; }

    void m1_func(const double *z, const double *p, double *out)
    {
        const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
        const double u = z[0] - m1_r(mu);
        const double w = z[1];
        const double v = z[2] - mu;
        out[0] = sps * w;
        out[1] = sps * (c * w + u + 0.4 * u * u - 0.5 * v + 0.3 * u * v);
        out[2] = sps * (-(1.08 + 0.2 * gamma + 0.1 * mu) * v + 0.4 * u + 0.2 * v * v - 0.15 * u * w);
    }

    void m1_fjac(const double *z, const double *p, double *out)
    {
        const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
        const double u = z[0] - m1_r(mu);
        const double w = z[1];
        const double v = z[2] - mu;
        out[0] = 0.0;
        out[1] = sps * 1.0;
        out[2] = 0.0;

        out[3] = sps * (1.0 + 0.8 * u + 0.3 * v);
        out[4] = sps * c;
        out[5] = sps * (-0.5 + 0.3 * u);

        out[6] = sps * (0.4 - 0.15 * w);
        out[7] = sps * (-0.15 * u);
        out[8] = sps * (-(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v);
    }

    void m1_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
        const double u = z[0] - m1_r(mu);
        const double w = z[1];
        const double v = z[2] - mu;
        const double rp = m1_rp(mu);
        for (int q = 0; q < nparam; q++) {
            const int pid = pmask[q];
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
            if (pid == 0) {
                d1 = sps * w;
            }
            else if (pid == 1) {
                d1 = sps * ((1.0 + 0.8 * u + 0.3 * v) * (-rp) + (-0.5 + 0.3 * u) * (-1.0));
                d2 = sps * ((0.4 - 0.15 * w) * (-rp) + (-(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v) * (-1.0) - 0.1 * v);
            }
            else if (pid == 2) {
                d2 = sps * (-0.2 * v);
            }
            else if (pid == 3) {
                d0 = w;
                d1 = c * w + u + 0.4 * u * u - 0.5 * v + 0.3 * u * v;
                d2 = -(1.08 + 0.2 * gamma + 0.1 * mu) * v + 0.4 * u + 0.2 * v * v - 0.15 * u * w;
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
            out[2 * nparam + q] = d2;
        }
    }

    void m1_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], mu = p[1], gamma = p[2], sps = p[3];
        const double u = z[0] - m1_r(mu);
        const double w = z[1];
        const double v = z[2] - mu;
        const double rp = m1_rp(mu);
        memset(out, 0, (size_t)nparam * 9 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 9];
            const int pid = pmask[q];
            if (pid == 0) {
                blk[4] = sps * 1.0;
            }
            else if (pid == 1) {
                blk[3] = sps * (0.8 * (-rp) + 0.3 * (-1.0));
                blk[5] = sps * (0.3 * (-rp));
                blk[7] = sps * (-0.15 * (-rp));
                blk[8] = sps * (0.4 * (-1.0) - 0.1);
            }
            else if (pid == 2) {
                blk[8] = sps * (-0.2);
            }
            else if (pid == 3) {
                blk[1] = 1.0;
                blk[3] = 1.0 + 0.8 * u + 0.3 * v;
                blk[4] = c;
                blk[5] = -0.5 + 0.3 * u;
                blk[6] = 0.4 - 0.15 * w;
                blk[7] = -0.15 * u;
                blk[8] = -(1.08 + 0.2 * gamma + 0.1 * mu) + 0.4 * v;
            }
        }
    }

    void m1_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        const double sps = p[3];
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = 0.0;

        out[3] = sps * (0.8 * vec[0] + 0.3 * vec[2]);
        out[4] = 0.0;
        out[5] = sps * (0.3 * vec[0]);

        out[6] = sps * (-0.15 * vec[1]);
        out[7] = sps * (-0.15 * vec[0]);
        out[8] = sps * (0.4 * vec[2]);
    }

    // -------------------------------------------------------------------------
    // Model 2: Complex-conjugate eigenvalue crossing family
    // p = [c, mu, sps], yhat = 0, node = 3
    // -------------------------------------------------------------------------
    void m2_fjac(const double *z, const double *p, double *out)
    {
        (void)z;
        const double c = p[0], mu = p[1], sps = p[2];
        out[0] = sps * (-1.0);
        out[1] = sps * (1.0 + 0.2 * mu);
        out[2] = sps * (0.3 + 0.15 * mu);
        out[3] = sps * mu;
        out[4] = sps * (-1.0);
        out[5] = sps * (0.2 - 0.1 * mu);
        out[6] = sps * (0.1 * mu);
        out[7] = 0.0;
        out[8] = sps * (1.5 + 0.1 * c);
    }

    void m2_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], mu = p[1], sps = p[2];
        for (int q = 0; q < nparam; q++) {
            const int pid = pmask[q];
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
            if (pid == 0) {
                d2 = sps * 0.1 * z[2];
            }
            else if (pid == 1) {
                d0 = sps * (0.2 * z[1] + 0.15 * z[2]);
                d1 = sps * (z[0] - 0.1 * z[2]);
                d2 = sps * 0.1 * z[0];
            }
            else if (pid == 2) {
                d0 = -z[0] + (1.0 + 0.2 * mu) * z[1] + (0.3 + 0.15 * mu) * z[2];
                d1 = mu * z[0] - z[1] + (0.2 - 0.1 * mu) * z[2];
                d2 = 0.1 * mu * z[0] + (1.5 + 0.1 * c) * z[2];
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
            out[2 * nparam + q] = d2;
        }
    }

    void m2_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        (void)z;
        const double c = p[0], mu = p[1], sps = p[2];
        memset(out, 0, (size_t)nparam * 9 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 9];
            const int pid = pmask[q];
            if (pid == 0) {
                blk[8] = sps * 0.1;
            }
            else if (pid == 1) {
                blk[1] = sps * 0.2;
                blk[2] = sps * 0.15;
                blk[3] = sps * 1.0;
                blk[5] = sps * (-0.1);
                blk[6] = sps * 0.1;
            }
            else if (pid == 2) {
                blk[0] = -1.0;
                blk[1] = 1.0 + 0.2 * mu;
                blk[2] = 0.3 + 0.15 * mu;
                blk[3] = mu;
                blk[4] = -1.0;
                blk[5] = 0.2 - 0.1 * mu;
                blk[6] = 0.1 * mu;
                blk[8] = 1.5 + 0.1 * c;
            }
        }
    }

    void m2_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        (void)p;
        (void)vec;
        memset(out, 0, 9 * sizeof(double));
    }

    // -------------------------------------------------------------------------
    // Model 3: Exact sech^2 homoclinic pulse with speed c_* = 0.7
    // p = [c, sps], sps_idx = 1, node = 2, yhat = [0, 0]
    // -------------------------------------------------------------------------
    void m3_func(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        out[0] = sps * z[1];
        out[1] = sps * (z[0] - 1.5 * z[0] * z[0] + (c - 0.7) * z[1]);
    }

    void m3_fjac(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        out[0] = 0.0;
        out[1] = sps * 1.0;
        out[2] = sps * (1.0 - 3.0 * z[0]);
        out[3] = sps * (c - 0.7);
    }

    void m3_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        for (int q = 0; q < nparam; q++) {
            if (pmask[q] == 0) {
                out[0 * nparam + q] = 0.0;
                out[1 * nparam + q] = sps * z[1];
            }
            else if (pmask[q] == 1) {
                out[0 * nparam + q] = z[1];
                out[1 * nparam + q] = z[0] - 1.5 * z[0] * z[0] + (c - 0.7) * z[1];
            }
            else {
                out[0 * nparam + q] = 0.0;
                out[1 * nparam + q] = 0.0;
            }
        }
    }

    void m3_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        memset(out, 0, (size_t)nparam * 4 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 4];
            if (pmask[q] == 0) {
                blk[3] = sps * 1.0;
            }
            else if (pmask[q] == 1) {
                blk[1] = 1.0;
                blk[2] = 1.0 - 3.0 * z[0];
                blk[3] = c - 0.7;
            }
        }
    }

    void m3_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        const double sps = p[1];
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = sps * (-3.0 * vec[0]);
        out[3] = 0.0;
    }

    // -------------------------------------------------------------------------
    // Model 5: 3D moving-equilibrium homoclinic branch
    // p = [c, mu, sps], sps_idx = 2, node = 3
    // yhat(mu) = [r(mu), 0, -mu], r(mu) = mu + 0.2*mu^2
    // Exact pulse: z0 = r(mu) + sech^2(xi/2), z1 = z0', z2 = -mu, c(mu) = 0.7 + 0.15*mu
    // -------------------------------------------------------------------------
    inline double m5_r(double mu) { return mu + 0.2 * mu * mu; }
    inline double m5_rp(double mu) { return 1.0 + 0.4 * mu; }

    void m5_func(const double *z, const double *p, double *out)
    {
        const double c = p[0], mu = p[1], sps = p[2];
        const double u = z[0] - m5_r(mu);
        const double w = z[1];
        const double v = z[2] + mu;
        out[0] = sps * w;
        out[1] = sps * (u - 1.5 * u * u + (c - (0.7 + 0.15 * mu)) * w + 0.1 * u * v);
        out[2] = sps * (-2.0 * v + 0.2 * v * v);
    }

    void m5_fjac(const double *z, const double *p, double *out)
    {
        const double c = p[0], mu = p[1], sps = p[2];
        const double u = z[0] - m5_r(mu);
        const double v = z[2] + mu;
        out[0] = 0.0;
        out[1] = sps * 1.0;
        out[2] = 0.0;

        out[3] = sps * (1.0 - 3.0 * u + 0.1 * v);
        out[4] = sps * (c - (0.7 + 0.15 * mu));
        out[5] = sps * (0.1 * u);

        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = sps * (-2.0 + 0.4 * v);
    }

    void m5_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], mu = p[1], sps = p[2];
        const double u = z[0] - m5_r(mu);
        const double w = z[1];
        const double v = z[2] + mu;
        const double rp = m5_rp(mu);
        for (int q = 0; q < nparam; q++) {
            const int pid = pmask[q];
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
            if (pid == 0) {
                d1 = sps * w;
            }
            else if (pid == 1) {
                d1 = sps * ((1.0 - 3.0 * u + 0.1 * v) * (-rp) - 0.15 * w + 0.1 * u * 1.0);
                d2 = sps * ((-2.0 + 0.4 * v) * 1.0);
            }
            else if (pid == 2) {
                d0 = w;
                d1 = u - 1.5 * u * u + (c - (0.7 + 0.15 * mu)) * w + 0.1 * u * v;
                d2 = -2.0 * v + 0.2 * v * v;
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
            out[2 * nparam + q] = d2;
        }
    }

    void m5_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], mu = p[1], sps = p[2];
        const double u = z[0] - m5_r(mu);
        const double v = z[2] + mu;
        const double rp = m5_rp(mu);
        memset(out, 0, (size_t)nparam * 9 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 9];
            const int pid = pmask[q];
            if (pid == 0) {
                blk[4] = sps * 1.0;
            }
            else if (pid == 1) {
                blk[3] = sps * (3.0 * rp + 0.1);
                blk[4] = sps * (-0.15);
                blk[5] = sps * (-0.1 * rp);
                blk[8] = sps * 0.4;
            }
            else if (pid == 2) {
                blk[1] = 1.0;
                blk[3] = 1.0 - 3.0 * u + 0.1 * v;
                blk[4] = c - (0.7 + 0.15 * mu);
                blk[5] = 0.1 * u;
                blk[8] = -2.0 + 0.4 * v;
            }
        }
    }

    void m5_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        const double sps = p[2];
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = 0.0;

        out[3] = sps * (-3.0 * vec[0] + 0.1 * vec[2]);
        out[4] = 0.0;
        out[5] = sps * (0.1 * vec[0]);

        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = sps * (0.4 * vec[2]);
    }

    // -------------------------------------------------------------------------
    // Model 6: Stiff 50x asymmetric tail traveling pulse
    // mu_u = 4.0 (left tail), mu_s = 0.08 (right tail), c_* = 0.7
    // p = [c, sps], sps_idx = 1, node = 3, yhat = [0, 0, 0]
    // -------------------------------------------------------------------------
    void m6_func(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], w = z[1], v = z[2];
        out[0] = sps * w;
        out[1] = sps * (16.0 * u - 24.0 * u * u + (c - 0.7) * w);
        out[2] = sps * (-0.08 * v + 0.5 * u - 0.5 * v * v);
    }

    void m6_fjac(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], v = z[2];
        out[0] = 0.0;
        out[1] = sps * 1.0;
        out[2] = 0.0;

        out[3] = sps * (16.0 - 48.0 * u);
        out[4] = sps * (c - 0.7);
        out[5] = 0.0;

        out[6] = sps * 0.5;
        out[7] = 0.0;
        out[8] = sps * (-0.08 - v);
    }

    void m6_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], w = z[1], v = z[2];
        for (int q = 0; q < nparam; q++) {
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
            if (pmask[q] == 0) {
                d1 = sps * w;
            }
            else if (pmask[q] == 1) {
                d0 = w;
                d1 = 16.0 * u - 24.0 * u * u + (c - 0.7) * w;
                d2 = -0.08 * v + 0.5 * u - 0.5 * v * v;
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
            out[2 * nparam + q] = d2;
        }
    }

    void m6_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], v = z[2];
        memset(out, 0, (size_t)nparam * 9 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 9];
            if (pmask[q] == 0) {
                blk[4] = sps * 1.0;
            }
            else if (pmask[q] == 1) {
                blk[1] = 1.0;
                blk[3] = 16.0 - 48.0 * u;
                blk[4] = c - 0.7;
                blk[6] = 0.5;
                blk[8] = -0.08 - v;
            }
        }
    }

    void m6_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        const double sps = p[1];
        memset(out, 0, 9 * sizeof(double));
        out[3] = sps * (-48.0 * vec[0]);
        out[8] = sps * (-vec[2]);
    }

    // -------------------------------------------------------------------------
    // Model 7: Saddle-focus with complex-conjugate oscillating right tail
    // eigenvalues at yhat=0: +1.0, -1.0, -0.25 +/- 1.5i (elliptical spiral), c_* = 0.7
    // p = [c, sps], sps_idx = 1, node = 4, yhat = [0, 0, 0, 0]
    // -------------------------------------------------------------------------
    void m7_func(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], w = z[1], v1 = z[2], v2 = z[3];
        out[0] = sps * w;
        out[1] = sps * (u - 1.5 * u * u + (c - 0.7) * w);
        out[2] = sps * (-0.25 * v1 - 6.0 * v2 + 0.6 * u - 0.1 * v1 * v1);
        out[3] = sps * (0.375 * v1 - 0.25 * v2);
    }

    void m7_fjac(const double *z, const double *p, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], v1 = z[2];
        memset(out, 0, 16 * sizeof(double));
        out[0 * 4 + 1] = sps * 1.0;
        out[1 * 4 + 0] = sps * (1.0 - 3.0 * u);
        out[1 * 4 + 1] = sps * (c - 0.7);
        out[2 * 4 + 0] = sps * 0.6;
        out[2 * 4 + 2] = sps * (-0.25 - 0.2 * v1);
        out[2 * 4 + 3] = sps * (-6.0);
        out[3 * 4 + 2] = sps * 0.375;
        out[3 * 4 + 3] = sps * (-0.25);
    }

    void m7_pjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], w = z[1], v1 = z[2], v2 = z[3];
        for (int q = 0; q < nparam; q++) {
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            if (pmask[q] == 0) {
                d1 = sps * w;
            }
            else if (pmask[q] == 1) {
                d0 = w;
                d1 = u - 1.5 * u * u + (c - 0.7) * w;
                d2 = -0.25 * v1 - 6.0 * v2 + 0.6 * u - 0.1 * v1 * v1;
                d3 = 0.375 * v1 - 0.25 * v2;
            }
            out[0 * nparam + q] = d0;
            out[1 * nparam + q] = d1;
            out[2 * nparam + q] = d2;
            out[3 * nparam + q] = d3;
        }
    }

    void m7_fpjac(const double *z, const double *p, const int *pmask, const int nparam, double *out)
    {
        const double c = p[0], sps = p[1];
        const double u = z[0], v1 = z[2];
        memset(out, 0, (size_t)nparam * 16 * sizeof(double));
        for (int q = 0; q < nparam; q++) {
            double *blk = &out[(size_t)q * 16];
            if (pmask[q] == 0) {
                blk[1 * 4 + 1] = sps * 1.0;
            }
            else if (pmask[q] == 1) {
                blk[0 * 4 + 1] = 1.0;
                blk[1 * 4 + 0] = 1.0 - 3.0 * u;
                blk[1 * 4 + 1] = c - 0.7;
                blk[2 * 4 + 0] = 0.6;
                blk[2 * 4 + 2] = -0.25 - 0.2 * v1;
                blk[2 * 4 + 3] = -6.0;
                blk[3 * 4 + 2] = 0.375;
                blk[3 * 4 + 3] = -0.25;
            }
        }
    }

    void m7_fhess_vec(const double *z, const double *p, const double *vec, double *out)
    {
        (void)z;
        const double sps = p[1];
        memset(out, 0, 16 * sizeof(double));
        out[1 * 4 + 0] = sps * (-3.0 * vec[0]);
        out[2 * 4 + 2] = sps * (-0.2 * vec[2]);
    }

    // Build a PulseCollocator initialized on nodal mesh t[i] via eval_xi(L*(tau-0.5), y)
    TWIST::PulseCollocator build_pulse_collocator(
        size_t ncol,
        func_t func,
        func_t fjac,
        pjac_t pjac,
        fpjac_t fpjac,
        fhess_vec_t fhess_vec,
        size_t node,
        size_t nnodes,
        size_t np,
        const double *p,
        double L0,
        const double *yhat_init,
        bool free_length,
        double eps0,
        double eps1,
        const std::function<void(double xi, double *y_ptr)> &eval_xi)
    {
        std::vector<double> t(nnodes);
        std::vector<double> y_nodal(nnodes * node, 0.0);
        const double L = 2.0 * L0 * p[np - 1];
        for (size_t i = 0; i < nnodes; i++) {
            t[i] = (double)i / (double)(nnodes - 1);
            eval_xi(L * (t[i] - 0.5), &y_nodal[i * node]);
        }
        return TWIST::PulseCollocator(
            ncol, func, fjac, pjac, fpjac, fhess_vec,
            node, nnodes, t.data(), y_nodal.data(), np, p, {}, L0, yhat_init, free_length, eps0, eps1);
    }

    // -------------------------------------------------------------------------
    // Test 1: Central FD vs Analytical Jacobian (ProjectionBCWorkspace & DEV::Matrix)
    // -------------------------------------------------------------------------
    void test_1_analytical_jacobian_vs_fd()
    {
        fmt::println("[Test 1] Analytical Jacobian (BC0, BC1, BCp, DEV::Matrix::gemv/solve) vs Central FD...");
        constexpr size_t node = 3;
        constexpr size_t np = 4;
        const double L0 = 5.0;
        double p[np] = { 1.2, 0.5, 0.4, 1.3 };
        const int pmask[3] = { 0, 1, 3 };
        const double y0[node] = { m1_r(p[1]) + 0.08, -0.05, p[1] + 0.04 };
        const double yn[node] = { m1_r(p[1]) - 0.06, 0.07, p[1] - 0.03 };

        TWIST::Pulse::ProjectionBCWorkspace ws;
        ws.reserve(node, 3);
        double yhat[node] = { 0.0, 0.0, 0.0 };
        require(ws.refineEquilibrium(m1_func, m1_fjac, p, yhat), "Test 1 refineEquilibrium failed");
        ws.evaluateSubspaces(m1_fjac, yhat, p, p[3]);
        ws.commitReferenceBases();

        double BCp[3 * node] = { 0 };
        double dyhat[3 * node] = { 0 };
        ws.computeLinearizationBCp(m1_fjac, m1_pjac, m1_fpjac, m1_fhess_vec, y0, yn, yhat, p, pmask, 3, 3, BCp, dyhat);

        // 1a. Verify isolated BCp via central FD of computeResidualBC while holding Q_ref fixed
        const double fd_h = 1e-6;
        double max_bcp_err = 0.0;
        for (int q = 0; q < 3; q++) {
            double pp[np], pm[np];
            memcpy(pp, p, sizeof(p));
            memcpy(pm, p, sizeof(p));
            pp[pmask[q]] += fd_h;
            pm[pmask[q]] -= fd_h;

            TWIST::Pulse::ProjectionBCWorkspace wsp = ws;
            double yp[node] = { yhat[0], yhat[1], yhat[2] };
            require(wsp.refineEquilibrium(m1_func, m1_fjac, pp, yp), "wsp refineEquilibrium");
            wsp.evaluateSubspaces(m1_fjac, yp, pp, pp[3]);
            double rp[node] = { 0 };
            wsp.computeResidualBC(y0, yn, yp, rp);

            TWIST::Pulse::ProjectionBCWorkspace wsm = ws;
            double ym[node] = { yhat[0], yhat[1], yhat[2] };
            require(wsm.refineEquilibrium(m1_func, m1_fjac, pm, ym), "wsm refineEquilibrium");
            wsm.evaluateSubspaces(m1_fjac, ym, pm, pm[3]);
            double rm[node] = { 0 };
            wsm.computeResidualBC(y0, yn, ym, rm);

            for (size_t i = 0; i < node; i++) {
                const double fd = (rp[i] - rm[i]) / (2.0 * fd_h);
                max_bcp_err = std::max(max_bcp_err, std::abs(BCp[q * node + i] - fd));
            }
        }
        fmt::println("  isolated ProjectionBC BCp max error vs central FD : {:.3e}", max_bcp_err);
        require(max_bcp_err < 1e-9, fmt::format("ProjectionBC BCp mismatch: {:.3e}", max_bcp_err));

        // 1b. Verify full PulseCollocator DEV::Matrix::gemv (nparam=2 solve mode) vs central FD
        constexpr size_t ncol = 6;
        constexpr size_t nnodes = 12;
        TWIST::PulseCollocator col = build_pulse_collocator(
            ncol, m1_func, m1_fjac, m1_pjac, m1_fpjac, m1_fhess_vec,
            node, nnodes, np, p, L0, yhat, true, 0.0, 0.0,
            [&](double xi, double *dst) {
                dst[0] = m1_r(p[1]) + 0.1 * std::exp(-0.2 * xi * xi) + 0.05 * std::sin(0.3 * xi);
                dst[1] = 0.04 * std::cos(0.4 * xi);
                dst[2] = p[1] + 0.06 * std::tanh(0.25 * xi);
            });
        col.setContinuationParameter(1);
        col.updatePulseJacobianColmat();
        const size_t N = col.NUnknowns();
        const size_t nvar = N + 2;

        std::mt19937_64 rng(42);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::vector<double> x(nvar), r_mat(nvar, 0.0), r_p(nvar, 0.0), r_m(nvar, 0.0), yp_tmp(nvar, 0.0);
        for (size_t i = 0; i < nvar; i++) {
            x[i] = dist(rng);
        }
        col.pulseJacobianGemv(0.0, r_mat.data(), 1.0, x.data());

        double max_gemv_err = 0.0;
        {
            const double h = 1e-6;
            TWIST::PulseCollocator colp(col), colm(col);
            colp.p()[col.pmask()[0]] += h * x[N];
            colp.p()[col.pmask()[1]] += h * x[N + 1];
            colm.p()[col.pmask()[0]] -= h * x[N];
            colm.p()[col.pmask()[1]] -= h * x[N + 1];
            for (size_t i = 0; i < N; i++) {
                colp.y()[i] += h * x[i];
                colm.y()[i] -= h * x[i];
            }
            colp.updatePulseJacobianColmat();
            colm.updatePulseJacobianColmat();
            colp.evaluatePulseResidual(r_p.data(), yp_tmp.data());
            colm.evaluatePulseResidual(r_m.data(), yp_tmp.data());
            for (size_t i = 0; i < nvar; i++) {
                const double fd = (r_p[i] - r_m[i]) / (2.0 * h);
                max_gemv_err = std::max(max_gemv_err, std::abs(r_mat[i] - fd));
            }
        }
        fmt::println("  DEV::Matrix::gemv (solve) max error vs FD       : {:.3e}", max_gemv_err);
        require(max_gemv_err < 1e-8, fmt::format("DEV::Matrix::gemv mismatch: {:.3e}", max_gemv_err));

        // 1b-solve. Check DEV::Matrix::solve at nparam=2 as well
        {
            std::vector<double> rhs2(nvar), sol2(nvar), res2(nvar);
            for (size_t i = 0; i < nvar; i++) {
                rhs2[i] = dist(rng);
            }
            col.pulseJacobianSolve(rhs2.data(), sol2.data());
            memcpy(res2.data(), rhs2.data(), nvar * sizeof(double));
            col.pulseJacobianGemv(1.0, res2.data(), -1.0, sol2.data());
            const double berr2 = norminf(res2.data(), nvar) / (1.0 + norminf(rhs2.data(), nvar));
            fmt::println("  DEV::Matrix::solve (nparam=2) rel backward err  : {:.3e}", berr2);
        }

        // 1c. Test moving-parameter column (mu) in full continuation matrix (nparam=3)
        col.generateNullspace();
        const size_t nvar3 = N + 3;
        std::vector<double> x3(nvar3), mat3(nvar3, 0.0), rp3(nvar3, 0.0), rm3(nvar3, 0.0), yp3(nvar3, 0.0);
        for (size_t i = 0; i < nvar3; i++) {
            x3[i] = dist(rng);
        }
        x3[N + 2] = 1.0; // excite continuation parameter mu column
        col.updatePulseJacobianColmat(col.nullspace());
        {
            std::vector<double> ns_chk(nvar3, 0.0);
            col.pulseJacobianGemv(0.0, ns_chk.data(), 1.0, col.nullspace());
            fmt::println("  nullspace check: ||J*v||_inf (0..nvar3-2) = {:.3e}, last = {:.3e}",
                norminf(ns_chk.data(), nvar3 - 1), ns_chk[nvar3 - 1]);
        }
        col.pulseJacobianGemv(0.0, mat3.data(), 1.0, x3.data());
        {
            const double h = 1e-6;
            TWIST::PulseCollocator cp(col), cm(col);
            for (int q = 0; q < 3; q++) {
                cp.p()[col.pmask()[q]] += h * x3[N + q];
                cm.p()[col.pmask()[q]] -= h * x3[N + q];
            }
            for (size_t i = 0; i < N; i++) {
                cp.y()[i] += h * x3[i];
                cm.y()[i] -= h * x3[i];
            }
            cp.updatePulseJacobianColmat(col.nullspace());
            cm.updatePulseJacobianColmat(col.nullspace());
            cp.evaluatePulseResidual(rp3.data(), yp3.data());
            cm.evaluatePulseResidual(rm3.data(), yp3.data());
            double max_cont_err = 0.0;
            for (size_t i = 0; i < nvar3 - 1; i++) {
                const double fd = (rp3[i] - rm3[i]) / (2.0 * h);
                max_cont_err = std::max(max_cont_err, std::abs(mat3[i] - fd));
            }
            fmt::println("  DEV::Matrix::gemv (cont mu) max error vs FD     : {:.3e}", max_cont_err);
            require(max_cont_err < 1e-8, fmt::format("cont mu DEV::Matrix mismatch: {:.3e}", max_cont_err));
        }

        // 1d. DEV::Matrix::solve backward error
        std::vector<double> rhs(nvar3), sol(nvar3), res(nvar3);
        for (size_t i = 0; i < nvar3; i++) {
            rhs[i] = dist(rng);
        }
        col.pulseJacobianSolve(rhs.data(), sol.data());
        memcpy(res.data(), rhs.data(), nvar3 * sizeof(double));
        col.pulseJacobianGemv(1.0, res.data(), -1.0, sol.data());
        const double berr = norminf(res.data(), nvar3) / (1.0 + norminf(rhs.data(), nvar3));
        fmt::println("  DEV::Matrix::solve (nparam=3) rel backward err  : {:.3e}", berr);
        require(berr < 1e-13, fmt::format("DEV::Matrix::solve backward error too large: {:.3e}", berr));
    }

    // -------------------------------------------------------------------------
    // Test 2: Smoothness across real-to-complex-conjugate eigenvalue crossing
    // -------------------------------------------------------------------------
    void test_2_complex_conjugate_crossing()
    {
        fmt::println("[Test 2] Smoothness of Qs(mu) & dQs/dmu across real <-> complex-conjugate crossing...");
        constexpr size_t node = 3;
        constexpr size_t np = 3;
        const double yhat[node] = { 0.0, 0.0, 0.0 };
        const double mus[5] = { -0.2, -0.05, 0.0, 0.05, 0.2 };

        TWIST::Pulse::ProjectionBCWorkspace ws_anchor;
        ws_anchor.reserve(node, 1);
        double p0[np] = { 0.3, mus[0], 1.1 };
        ws_anchor.evaluateSubspaces(m2_fjac, yhat, p0, p0[2]);
        ws_anchor.commitReferenceBases();
        require(ws_anchor.m_ns == 2 && ws_anchor.m_nu == 1, "Test 2 expected ns=2, nu=1");

        const int pmask[1] = { 1 };
        const double fd_h = 1e-6;
        double max_inv_res = 0.0;
        double max_deriv_err = 0.0;

        for (double mu : mus) {
            double p[np] = { 0.3, mu, 1.1 };
            TWIST::Pulse::ProjectionBCWorkspace ws = ws_anchor;
            ws.evaluateSubspaces(m2_fjac, yhat, p, p[2]);

            double B_col[9];
            m2_fjac(yhat, p, B_col);
            for (int r = 0; r < 9; r++) {
                B_col[r] /= p[2];
            }
            // Note: fjac row-major A is col-major B = A^T; compute (I - Qs Qs^T) (B Qs)
            double BQs[6] = { 0 };
            for (int c = 0; c < 2; c++) {
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        BQs[c * 3 + i] += B_col[j * 3 + i] * ws.m_Qs[c * 3 + j];
                    }
                }
            }
            for (int c = 0; c < 2; c++) {
                double p0c = 0.0, p1c = 0.0;
                for (int i = 0; i < 3; i++) {
                    p0c += ws.m_Qs[0 * 3 + i] * BQs[c * 3 + i];
                    p1c += ws.m_Qs[1 * 3 + i] * BQs[c * 3 + i];
                }
                for (int i = 0; i < 3; i++) {
                    const double rem = BQs[c * 3 + i] - p0c * ws.m_Qs[0 * 3 + i] - p1c * ws.m_Qs[1 * 3 + i];
                    max_inv_res = std::max(max_inv_res, std::abs(rem));
                }
            }

            for (int j = 0; j < 3; j++) {
                double y0[3] = { 0.0, 0.0, 0.0 };
                double yn[3] = { 0.0, 0.0, 0.0 };
                y0[j] = 1.0;
                yn[j] = 1.0;

                double BCp[3] = { 0 }, dyhat[3] = { 0 };
                ws.computeLinearizationBCp(m2_fjac, m2_pjac, m2_fpjac, m2_fhess_vec, y0, yn, yhat, p, pmask, 1, 2, BCp, dyhat);

                double pp[np] = { 0.3, mu + fd_h, 1.1 };
                double pm[np] = { 0.3, mu - fd_h, 1.1 };
                TWIST::Pulse::ProjectionBCWorkspace wsp = ws_anchor;
                TWIST::Pulse::ProjectionBCWorkspace wsm = ws_anchor;
                wsp.evaluateSubspaces(m2_fjac, yhat, pp, pp[2]);
                wsm.evaluateSubspaces(m2_fjac, yhat, pm, pm[2]);
                double rp[3] = { 0 }, rm[3] = { 0 };
                wsp.computeResidualBC(y0, yn, yhat, rp);
                wsm.computeResidualBC(y0, yn, yhat, rm);

                for (size_t k = 0; k < 3; k++) {
                    const double fd = (rp[k] - rm[k]) / (2.0 * fd_h);
                    max_deriv_err = std::max(max_deriv_err, std::abs(BCp[k] - fd));
                }
            }
        }
        fmt::println("  invariant subspace max residual                 : {:.3e}", max_inv_res);
        fmt::println("  d(Qs, Qu)/dmu max error across crossing vs FD   : {:.3e}", max_deriv_err);
        require(max_inv_res < 1e-13, fmt::format("Subspace invariance failed: {:.3e}", max_inv_res));
        require(max_deriv_err < 1e-9, fmt::format("Complex-conjugate crossing smoothness failed: {:.3e}", max_deriv_err));
    }

    // -------------------------------------------------------------------------
    // Test 3: Closed-form sech^2 analytical homoclinic pulse
    // -------------------------------------------------------------------------
    void test_3_exact_sech2_pulse()
    {
        fmt::println("[Test 3] Exact sech^2 analytical homoclinic pulse...");
        constexpr size_t node = 2;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 41;
        const double L0 = 18.0; // L = 36
        const double c_exact = 0.7;

        auto exact_sech2 = [](double xi, double *dst) {
            const double ch = std::cosh(0.5 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(0.5 * xi);
            dst[0] = s2;
            dst[1] = -th * s2;
        };

        const double yhat_init[node] = { 0.0, 0.0 };
        double p_fixed[np] = { 0.62, 1.0 };

        TWIST::PulseCollocator col = build_pulse_collocator(
            ncol, m3_func, m3_fjac, m3_pjac, m3_fpjac, m3_fhess_vec,
            node, nnodes, np, p_fixed, L0, yhat_init, false, 0.0, 0.0,
            [&](double xi, double *dst) {
                exact_sech2(xi, dst);
                dst[0] *= 0.90;
                dst[1] *= 0.90;
            });

        require(!col.solveWithAdaptation(2, 1e-12, 20, 150, 1e-13, std::pow(0.5, 15), 50, false), "Test 3 Fixed-L solve failed");

        std::vector<double> res(col.NUnknowns() + 1, 0.0);
        std::vector<double> yp_tmp(col.NUnknowns() + 1, 0.0);
        col.evaluatePulseResidual(res.data(), yp_tmp.data());
        const double rnorm = norm2(res.data(), col.NUnknowns() + 1);
        const double c_err = std::abs(col.waveSpeed() - c_exact);

        // Find pulse peak tau_peak via bisection where z_1(tau) == 0 near 0.5
        double tau_lo = 0.45, tau_hi = 0.55;
        for (int it = 0; it < 50; it++) {
            const double mid = 0.5 * (tau_lo + tau_hi);
            double val[2];
            col.denseOutput(&mid, 1, val);
            if (val[1] > 0.0) {
                tau_lo = mid;
            }
            else {
                tau_hi = mid;
            }
        }
        const double xi_shift = (0.5 * (tau_lo + tau_hi) - 0.5) * (2.0 * L0);

        const size_t ncheck = 200;
        std::vector<double> tout(ncheck), yout(ncheck * node);
        for (size_t i = 0; i < ncheck; i++) {
            tout[i] = (double)i / (double)(ncheck - 1);
        }
        col.denseOutput(tout.data(), ncheck, yout.data());
        double max_prof_err = 0.0;
        for (size_t i = 0; i < ncheck; i++) {
            const double xi = (tout[i] - 0.5) * (2.0 * L0) - xi_shift;
            double ex[2];
            exact_sech2(xi, ex);
            max_prof_err = std::max(max_prof_err, std::abs(yout[i * 2 + 0] - ex[0]));
        }

        fmt::println("  Fixed-L ||F||_2 = {:.3e}, |c - 0.7| = {:.3e}, max |u - sech^2| = {:.3e} (shift={:.3e})",
            rnorm, c_err, max_prof_err, xi_shift);
        require(rnorm < 1e-12, fmt::format("Test 3 residual too large: {:.3e}", rnorm));
        require(c_err < 1e-11, fmt::format("Test 3 wave speed error too large: {:.3e}", c_err));
        require(max_prof_err < 1e-11, fmt::format("Test 3 profile error too large: {:.3e}", max_prof_err));

        // Free-L solve check
        double ex0[2], ex1[2];
        exact_sech2(-L0, ex0);
        exact_sech2(+L0, ex1);
        const double eps0_ex = std::hypot(ex0[0], ex0[1]);
        const double eps1_ex = std::hypot(ex1[0], ex1[1]);
        double p_fl[np] = { 0.65, 1.03 };
        TWIST::PulseCollocator col_fl = build_pulse_collocator(
            ncol, m3_func, m3_fjac, m3_pjac, m3_fpjac, m3_fhess_vec,
            node, nnodes, np, p_fl, L0, yhat_init, true, eps0_ex, eps1_ex, exact_sech2);
        require(!col_fl.solveWithAdaptation(1, 1e-12, 20, 150, 1e-13, std::pow(0.5, 15), 50, false), "Test 3 Free-L solve failed");
        double d0 = 0.0, d1 = 0.0;
        col_fl.endpointDistances(d0, d1);
        fmt::println("  Free-L sech^2: |c - 0.7| = {:.3e}, |sps - 1| = {:.3e}, |d0 - eps0| = {:.3e}",
            std::abs(col_fl.waveSpeed() - c_exact), std::abs(col_fl.p()[1] - 1.0), std::abs(d0 - eps0_ex));
        require(std::abs(col_fl.waveSpeed() - c_exact) < 1e-11, "Free-L sech^2 speed error");
        require(std::abs(col_fl.p()[1] - 1.0) < 1e-7, "Free-L sech^2 sps recovery error");

        // Unbordered spectrum pencil check on Free-L sech^2 pulse
        {
            const size_t N = col_fl.NUnknowns();
            double *A = nullptr, *B = nullptr;
            const int N_pencil = col_fl.setupABPencilForSpectrum(&A, &B, false);
            require((size_t)N_pencil == N, fmt::format("sech^2 spectrum pencil size {} != N {}", N_pencil, N));

            const double fd_h = 1e-6;
            const size_t res_len = N + 2;
            TWIST::PulseCollocator cp(col_fl), cm(col_fl);
            std::vector<double> rp(res_len, 0.0), rm(res_len, 0.0), yp_tmp(res_len, 0.0);
            double max_A_err = 0.0;
            for (size_t c = 0; c < N; c++) {
                const double y0c = col_fl.y()[c];
                cp.y()[c] = y0c + fd_h;
                cm.y()[c] = y0c - fd_h;
                cp.evaluatePulseResidual(rp.data(), yp_tmp.data());
                cm.evaluatePulseResidual(rm.data(), yp_tmp.data());
                cp.y()[c] = y0c;
                cm.y()[c] = y0c;
                for (size_t r = 0; r < N - node; r++) {
                    const double fd = (rp[r] - rm[r]) / (2.0 * fd_h);
                    max_A_err = std::max(max_A_err, std::abs(A[r * N + c] - fd));
                }
                for (size_t j = 0; j < node; j++) {
                    const size_t r = N - node + j;
                    const double expected = (c == j) ? 1.0 : ((c == N - node + j) ? -1.0 : 0.0);
                    max_A_err = std::max(max_A_err, std::abs(A[r * N + c] - expected));
                }
            }
            double max_B_bc = 0.0;
            for (size_t r = N - node; r < N; r++) {
                for (size_t c = 0; c < N; c++) {
                    max_B_bc = std::max(max_B_bc, std::abs(B[r * N + c]));
                }
            }
            fmt::println("  Free-L sech^2 spectrum pencil: N={}, max |A - FD| = {:.3e}, max |B_bc| = {:.3e}",
                N_pencil, max_A_err, max_B_bc);
            require(max_A_err < 1e-10, fmt::format("sech^2 spectrum pencil A vs FD mismatch: {:.3e}", max_A_err));
            require(max_B_bc == 0.0, fmt::format("sech^2 spectrum pencil B boundary rows non-zero: {:.3e}", max_B_bc));
            free(A);
            free(B);
        }
    }

    // -------------------------------------------------------------------------
    // Test 5: Moving-equilibrium continuation
    // -------------------------------------------------------------------------
    void test_5_moving_equilibrium_continuation()
    {
        fmt::println("[Test 5] Moving-equilibrium continuation...");
        constexpr size_t node = 3;
        constexpr size_t np = 3;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 35;
        const double L0 = 15.0; // L = 30
        const double mu0 = 0.0;

        auto eval_m5 = [&](double xi, double *dst) {
            const double ch = std::cosh(0.5 * xi);
            const double s2 = 1.0 / (ch * ch);
            const double th = std::tanh(0.5 * xi);
            dst[0] = m5_r(mu0) + s2;
            dst[1] = -th * s2;
            dst[2] = -mu0;
        };

        double yhat_init[node] = { 0.0, 0.0, 0.0 };
        double p[np] = { 0.7, mu0, 1.0 };

        TWIST::PulseCollocator col = build_pulse_collocator(
            ncol, m5_func, m5_fjac, m5_pjac, m5_fpjac, m5_fhess_vec,
            node, nnodes, np, p, L0, yhat_init, true, 1e-4, 1e-4, eval_m5);

        require(!col.solveWithAdaptation(1, 1e-11, 20, 150, 1e-12, std::pow(0.5, 15), 50, false), "Test 5 init solve failed");

        TWIST::ContinuationBounds b{ 0.1, 1e-6, 0.25, -0.05, 0.65, 1e-11, 20, 150, true };
        const std::string out_dir = "/tmp/twist_test_pulse_m5";
        std::filesystem::create_directories(out_dir);
        TWIST::pulse_continuation_work_loop(col, 1, b, 20, "m5", "default", "mu", "test", out_dir, true, false);

        const std::string out_h5 = out_dir + "/m5-default-mu-test.h5";
        require(std::filesystem::exists(out_h5), "Test 5 output HDF5 missing");
        H5::H5File h5(out_h5, H5F_ACC_RDONLY);
        const int nsol = get_number_of_solutions(h5);
        fmt::println("  continued {} steps along moving equilibrium branch", nsol);
        require(nsol >= 5, "Test 5 continuation took too few steps");

        double max_yhat_err = 0.0;
        double max_c_err = 0.0;
        double max_res = 0.0;
        for (int i = 0; i < nsol; i++) {
            H5::Group sg = h5.openGroup(fmt::format("{}", i));
            size_t nnodes_i = 0, pdim = 0, sdim = 0, ydim = 0, tdim = 0;
            double *pv = nullptr, *sv = nullptr, *yv = nullptr, *tv = nullptr;
            double dom_len = 0.0;
            deserialize(sg, "nnodes", nnodes_i);
            deserialize(sg, "p", pv, pdim);
            deserialize(sg, "state_curr", sv, sdim);
            deserialize(sg, "yhat", yv, ydim);
            deserialize(sg, "t", tv, tdim);
            deserialize(sg, "domain_length", dom_len);

            const double mu = pv[1];
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[0] - m5_r(mu)));
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[1]));
            max_yhat_err = std::max(max_yhat_err, std::abs(yv[2] + mu));
            max_c_err = std::max(max_c_err, std::abs(pv[0] - (0.7 + 0.15 * mu)));

            // Extract nodal values from state_curr and evaluate residual with exact serialized y_curr
            const size_t N_y_i = (nnodes_i - 1) * (ncol + 1) * node + node;
            std::vector<double> y_nodal(nnodes_i * node, 0.0);
            for (size_t k = 0; k < nnodes_i; k++) {
                memcpy(&y_nodal[k * node], &sv[k * (ncol + 1) * node], node * sizeof(double));
            }
            TWIST::PulseCollocator eval_col(
                ncol, m5_func, m5_fjac, m5_pjac, m5_fpjac, m5_fhess_vec,
                node, nnodes_i, tv, y_nodal.data(), np, pv,
                {}, dom_len / (2.0 * pv[2]), yv,
                true, 1e-4, 1e-4);
            memcpy(eval_col.y(), sv, N_y_i * sizeof(double));
            memcpy(eval_col.yprev(), sv, N_y_i * sizeof(double));
            std::vector<double> r(eval_col.NUnknowns() + 2, 0.0), ypt(eval_col.NUnknowns() + 2, 0.0);
            eval_col.evaluatePulseResidual(r.data(), ypt.data());
            max_res = std::max(max_res, norm2(r.data(), eval_col.NUnknowns() + 2));

            free(pv);
            free(sv);
            free(yv);
            free(tv);
        }
        fmt::println("  max |yhat - exact| = {:.3e}, max |c - c_exact(mu)| = {:.3e}, max ||F||_2 = {:.3e}",
            max_yhat_err, max_c_err, max_res);
        require(max_yhat_err < 1e-12, "Test 5 equilibrium tracking failed");
        require(max_c_err < 1e-9, "Test 5 moving-equilibrium wave speed error");
        require(max_res < 1e-11, "Test 5 residual error after HDF5 reload");
        std::filesystem::remove_all(out_dir);
    }

    // -------------------------------------------------------------------------
    // Test 4: Compiled FitzHugh-Nagumo (fhn.json) solve, continuation,
    // HDF5 round-trip, large-L periodic limit check, and Newton-step benchmark.
    // -------------------------------------------------------------------------
    void test_4_compiled_fhn_and_perf()
    {
        const std::string fhn_spec = "example_models/fhn.json";
        const std::string fhn_h5 = ".cache/continuation_data/fhn-default-sps-latest.h5";
        if (!std::filesystem::exists(fhn_spec) || !std::filesystem::exists(fhn_h5)) {
            fmt::println("[Test 4] SKIPPED (run from repo root with prebuilt fhn continuation data)");
            return;
        }

        fmt::println("[Test 4] Compiled FHN solve, Free-L continuation, HDF5 round-trip, and large-L limit...");
        void *lib = nullptr;
        H5::H5File h5_in(fhn_h5, H5F_ACC_RDONLY);
        size_t np_fhn = 0;
        {
            H5::Group basic = h5_in.openGroup("basic_info");
            deserialize(basic, "np", np_fhn);
        }
        const int n_in = get_number_of_solutions(h5_in);
        const size_t ncol_in = extract_nstages(h5_in);
        TWIST::Collocator periodic = load_collocator_from_h5data_and_index(h5_in, n_in - 1, ncol_in, &lib);
        fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
        fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
        require(fpjac != nullptr && fhess_vec != nullptr, "fhn.so missing fpjac/fhess_vec symbols");

        const size_t node = periodic.getNode();
        std::vector<double> yhat(node, 0.0);

        // Compare against large-L periodic solution speed at index -1
        require(!periodic.solveWithAdaptation(1, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "Periodic FHN solve failed");
        const double c_periodic = periodic.waveSpeed();
        const double L_periodic = periodic.spatialPeriod();

        const double eps = 1e-5;
        TWIST::PulseCollocator pulse(periodic, fpjac, fhess_vec, yhat.data(), true, eps, eps, true);
        pulse.setLibHandle(lib);
        periodic.clearLibHandle();

        require(pulse.prepareFreeLengthTarget(eps, eps, 1e-13, std::pow(0.5, 15), 50, false), "FHN prepareFreeLengthTarget failed");
        require(!pulse.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false), "FHN pulse solve failed");
        std::vector<double> res(pulse.NUnknowns() + 2, 0.0), ypt(pulse.NUnknowns() + 2, 0.0);
        pulse.evaluatePulseResidual(res.data(), ypt.data());
        const double rnorm = norm2(res.data(), pulse.NUnknowns() + 2);
        double d0 = 0.0, d1 = 0.0;
        pulse.endpointDistances(d0, d1);
        const double c_diff = std::abs(pulse.waveSpeed() - c_periodic);
        fmt::println("  FHN periodic L={:.3f}, c_per={:.12f}; pulse L={:.3f}, c_pulse={:.12f}, |dc|={:.3e}",
            L_periodic, c_periodic, pulse.spatialPeriod(), pulse.waveSpeed(), c_diff);
        fmt::println("  FHN ||F||_2 = {:.3e}, |eps0-1e-5| = {:.3e}, |eps1-1e-5| = {:.3e}",
            rnorm, std::abs(d0 - eps), std::abs(d1 - eps));
        require(rnorm < 1e-12, fmt::format("FHN pulse residual too large: {:.3e}", rnorm));
        require(std::abs(d0 - eps) < 1e-12 && std::abs(d1 - eps) < 1e-12, "FHN endpoint distance mismatch");
        require(c_diff < 1e-9, fmt::format("FHN pulse vs large-L periodic wave speed mismatch: {:.3e}", c_diff));

        // Spectrum comparison: FHN PulseCollocator vs large-L periodic Collocator
        {
            const size_t N_pulse = pulse.NUnknowns();
            double *A_fhn = nullptr, *B_fhn = nullptr;
            const int N_pencil = pulse.setupABPencilForSpectrum(&A_fhn, &B_fhn, false);
            require((size_t)N_pencil == N_pulse, "FHN pulse spectrum pencil size mismatch");

            std::mt19937_64 rng_spec(123);
            std::uniform_real_distribution<double> dist_spec(-1.0, 1.0);
            std::vector<double> xv(N_pulse), Ax(N_pulse, 0.0);
            for (size_t i = 0; i < N_pulse; i++) {
                xv[i] = dist_spec(rng_spec);
            }
            for (size_t r = 0; r < N_pulse; r++) {
                double acc = 0.0;
                for (size_t c = 0; c < N_pulse; c++) {
                    acc += A_fhn[r * N_pulse + c] * xv[c];
                }
                Ax[r] = acc;
            }
            {
                const double fd_h = 1e-6;
                TWIST::PulseCollocator pp(pulse), pm(pulse);
                for (size_t i = 0; i < N_pulse; i++) {
                    pp.y()[i] += fd_h * xv[i];
                    pm.y()[i] -= fd_h * xv[i];
                }
                std::vector<double> rp(N_pulse + 2, 0.0), rm(N_pulse + 2, 0.0), ypt_fd(N_pulse + 2, 0.0);
                pp.evaluatePulseResidual(rp.data(), ypt_fd.data());
                pm.evaluatePulseResidual(rm.data(), ypt_fd.data());
                double max_fd_err = 0.0;
                for (size_t r = 0; r < N_pulse - node; r++) {
                    const double fd = (rp[r] - rm[r]) / (2.0 * fd_h);
                    max_fd_err = std::max(max_fd_err, std::abs(Ax[r] - fd));
                }
                for (size_t j = 0; j < node; j++) {
                    const double expected = xv[j] - xv[N_pulse - node + j];
                    max_fd_err = std::max(max_fd_err, std::abs(Ax[N_pulse - node + j] - expected));
                }
                fmt::println("  FHN unbordered spectrum A*x vs FD+periodic-BC max error: {:.3e}", max_fd_err);
                require(max_fd_err < 1e-9, fmt::format("FHN spectrum pencil A vs FD+periodic-BC mismatch: {:.3e}", max_fd_err));
            }

            double max_B_bc = 0.0;
            for (size_t r = N_pulse - node; r < N_pulse; r++) {
                for (size_t c = 0; c < N_pulse; c++) {
                    max_B_bc = std::max(max_B_bc, std::abs(B_fhn[r * N_pulse + c]));
                }
            }
            require(max_B_bc == 0.0, "FHN spectrum pencil B boundary rows non-zero");
            free(A_fhn);
            free(B_fhn);

            auto extract_sorted_eigs = [](const std::vector<double> &ar, const std::vector<double> &ai, const std::vector<double> &bt) {
                const size_t n = ar.size();
                const double thresh = (double)n * std::numeric_limits<double>::epsilon();
                std::vector<std::complex<double>> eigs;
                eigs.reserve(n);
                for (size_t i = 0; i < n; i++) {
                    if (std::abs(bt[i]) <= thresh) {
                        continue;
                    }
                    const double re = ar[i] / bt[i];
                    const double im = ai[i] / bt[i];
                    if (std::isfinite(re) && std::isfinite(im)) {
                        eigs.emplace_back(re, im);
                    }
                }
                std::sort(eigs.begin(), eigs.end(), [](const std::complex<double> &a, const std::complex<double> &b) {
                    if (std::abs(a.real() - b.real()) > 1e-9) {
                        return a.real() > b.real();
                    }
                    return a.imag() > b.imag();
                });
                return eigs;
            };

            std::vector<double> p_ar, p_ai, p_bt, per_ar, per_ai, per_bt;
            pulse.spectrum(p_ar, p_ai, p_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            periodic.spectrum(per_ar, per_ai, per_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            require(p_ar.size() == N_pulse, "FHN pulse spectrum count mismatch");

            const auto p_eigs = extract_sorted_eigs(p_ar, p_ai, p_bt);
            const auto per_eigs = extract_sorted_eigs(per_ar, per_ai, per_bt);
            double min_abs_p = std::numeric_limits<double>::infinity();
            for (const auto &ev : p_eigs) {
                min_abs_p = std::min(min_abs_p, std::abs(ev));
            }
            fmt::println("  FHN pulse spectrum: N={}, finite={}, min |lambda| = {:.3e}", N_pulse, p_eigs.size(), min_abs_p);
            for (size_t i = 0; i < std::min<size_t>(6, std::min(p_eigs.size(), per_eigs.size())); i++) {
                fmt::println("    eig[{}]: pulse=({: .6e}, {: .6e}i), periodic=({: .6e}, {: .6e}i)",
                    i, p_eigs[i].real(), p_eigs[i].imag(), per_eigs[i].real(), per_eigs[i].imag());
            }
            require(min_abs_p < 1e-4, fmt::format("FHN pulse translation eigenvalue too large: {:.3e}", min_abs_p));
            require(p_eigs.size() >= 3 && per_eigs.size() >= 3, "FHN spectrum returned too few finite eigenvalues");
            require(std::abs(p_eigs[0].real() - per_eigs[0].real()) < 1e-3,
                fmt::format("FHN leading eigenvalue mismatch: pulse={:.6e} vs periodic={:.6e}", p_eigs[0].real(), per_eigs[0].real()));
            require(std::abs(p_eigs[2].real() - per_eigs[2].real()) < 1e-3 && std::abs(p_eigs[2].real() - (-0.015)) < 1e-3,
                fmt::format("FHN essential spectrum mismatch: pulse={:.6e} vs periodic={:.6e}", p_eigs[2].real(), per_eigs[2].real()));
        }

        // HDF5 serialize + reload round-trip
        const std::string rt_dir = "/tmp/twist_test_fhn_pulse";
        std::filesystem::create_directories(rt_dir);
        pulse.serializePulse("fhn", "default", "alpha", "rt", rt_dir);
        const std::string rt_h5 = rt_dir + "/fhn-default-alpha-rt.h5";
        {
            TWIST::PulseCollocator reloaded(rt_h5, 0);
            std::vector<double> r2(reloaded.NUnknowns() + 2, 0.0), yp2(reloaded.NUnknowns() + 2, 0.0);
            reloaded.evaluatePulseResidual(r2.data(), yp2.data());
            const double r2n = norm2(r2.data(), reloaded.NUnknowns() + 2);
            require(r2n < 1e-12, fmt::format("FHN reloaded pulse residual mismatch: {:.3e}", r2n));
            require(std::abs(reloaded.waveSpeed() - pulse.waveSpeed()) < 1e-14, "HDF5 speed round-trip mismatch");
            require(reloaded.stableDim() == pulse.stableDim() && reloaded.unstableDim() == pulse.unstableDim(),
                "HDF5 stable/unstable dim round-trip mismatch");
        }

        // Continue FHN pulse along alpha (parnum = 1) forward toward saddle-node turning point
        TWIST::PulseCollocator cont_pulse(pulse);
        TWIST::ContinuationBounds cb{ 0.02, 1e-6, 0.1, 0.01, 0.4, 1e-11, 20, 200, true };
        TWIST::pulse_continuation_work_loop(cont_pulse, 1, cb, 50, "fhn", "default", "alpha", "cont", rt_dir, true, false);
        const std::string cont_h5 = rt_dir + "/fhn-default-alpha-cont.h5";
        H5::H5File cf(cont_h5, H5F_ACC_RDONLY);
        const int c_nsol = get_number_of_solutions(cf);
        double alpha_max = -1e9;
        double alpha_last = 0.0;
        for (int i = 0; i < c_nsol; i++) {
            H5::Group g = cf.openGroup(fmt::format("{}", i));
            size_t pdim = 0;
            double *pv = nullptr;
            deserialize(g, "p", pv, pdim);
            alpha_max = std::max(alpha_max, pv[1]);
            alpha_last = pv[1];
            free(pv);
        }
        fmt::println("  FHN alpha continuation: {} steps, alpha_max={:.6f}, alpha_end={:.6f} (traversed fold={})",
            c_nsol, alpha_max, alpha_last, (alpha_max > 0.27 && alpha_last < alpha_max - 1e-3) ? "yes" : "no");
        require(c_nsol >= 10 && alpha_max > 0.27 && alpha_last < alpha_max - 1e-3, "FHN continuation did not traverse saddle-node fold");
        std::filesystem::remove_all(rt_dir);

        // Performance check: PulseCollocator (nparam=2 solve) vs periodic Collocator (nparam=1 solve) across meshes
        const int niters = 20;
        const int pmask_per[2] = { 0, (int)np_fhn - 1 };
        const int sps_idx = (int)np_fhn - 1;
        TWIST::Pulse::ProjectionBCWorkspace ws_bench;
        ws_bench.reserve(node, 3);
        ws_bench.evaluateSubspaces(pulse.fjac(), pulse.equilibrium(), pulse.p(), pulse.p()[sps_idx]);
        ws_bench.commitReferenceBases();
        double bcp_tmp[3 * 3], dyh_tmp[3 * 3];

        TWIST::Collocator cur_per(periodic);
        TWIST::PulseCollocator cur_pulse(pulse);
        for (int level = 0; level < 4; level++) {
            const size_t n_grid = cur_pulse.getNNodes();
            const size_t N_u = cur_pulse.NUnknowns();
            std::vector<double> rhs_p(N_u + 2, 1.0), sol_p(N_u + 2, 0.0);
            cur_pulse.updatePulseJacobianColmat();
            cur_pulse.pulseJacobianSolve(rhs_p.data(), sol_p.data());

            const size_t N_per = cur_per.NUnknowns() + 1;
            std::vector<double> rhs_per(N_per, 1.0), sol_per(N_per, 0.0);
            DEV::Matrix per_mat;
            std::vector<double> work_per(N_per * 8, 0.0);
            cur_per.generateJacobianColmat(&per_mat, cur_per.y(), cur_per.yprev(), cur_per.yp(), cur_per.p(), work_per.data(), nullptr);
            per_mat.solve(rhs_per.data(), sol_per.data());

            auto tp0 = std::chrono::steady_clock::now();
            for (int it = 0; it < niters; it++) {
                cur_per.generateJacobianColmat(&per_mat, cur_per.y(), cur_per.yprev(), cur_per.yp(), cur_per.p(), work_per.data(), nullptr);
                per_mat.solve(rhs_per.data(), sol_per.data());
            }
            auto tp1 = std::chrono::steady_clock::now();
            const double per_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count() / niters;

            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < niters; it++) {
                cur_pulse.updatePulseJacobianColmat();
                cur_pulse.pulseJacobianSolve(rhs_p.data(), sol_p.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            const double pulse_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / niters;

            auto tb0 = std::chrono::steady_clock::now();
            for (int it = 0; it < niters; it++) {
                ws_bench.evaluateSubspaces(cur_pulse.fjac(), cur_pulse.equilibrium(), cur_pulse.p(), cur_pulse.p()[sps_idx]);
                ws_bench.computeLinearizationBCp(
                    cur_pulse.fjac(), cur_pulse.pjac(), fpjac, fhess_vec,
                    cur_pulse.y(), &cur_pulse.y()[N_u - node], cur_pulse.equilibrium(), cur_pulse.p(), pmask_per, 2, sps_idx, bcp_tmp, dyh_tmp);
            }
            auto tb1 = std::chrono::steady_clock::now();
            const double bc_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / niters;

            fmt::println("  Perf (FHN nnodes={:3d}, node={}): periodic={:.3f} ms, pulse={:.3f} ms, proj-BC+Sylvester={:.3f} ms ({:.2f}%)",
                n_grid, node, per_ms, pulse_ms, bc_ms, 100.0 * bc_ms / pulse_ms);

            if (level < 3) {
                TWIST::Collocator next_per = cur_per.doubleMesh();
                cur_per = next_per;
                TWIST::Collocator tmp_p = cur_pulse.doubleMesh();
                TWIST::PulseCollocator next_pulse(tmp_p, fpjac, fhess_vec, cur_pulse.equilibrium(), true, eps, eps, false);
                next_pulse.clearLibHandle();
                cur_pulse = next_pulse;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 6: Co-moving Radau DG initialization for traveling pulses
    // (ODE stimulus -> Radau -> PulseCollocator, DAE nodal relaxation,
    //  Collocator relaxation, and input validation).
    // -------------------------------------------------------------------------
    void test_6_radau_ivp_initialization()
    {
        const std::string fhn_spec = "example_models/fhn.json";
        const std::string fhn_lib = fmt::format(".cache/models/lib/fhn{}", TWIST_LIB_EXT);
        if (!std::filesystem::exists(fhn_spec) || !std::filesystem::exists(fhn_lib)) {
            fmt::println("[Test 6] SKIPPED (run from repo root with compiled fhn model)");
            return;
        }

        fmt::println("[Test 6] Traveling pulse Radau DG initialization (ODE stimulus + DAE relaxation)...");
        auto [name, func, fjac, pjac, node, p, diffusion, L, lib] = load_base_twave_data_from_spec(fhn_spec, "default");
        func_t func_ode = (func_t)dlsym(lib, "func_ode");
        func_t fjac_ode = (func_t)dlsym(lib, "fjac_ode");
        fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
        fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
        require(func_ode != nullptr && fjac_ode != nullptr && fpjac != nullptr && fhess_vec != nullptr,
            "fhn library missing required symbols for Test 6");

        TWIST::RadauIVPConfig cfg;
        cfg.st = 3; // RADAU_DG2
        cfg.ncol = 8;
        cfg.min_nodes = 20;
        cfg.max_nodes = 150;
        cfg.geps = 1e-7;
        cfg.steady_tol = 1e-6;
        cfg.quiet = true;

        const double rest_ode[2] = { 0.0, 0.0 };
        const double yhat[3] = { 0.0, 0.0, 0.0 };
        const double target_eps = 1e-5;

        // Input validation checks
        bool caught_bad_tf = false;
        try {
            TWIST::PulseCollocator::initFromODEWithRadau(
                10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
                2, 600, rest_ode, 0.0, { 1.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(),
                cfg, yhat, true, target_eps, target_eps, true, false);
        }
        catch (const std::invalid_argument &) {
            caught_bad_tf = true;
        }
        require(caught_bad_tf, "initFromODEWithRadau should reject non-positive tf_ode");

        // 1. Initialize from scratch using local ODE stimulus + RADAU_DG2
        TWIST::PulseCollocator pulse_ode = TWIST::PulseCollocator::initFromODEWithRadau(
            10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
            2, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(),
            cfg, yhat, true, target_eps, target_eps, true, false);
        require(pulse_ode.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 prepareFreeLengthTarget after ODE Radau failed");
        require(!pulse_ode.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 ODE Radau PulseCollocator solve failed");

        std::vector<double> r1(pulse_ode.NUnknowns() + 2, 0.0), yp1(pulse_ode.NUnknowns() + 2, 0.0);
        pulse_ode.evaluatePulseResidual(r1.data(), yp1.data());
        const double rnorm1 = norm2(r1.data(), pulse_ode.NUnknowns() + 2);
        const double c_ref = pulse_ode.waveSpeed();
        double d0_1 = 0.0, d1_1 = 0.0;
        pulse_ode.endpointDistances(d0_1, d1_1);
        fmt::println("  [ODE->RADAU_DG2->Pulse] c={:.10f}, L={:.3f}, ||F||={:.3e}, eps=({:.3e}, {:.3e})",
            c_ref, pulse_ode.spatialPeriod(), rnorm1, d0_1, d1_1);
        require(rnorm1 < 1e-12, fmt::format("Test 6 ODE Radau residual too large: {:.3e}", rnorm1));
        require(std::abs(d0_1 - target_eps) < 1e-12 && std::abs(d1_1 - target_eps) < 1e-12, "Test 6 endpoint mismatch");

        // Verify FHN fast pulse spectrum: translation mode ~ 0, stable (no Re > 1e-3), essential spectrum at Re ~ -0.015
        {
            std::vector<double> f_ar, f_ai, f_bt;
            pulse_ode.spectrum(f_ar, f_ai, f_bt, TWIST::SpectrumStrategy::shiftAndInvert, false, nullptr);
            const size_t n_f = f_ar.size();
            const double thresh = (double)n_f * std::numeric_limits<double>::epsilon();
            std::vector<std::complex<double>> f_eigs;
            f_eigs.reserve(n_f);
            for (size_t i = 0; i < n_f; i++) {
                if (std::abs(f_bt[i]) <= thresh) {
                    continue;
                }
                const double re = f_ar[i] / f_bt[i];
                const double im = f_ai[i] / f_bt[i];
                if (std::isfinite(re) && std::isfinite(im)) {
                    f_eigs.emplace_back(re, im);
                }
            }
            std::sort(f_eigs.begin(), f_eigs.end(), [](const std::complex<double> &a, const std::complex<double> &b) {
                if (std::abs(a.real() - b.real()) > 1e-9) {
                    return a.real() > b.real();
                }
                return a.imag() > b.imag();
            });
            double min_abs_f = std::numeric_limits<double>::infinity();
            for (const auto &ev : f_eigs) {
                min_abs_f = std::min(min_abs_f, std::abs(ev));
            }
            require(f_eigs.size() >= 3, "Test 6 FHN fast pulse spectrum returned too few finite eigenvalues");
            fmt::println("  [FHN fast pulse spectrum] N={}, finite={}, min |lambda|={:.3e}, max Re={: .6e}, ess Re={: .6e}",
                n_f, f_eigs.size(), min_abs_f, f_eigs[0].real(), f_eigs[1].real());
            require(min_abs_f < 1e-4, fmt::format("FHN fast pulse translation eigenvalue too large: {:.3e}", min_abs_f));
            require(f_eigs[0].real() < 1e-3, fmt::format("FHN fast pulse has spurious unstable eigenvalue: {:.6e}", f_eigs[0].real()));
            require(std::abs(f_eigs[1].real() - (-0.015)) < 1e-3,
                fmt::format("FHN fast pulse essential spectrum mismatch: {:.6e} (expected -0.015)", f_eigs[1].real()));
        }

        // 2. Relax a perturbed Collocator via initFromCollocatorWithRadau (RADAU_DG1)
        TWIST::RadauIVPConfig cfg1 = cfg;
        cfg1.st = 2; // RADAU_DG1
        cfg1.init_speed = c_ref * 1.15;
        TWIST::PulseCollocator pulse_col_relaxed = TWIST::PulseCollocator::initFromCollocatorWithRadau(
            10, pulse_ode, fpjac, fhess_vec, L, cfg1, yhat, true, target_eps, target_eps, true);
        require(pulse_col_relaxed.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 prepareFreeLengthTarget after Collocator Radau failed");
        require(!pulse_col_relaxed.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 Collocator Radau PulseCollocator solve failed");
        std::vector<double> r2(pulse_col_relaxed.NUnknowns() + 2, 0.0), yp2(pulse_col_relaxed.NUnknowns() + 2, 0.0);
        pulse_col_relaxed.evaluatePulseResidual(r2.data(), yp2.data());
        const double rnorm2 = norm2(r2.data(), pulse_col_relaxed.NUnknowns() + 2);
        fmt::println("  [Collocator(1.15c)->RADAU_DG1->Pulse] c={:.10f}, |dc|={:.3e}, ||F||={:.3e}",
            pulse_col_relaxed.waveSpeed(), std::abs(pulse_col_relaxed.waveSpeed() - c_ref), rnorm2);
        require(rnorm2 < 1e-12 && std::abs(pulse_col_relaxed.waveSpeed() - c_ref) < 1e-9,
            "Test 6 Collocator Radau relaxation failed to recover stable pulse");

        // 3. Relax nodal DAE data via initFromNodalDAEWithRadau (RADAU_DG3)
        const size_t n_nodal = 80;
        std::vector<double> t_nodal = linspace(0.0, 1.0, n_nodal);
        std::vector<double> y_nodal(n_nodal * node);
        pulse_ode.denseOutput(t_nodal.data(), n_nodal, y_nodal.data());
        TWIST::RadauIVPConfig cfg3 = cfg;
        cfg3.st = 4; // RADAU_DG3
        TWIST::PulseCollocator pulse_nodal = TWIST::PulseCollocator::initFromNodalDAEWithRadau(
            10, func, fjac, pjac, fpjac, fhess_vec, node, n_nodal, t_nodal.data(), y_nodal.data(), c_ref * 0.9,
            diffusion, L, p.size(), p.data(), cfg3, yhat, true, target_eps, target_eps, true);
        require(pulse_nodal.prepareFreeLengthTarget(target_eps, target_eps, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 prepareFreeLengthTarget after nodal DAE Radau failed");
        require(!pulse_nodal.solveWithAdaptation(2, 1e-12, 20, 200, 1e-13, std::pow(0.5, 15), 50, false),
            "Test 6 nodal DAE Radau PulseCollocator solve failed");
        std::vector<double> r3(pulse_nodal.NUnknowns() + 2, 0.0), yp3(pulse_nodal.NUnknowns() + 2, 0.0);
        pulse_nodal.evaluatePulseResidual(r3.data(), yp3.data());
        const double rnorm3 = norm2(r3.data(), pulse_nodal.NUnknowns() + 2);
        fmt::println("  [NodalDAE(0.9c)->RADAU_DG3->Pulse] c={:.10f}, |dc|={:.3e}, ||F||={:.3e}",
            pulse_nodal.waveSpeed(), std::abs(pulse_nodal.waveSpeed() - c_ref), rnorm3);
        require(rnorm3 < 1e-12 && std::abs(pulse_nodal.waveSpeed() - c_ref) < 1e-9,
            "Test 6 nodal DAE Radau relaxation failed to recover stable pulse");

        // 4. Verify warmupFreeLengthFromPeriodic and serializePulseToFile round-trip
        TWIST::PulseCollocator pulse_auto = TWIST::PulseCollocator::initFromODEWithRadau(
            10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
            2, 600, rest_ode, 500.0, { 50.0, 2.0, 0.4 }, diffusion, L, p.size(), p.data(),
            cfg, yhat, true, 0.0, 0.0, true, false);
        require(pulse_auto.warmupFreeLengthFromPeriodic(0.0, std::pow(0.5, 15), 100, -1, false),
            "Test 6 warmupFreeLengthFromPeriodic failed");
        require(!pulse_auto.solveWithAdaptation(2, 1e-12, 20, 200, 0.0, std::pow(0.5, 15), 100, false),
            "Test 6 solveWithAdaptation after warmup failed");

        const std::string init_snap_path = "/tmp/twist_test_pulse_init_snap/fhn-default.h5";
        pulse_auto.serializePulseToFile(init_snap_path, "fhn");
        {
            TWIST::PulseCollocator reloaded_init(init_snap_path, 0);
            std::vector<double> r4(reloaded_init.NUnknowns() + 2, 0.0), yp4(reloaded_init.NUnknowns() + 2, 0.0);
            reloaded_init.evaluatePulseResidual(r4.data(), yp4.data());
            const double rnorm4 = norm2(r4.data(), reloaded_init.NUnknowns() + 2);
            require(rnorm4 < 1e-12 && std::abs(reloaded_init.waveSpeed() - pulse_auto.waveSpeed()) < 1e-14,
                "Test 6 serializePulseToFile round-trip mismatch");
        }
        std::filesystem::remove_all("/tmp/twist_test_pulse_init_snap");

        // 5. Verify sps-continuation growth + trim when periodic domain endpoints exceed target eps
        const double L_compact = 60.0;
        TWIST::PulseCollocator pulse_compact = TWIST::PulseCollocator::initFromODEWithRadau(
            10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
            2, 600, rest_ode, 500.0, { 30.0, 2.0, 0.4 }, diffusion, L_compact, p.size(), p.data(),
            cfg, yhat, false, 1e-6, 1e-6, true, false);
        double d0_before = 0.0, d1_before = 0.0;
        pulse_compact.endpointDistances(d0_before, d1_before);
        require(d0_before > 1e-6 || d1_before > 1e-6,
            "Test 6 compact domain should have endpoint distance exceeding 1e-6 before sps continuation");

        // 5a. Fixed-length sps continuation path (--fixed-length)
        TWIST::PulseCollocator pulse_fx = TWIST::PulseCollocator::initFromODEWithRadau(
            10, func_ode, fjac_ode, func, fjac, pjac, fpjac, fhess_vec,
            2, 600, rest_ode, 500.0, { 30.0, 2.0, 0.4 }, diffusion, L_compact, p.size(), p.data(),
            cfg, yhat, false, 1e-6, 1e-6, true, false);
        require(pulse_fx.continueSpsUntilEndpoints(1e-6, 1e-6, 1e-12, 1e-12, 2, 200, std::pow(0.5, 15), 100, false),
            "Test 6 continueSpsUntilEndpoints failed from compact periodic wave");
        double d0_fx = 0.0, d1_fx = 0.0;
        pulse_fx.endpointDistances(d0_fx, d1_fx);
        std::vector<double> r5a(pulse_fx.NUnknowns() + 2, 0.0), yp5a(pulse_fx.NUnknowns() + 2, 0.0);
        pulse_fx.evaluatePulseResidual(r5a.data(), yp5a.data());
        const double rnorm5a = norm2(r5a.data(), pulse_fx.NUnknowns() + 2);
        fmt::println("  [Compact(L=60)->spsCont(FixedL)] L={:.2f} eps=({:.3e}, {:.3e}) c={:.10f} |dc_ref|={:.3e} ||F||={:.3e}",
            pulse_fx.spatialPeriod(), d0_fx, d1_fx, pulse_fx.waveSpeed(), std::abs(pulse_fx.waveSpeed() - c_ref), rnorm5a);
        require(d0_fx <= 1e-6 && d1_fx <= 1e-6 && pulse_fx.spatialPeriod() > L_compact && rnorm5a < 1e-12
            && std::abs(pulse_fx.waveSpeed() - c_ref) < 1e-6,
            "Test 6 Fixed-L sps continuation postconditions failed (or jumped off fast branch)");

        // 5b. Free-length prepareFreeLengthTarget (sps continuation + knot-preserving trim + Free-L solve)
        require(pulse_compact.prepareFreeLengthTarget(1e-6, 1e-6, 1e-12, std::pow(0.5, 15), 100, false),
            "Test 6 prepareFreeLengthTarget failed from compact periodic wave");
        double d0_fl = 0.0, d1_fl = 0.0;
        pulse_compact.endpointDistances(d0_fl, d1_fl);
        std::vector<double> r5b(pulse_compact.NUnknowns() + 2, 0.0), yp5b(pulse_compact.NUnknowns() + 2, 0.0);
        pulse_compact.evaluatePulseResidual(r5b.data(), yp5b.data());
        const double rnorm5b = norm2(r5b.data(), pulse_compact.NUnknowns() + 2);
        fmt::println("  [Compact(L=60)->prepareFreeLength] L={:.2f} eps=({:.3e}, {:.3e}) c={:.10f} |dc_ref|={:.3e} ||F||={:.3e}",
            pulse_compact.spatialPeriod(), d0_fl, d1_fl, pulse_compact.waveSpeed(),
            std::abs(pulse_compact.waveSpeed() - c_ref), rnorm5b);
        require(d0_fl <= 1.01e-6 && d1_fl <= 1.01e-6 && pulse_compact.spatialPeriod() > L_compact
            && rnorm5b < 1e-12 && std::abs(pulse_compact.waveSpeed() - c_ref) < 1e-6
            && std::abs(pulse_compact.waveSpeed() - pulse_fx.waveSpeed()) < 1e-8,
            "Test 6 prepareFreeLengthTarget postconditions failed (or jumped off fast branch)");

        dlclose(lib);
    }

    // -------------------------------------------------------------------------
    // Test 7: Synthetic Model 6 (stiff 50x asymmetric tail) autoInitializePulse
    // -------------------------------------------------------------------------
    void test_7_stiff_asymmetric_auto_init()
    {
        fmt::println("[Test 7] Synthetic Model 6 (stiff 50x asymmetric tail) autoInitializePulse...");
        constexpr size_t node = 3;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 41;
        const double L0 = 10.0; // L_init = 20.0
        const double yhat_init[node] = { 0.0, 0.0, 0.0 };
        double p_init[np] = { 0.65, 1.0 };

        TWIST::PulseCollocator col = build_pulse_collocator(
            ncol, m6_func, m6_fjac, m6_pjac, m6_fpjac, m6_fhess_vec,
            node, nnodes, np, p_init, L0, yhat_init, true, 0.0, 0.0,
            [](double xi, double *dst) {
                const double ch = std::cosh(2.0 * xi);
                const double s2 = 1.0 / (ch * ch);
                const double th = std::tanh(2.0 * xi);
                dst[0] = s2;
                dst[1] = -4.0 * th * s2;
                dst[2] = 0.4 * std::exp(-0.08 * std::max(xi, 0.0)) * 0.5 * (1.0 + th);
            });

        TWIST::PulseAutoInitConfig cfg;
        cfg.solve_tol = 1e-13;
        cfg.solve_geps = 1e-12;
        cfg.solve_min_nodes = 15;
        cfg.solve_max_nodes = 200;
        require(col.autoInitializePulse(cfg, true, -1), "Test 7 autoInitializePulse failed on Model 6");

        std::vector<double> r(col.NUnknowns() + 2, 0.0), yp(col.NUnknowns() + 2, 0.0);
        col.evaluatePulseResidual(r.data(), yp.data());
        const double rnorm = norm2(r.data(), col.NUnknowns() + 2);
        const TWIST::PulseTailMetrics tm = col.computeTailMetrics();
        fmt::println(
            "  [Model 6] c={:.10f} L={:.2f} mu=(+{:.2f}, -{:.2f}) osc=({},{}) eps=({:.3e}, {:.3e}) lin=({:.2e}, {:.2e}) trans=({:.2f}, {:.2f}) ||F||={:.3e}",
            col.waveSpeed(), col.spatialPeriod(),
            col.slowestUnstableRate(), col.slowestStableRate(),
            col.leftTailOscillatory(), col.rightTailOscillatory(),
            tm.d0, tm.d1, tm.lin_defect0, tm.lin_defect1,
            tm.transversality0, tm.transversality1, rnorm);

        require(std::abs(col.slowestUnstableRate() - 4.0) < 1e-10, "Test 7 mu_u mismatch");
        require(std::abs(col.slowestStableRate() - 0.08) < 1e-10, "Test 7 mu_s mismatch");
        require(!col.leftTailOscillatory() && !col.rightTailOscillatory(), "Test 7 oscillatory flags should be false");
        require(rnorm < 1e-12, fmt::format("Test 7 residual too large: {:.3e}", rnorm));
        require(std::abs(col.waveSpeed() - 0.7) < 1e-9, "Test 7 wave speed mismatch");
        require(col.spatialPeriod() > 2.0 * L0, "Test 7 domain should have grown");
        require(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-3, "Test 7 linearity defect too large");
        require(tm.transversality0 > 0.2 && tm.transversality1 > 0.2, "Test 7 transversality too small");
        require(tm.d0 > 1e-6 * tm.amplitude && tm.d1 > 1e-6 * tm.amplitude, "Test 7 fast tail should be trimmed above noise floor");
    }

    // -------------------------------------------------------------------------
    // Test 8: Synthetic Model 7 (saddle-focus oscillating tail) autoInitializePulse
    // -------------------------------------------------------------------------
    void test_8_saddle_focus_auto_init()
    {
        fmt::println("[Test 8] Synthetic Model 7 (saddle-focus oscillating tail) autoInitializePulse...");
        constexpr size_t node = 4;
        constexpr size_t np = 2;
        constexpr size_t ncol = 10;
        constexpr size_t nnodes = 51;
        const double L0 = 12.0; // L_init = 24.0
        const double yhat_init[node] = { 0.0, 0.0, 0.0, 0.0 };
        double p_init[np] = { 0.65, 1.0 };

        TWIST::PulseCollocator col = build_pulse_collocator(
            ncol, m7_func, m7_fjac, m7_pjac, m7_fpjac, m7_fhess_vec,
            node, nnodes, np, p_init, L0, yhat_init, true, 0.0, 0.0,
            [](double xi, double *dst) {
                const double ch = std::cosh(0.5 * xi);
                const double s2 = 1.0 / (ch * ch);
                const double th = std::tanh(0.5 * xi);
                dst[0] = s2;
                dst[1] = -th * s2;
                dst[2] = 0.0;
                dst[3] = 0.0;
            });

        TWIST::PulseAutoInitConfig cfg;
        cfg.solve_tol = 1e-13;
        cfg.solve_geps = 1e-12;
        cfg.solve_min_nodes = 20;
        cfg.solve_max_nodes = 250;
        require(col.autoInitializePulse(cfg, true, -1), "Test 8 autoInitializePulse failed on Model 7");

        std::vector<double> r(col.NUnknowns() + 2, 0.0), yp(col.NUnknowns() + 2, 0.0);
        col.evaluatePulseResidual(r.data(), yp.data());
        const double rnorm = norm2(r.data(), col.NUnknowns() + 2);
        const TWIST::PulseTailMetrics tm = col.computeTailMetrics();
        fmt::println(
            "  [Model 7] c={:.10f} L={:.2f} mu=(+{:.2f}, -{:.2f}) osc=({},{}) eps=({:.3e}, {:.3e}) lin=({:.2e}, {:.2e}) trans=({:.2f}, {:.2f}) ||F||={:.3e}",
            col.waveSpeed(), col.spatialPeriod(),
            col.slowestUnstableRate(), col.slowestStableRate(),
            col.leftTailOscillatory(), col.rightTailOscillatory(),
            tm.d0, tm.d1, tm.lin_defect0, tm.lin_defect1,
            tm.transversality0, tm.transversality1, rnorm);

        require(std::abs(col.slowestUnstableRate() - 1.0) < 1e-10, "Test 8 mu_u mismatch");
        require(std::abs(col.slowestStableRate() - 0.25) < 1e-10, "Test 8 mu_s mismatch");
        require(!col.leftTailOscillatory() && col.rightTailOscillatory(), "Test 8 oscillatory flags mismatch");
        require(rnorm < 1e-12, fmt::format("Test 8 residual too large: {:.3e}", rnorm));
        require(std::abs(col.waveSpeed() - 0.7) < 1e-9, "Test 8 wave speed mismatch");
        require(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-3, "Test 8 linearity defect too large");
        require(tm.transversality0 > 0.2 && tm.transversality1 > 0.2, "Test 8 transversality too small");
    }

    // -------------------------------------------------------------------------
    // Test 9: Compiled br_lca end-to-end regression
    // (initFromNodalDAEWithRadau -> autoInitializePulse -> HDF5 round-trip ->
    //  Free-L g_Na continuation -> explicit eps stress sweep 1e-4..1e-7).
    // -------------------------------------------------------------------------
    void test_9_compiled_br_lca_end_to_end()
    {
        const std::string br_spec = "example_models/br_lca.json";
        const std::string br_lib = fmt::format(".cache/models/lib/br_lca{}", TWIST_LIB_EXT);
        const std::string br_init = ".cache/models/init_data/br_lca-default.h5";
        if (!std::filesystem::exists(br_spec) || !std::filesystem::exists(br_lib) || !std::filesystem::exists(br_init)) {
            fmt::println("[Test 9] SKIPPED (requires example_models/br_lca.json, compiled br_lca library, and init_data/br_lca-default.h5)");
            return;
        }

        fmt::println("[Test 9] Compiled br_lca end-to-end (autoInitializePulse, reload, Free-L g_Na cont, eps sweep)...");
        auto [name, func, fjac, pjac, node, p, diffusion, L_spec, lib] = load_base_twave_data_from_spec(br_spec, "default");
        fpjac_t fpjac = (fpjac_t)dlsym(lib, "fpjac");
        fhess_vec_t fhess_vec = (fhess_vec_t)dlsym(lib, "fhess_vec");
        require(fpjac != nullptr && fhess_vec != nullptr, "br_lca library missing fpjac or fhess_vec");

        double *t_init = nullptr;
        double *y_init = nullptr;
        size_t nnodes_init = 0;
        double wave_speed_init = 0.0;
        {
            H5::H5File h5_file(br_init, H5F_ACC_RDONLY);
            H5::Group group = h5_file.openGroup("data");
            deserialize(group, "nnodes", nnodes_init);
            deserialize(group, "wave_speed", wave_speed_init);
            deserialize(group, "t", t_init);
            deserialize(group, "y", y_init);
        }

        const double yhat_init[9] = {
            (-83.3 + 85.0) / 120.0, 0.0, -15.49, 0.1644, 0.01, 0.9814, 0.9673, 0.0033, 0.9884
        };

        TWIST::RadauIVPConfig rcfg;
        rcfg.st = 3; // RADAU_DG2
        rcfg.ncol = 8;
        rcfg.min_nodes = 20;
        rcfg.max_nodes = 150;
        rcfg.geps = 1e-7;
        rcfg.steady_tol = 1e-6;
        rcfg.quiet = true;

        TWIST::PulseCollocator pulse = TWIST::PulseCollocator::initFromNodalDAEWithRadau(
            10, func, fjac, pjac, fpjac, fhess_vec,
            node, nnodes_init, t_init, y_init, wave_speed_init,
            diffusion, L_spec, p.size(), p.data(), rcfg,
            yhat_init, true, 0.0, 0.0, true);
        free(t_init);
        free(y_init);

        // 1. Zero-flag autoInitializePulse
        TWIST::PulseAutoInitConfig acfg;
        acfg.eps_rel = 1e-4;
        acfg.solve_geps = 1e-12;
        acfg.solve_min_nodes = 2;
        acfg.solve_max_nodes = -1;
        acfg.min_damp = std::pow(0.5, 15);
        acfg.max_iter = 100;
        acfg.verbose = false;
        require(pulse.autoInitializePulse(acfg, true, -1), "Test 9 autoInitializePulse failed on br_lca");
        require(!pulse.solveWithAdaptation(2, 1e-12, 2, -1, 0.0, std::pow(0.5, 15), 100, false),
            "Test 9 solveWithAdaptation failed on br_lca");

        const size_t N_auto = pulse.NUnknowns() + 2;
        std::vector<double> r_auto(N_auto, 0.0), yp_auto(N_auto, 0.0);
        pulse.evaluatePulseResidual(r_auto.data(), yp_auto.data());
        const double rnorm_auto = norm2(r_auto.data(), N_auto);
        const TWIST::PulseTailMetrics tm = pulse.computeTailMetrics();
        const double c_ref = pulse.waveSpeed();
        fmt::println("  [br_lca auto] c={:.10f}, L={:.2f}, eps=({:.3e}, {:.3e}), eps/A=({:.2e}, {:.2e}), lin=({:.2e}, {:.2e}), nodes={}, ||F||={:.3e}",
            c_ref, pulse.spatialPeriod(), tm.d0, tm.d1, tm.rel_d0, tm.rel_d1,
            tm.lin_defect0, tm.lin_defect1, pulse.getNNodes(), rnorm_auto);
        require(pulse.spatialPeriod() > 70.0, fmt::format("Test 9 expected L > 70, got {:.2f}", pulse.spatialPeriod()));
        require(rnorm_auto < 1e-12, fmt::format("Test 9 auto residual too large: {:.3e}", rnorm_auto));
        require(tm.lin_defect0 < 1e-3 && tm.lin_defect1 < 1e-2,
            fmt::format("Test 9 linearity defect too large: ({:.2e}, {:.2e})", tm.lin_defect0, tm.lin_defect1));

        // 2. Serialize to /tmp/twist_test_br_lca_pulse/br_lca-default.h5, reload, check immediate residual
        const std::string snap_dir = "/tmp/twist_test_br_lca_pulse";
        const std::string snap_path = snap_dir + "/br_lca-default.h5";
        std::filesystem::remove_all(snap_dir);
        pulse.serializePulseToFile(snap_path, "br_lca");

        {
            TWIST::PulseCollocator reloaded(snap_path, 0);
            const size_t N_rel = reloaded.NUnknowns() + 2;
            std::vector<double> r_rel(N_rel, 0.0), yp_rel(N_rel, 0.0);
            reloaded.evaluatePulseResidual(r_rel.data(), yp_rel.data());
            const double rnorm_rel = norm2(r_rel.data(), N_rel);
            fmt::println("  [br_lca reload] ||F||={:.3e}, |dc|={:.3e}", rnorm_rel, std::abs(reloaded.waveSpeed() - c_ref));
            require(rnorm_rel < 1e-12, fmt::format("Test 9 reloaded residual too large: {:.3e}", rnorm_rel));
            require(std::abs(reloaded.waveSpeed() - c_ref) < 1e-14, "Test 9 reloaded wave speed mismatch");

            // 3. Free-L g_Na continuation (>= 10 steps, max ||F|| < 1e-12)
            reloaded.setContinuationParameter(1); // g_Na
            reloaded.generateNullspace();
            TWIST::ContinuationBounds bounds{ -0.05, 1e-6, 0.2, 0.5, 5.0, 1e-12, 2, -1, 1 };
            int accepted = 0;
            double max_cont_res = 0.0;
            for (int step = 0; step < 12; step++) {
                const bool fail = reloaded.solveTWave(3, bounds, 0.0, std::pow(0.5, 15), 100, false);
                require(!fail, fmt::format("Test 9 Free-L g_Na continuation failed at step {}", step + 1));
                const size_t N_c = reloaded.NUnknowns() + 3;
                std::vector<double> r_c(N_c, 0.0), yp_c(N_c, 0.0);
                reloaded.evaluatePulseResidual(r_c.data(), yp_c.data());
                const double rn = norm2(r_c.data(), N_c);
                max_cont_res = std::max(max_cont_res, rn);
                accepted++;
            }
            fmt::println("  [br_lca g_Na cont] steps={}, g_Na={:.4f}, c={:.6f}, L={:.2f}, max||F||={:.3e}",
                accepted, reloaded.getContinuationParameterValue(), reloaded.waveSpeed(), reloaded.spatialPeriod(), max_cont_res);
            require(accepted >= 10, "Test 9 expected >= 10 continuation steps");
            require(max_cont_res < 1e-12, fmt::format("Test 9 continuation residual too large: {:.3e}", max_cont_res));
        }

        // 4. Explicit --eps stress sweep (1e-4, 1e-5, 1e-6, 1e-7)
        const double eps_list[4] = { 1e-4, 1e-5, 1e-6, 1e-7 };
        for (int k = 0; k < 4; k++) {
            const double eps_k = eps_list[k];
            TWIST::PulseCollocator p_sw(snap_path, 0);
            require(p_sw.prepareFreeLengthTarget(eps_k, eps_k, 0.0, std::pow(0.5, 15), 100, false),
                fmt::format("Test 9 prepareFreeLengthTarget failed at eps={:.1e}", eps_k));
            require(!p_sw.solveWithAdaptation(2, 1e-12, 2, -1, 0.0, std::pow(0.5, 15), 100, false),
                fmt::format("Test 9 solveWithAdaptation failed at eps={:.1e}", eps_k));
            const size_t N_sw = p_sw.NUnknowns() + 2;
            std::vector<double> r_sw(N_sw, 0.0), yp_sw(N_sw, 0.0);
            p_sw.evaluatePulseResidual(r_sw.data(), yp_sw.data());
            const double rn_sw = norm2(r_sw.data(), N_sw);
            const double dc_sw = std::abs(p_sw.waveSpeed() - c_ref);
            fmt::println("  [br_lca eps={:.1e}] c={:.10f}, |dc|={:.3e}, L={:.2f}, nodes={}, ||F||={:.3e}",
                eps_k, p_sw.waveSpeed(), dc_sw, p_sw.spatialPeriod(), p_sw.getNNodes(), rn_sw);
            require(rn_sw < 1e-12, fmt::format("Test 9 sweep eps={:.1e} residual too large: {:.3e}", eps_k, rn_sw));
            require(dc_sw < 1e-8, fmt::format("Test 9 sweep eps={:.1e} wave speed mismatch: {:.3e}", eps_k, dc_sw));
        }

        std::filesystem::remove_all(snap_dir);
        dlclose(lib);
    }
} // namespace

int main()
{
    test_1_analytical_jacobian_vs_fd();
    test_2_complex_conjugate_crossing();
    test_3_exact_sech2_pulse();
    test_5_moving_equilibrium_continuation();
    test_4_compiled_fhn_and_perf();
    test_6_radau_ivp_initialization();
    test_7_stiff_asymmetric_auto_init();
    test_8_saddle_focus_auto_init();
    test_9_compiled_br_lca_end_to_end();
    fmt::println("ALL PULSE TESTS PASSED");
    return 0;
}
