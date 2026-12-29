import os
import h5py
import warnings
import json
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from argparse import ArgumentParser
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.collections import LineCollection

SADDLE_NODE = 1
BRANCH_POINT = 2
TORUS_POINT = 3
FOLD_PERIODIC = 4
PERIOD_DOUBLING = 5
NEIMARK_SACKER = 6
STANDING_WAVE = 7
CUSP = 8
BOGDANOV_TAKENS = 9
GENERALIZED_HOPF = 10
ZERO_HOPF = 11
DOUBLE_HOPF = 12
FOLD_FLIP = 13

FILETYPE_HOPF_CONTINUATION = 5
FILETYPE_PULSE_CONTINUATION = 6
FILETYPE_BIFURCATION_CONTINUATION = 7


def is_v2_file(h5f):
    if int(h5f.attrs.get("format_version", 1)) >= 2:
        return True
    return ("branches" in h5f) and ("model" in h5f)


def is_hopf_file(data):
    if isinstance(data, BranchEntry):
        return data.is_hopf
    return ("meta_data/file_type" in data) and (
        int(data["meta_data/file_type"][0]) == FILETYPE_HOPF_CONTINUATION
    )


def count_solutions(group):
    if isinstance(group, BranchEntry):
        return group.nsolutions
    if "solutions" in group:
        return sum(1 for key in group["solutions"].keys() if key.isdigit())
    return sum(1 for key in group.keys() if key.isdigit())


class BranchEntry:
    """Unified wrapper over a v2 /branches/<name> group or a legacy v1 root / /hopf_branches/<name> group."""

    def __init__(self, h5f, path, branch_name, group, is_v2):
        self.h5f = h5f
        self.path = path
        self.branch_name = branch_name
        self.group = group
        self.is_v2 = is_v2

        if is_v2:
            self.sols = group["solutions"]
            self.nsolutions = sum(1 for k in self.sols.keys() if k.isdigit())
            bt = group.attrs.get("branch_type", "periodic")
            self.branch_type = bt.decode("utf-8") if isinstance(bt, bytes) else str(bt)
            self.is_hopf = self.branch_type == "modulating"
            self.is_two_param = self.branch_type == "bifurcation_2p"
            p2n = group.attrs.get("parameter2_name", "")
            self.param2_name = p2n.decode("utf-8") if isinstance(p2n, bytes) else str(p2n)
            bft = group.attrs.get("bifurcation_type", "")
            self.bifurcation_type = bft.decode("utf-8") if isinstance(bft, bytes) else str(bft)
            self.node = int(h5f["model"].attrs["node"])
            self.np_count = int(h5f["model"].attrs["np"])
            self.L0 = float(h5f["model"].attrs["base_spatial_period"])
            self.nstages = int(group.attrs["nstages"])
            self.ncol_time = int(group.attrs.get("ncol_time", 3))
            self.pmask = np.asarray(group["discretization/pmask"][...], dtype=int)
            self.P = np.asarray(group["discretization/P"][...], dtype=np.float64) if "discretization/P" in group else None
            self.diffusion_indices = np.asarray(h5f["model/diffusion_indices"][...], dtype=int).ravel()
            self.label = f"{path}:{branch_name}"
        else:
            self.sols = group
            self.nsolutions = sum(1 for k in self.sols.keys() if k.isdigit())
            ft = int(group["meta_data/file_type"][0]) if "meta_data/file_type" in group else 0
            sw = int(group["basic_info/standing_wave"][0]) if "basic_info/standing_wave" in group else 0
            if ft == FILETYPE_HOPF_CONTINUATION:
                self.branch_type = "modulating"
            elif ft == FILETYPE_PULSE_CONTINUATION:
                self.branch_type = "pulse"
            elif sw != 0:
                self.branch_type = "standing"
            else:
                self.branch_type = "periodic"
            self.is_hopf = self.branch_type == "modulating"
            self.is_two_param = False
            self.param2_name = ""
            self.bifurcation_type = ""
            self.node = int(group["basic_info/node"][0])
            self.np_count = int(group["basic_info/np"][0])
            self.L0 = 2.0 * float(group["basic_info/spatial_period"][0])
            self.nstages = int(group["basic_info/nstages"][0])
            self.ncol_time = int(group["basic_info/ncol_time"][0]) if "basic_info/ncol_time" in group else 3
            self.pmask = np.asarray(group["basic_info/pmask"][...], dtype=int)
            self.P = np.asarray(group["basic_info/P"][...], dtype=np.float64) if "basic_info/P" in group else None
            self.diffusion_indices = np.asarray(group["basic_info/diffusion_indices"][...], dtype=int).ravel()
            self.label = path if branch_name == "(root)" else f"{path}:/hopf_branches/{branch_name}"

    def sol(self, idx):
        return self.sols[str(idx)]

    def has_spectrum(self):
        return self.nsolutions > 0 and ("0/spectrum" in self.sols)

    def has_floquet(self):
        return self.nsolutions > 0 and ("0/floquet" in self.sols)

    def read_scalar(self, sol_idx, name, default=0.0):
        s = self.sol(sol_idx)
        if name in s.attrs:
            return float(s.attrs[name])
        if name in s:
            return float(s[name][0])
        return float(default)

    def read_int(self, sol_idx, name, default=0):
        s = self.sol(sol_idx)
        if name in s.attrs:
            return int(s.attrs[name])
        if name in s:
            return int(s[name][0])
        return int(default)

    def elements_group(self, sol_idx):
        s = self.sol(sol_idx)
        if "solver" in s and "elements" in s["solver"]:
            return s["solver/elements"]
        if "elements" in s:
            return s["elements"]
        return None

    def domain_length(self, sol_idx):
        s = self.sol(sol_idx)
        if "domain_length" in s.attrs:
            return float(s.attrs["domain_length"])
        if "domain_length" in s:
            return float(s["domain_length"][0])
        return float(s["p"][-1]) * self.L0

    def read_profile(self, sol_idx, profile_index, actual_spatial_period, center_wave):
        s = self.sol(sol_idx)
        if self.is_v2 and ("x" in s) and ("u" in s):
            x = np.asarray(s["x"][...], dtype=np.float64)
            y = np.asarray(s["u"][:, profile_index], dtype=np.float64)
            if not actual_spatial_period:
                L = float(x[-1]) if len(x) > 0 and x[-1] > 0.0 else 1.0
                x = x / L
            elif center_wave:
                x = x - 0.5 * x[-1]
            return x, y

        gauss = 0.5 * (leggauss(self.nstages)[0] + 1.0)
        t = np.asarray(s["t"][...], dtype=np.float64)
        t = np.append(
            np.append(t[:-1, None], t[:-1, None] + np.diff(t)[:, None] * gauss, axis=1).ravel(),
            t[-1],
        )
        if actual_spatial_period:
            t = t * self.domain_length(sol_idx)
            if center_wave:
                t = t - 0.5 * t[-1]
        y = np.asarray(s["state_curr"][profile_index :: self.node][: len(t)], dtype=np.float64)
        return t, y


_RADAU_C = {
    2: np.array([1.0 / 3.0, 1.0], dtype=np.float64),
    3: np.array([0.1550510257216822, 0.64494897427831777, 1.0], dtype=np.float64),
    4: np.array(
        [0.088587959512703943, 0.40946686444073471, 0.787659461760847, 1.0],
        dtype=np.float64,
    ),
    5: np.array(
        [
            0.057104196114517682,
            0.27684301363812383,
            0.58359043236891682,
            0.86024013565621945,
            1.0,
        ],
        dtype=np.float64,
    ),
    6: np.array(
        [
            0.039809857051468742,
            0.19801341787360817,
            0.43797481024738614,
            0.69546427335363609,
            0.90146491420117357,
            1.0,
        ],
        dtype=np.float64,
    ),
    7: np.array(
        [
            0.0293164271597848919720502769132,
            0.148078599668484291849976852496,
            0.336984690281154299097052972081,
            0.558671518771550132081393341805,
            0.769233862030054500916883360116,
            0.92694567131974111485187396582,
            1.0,
        ],
        dtype=np.float64,
    ),
    8: np.array(
        [
            0.0224793864387124981088254995708,
            0.114679053160904231909640237068,
            0.265789822784589468476789391693,
            0.452846373669444616998551442348,
            0.647375282886830362626092229829,
            0.819759308263107635012420057191,
            0.943737439463077853534347808968,
            1.0,
        ],
        dtype=np.float64,
    ),
    9: np.array(
        [
            0.0177799151473634518132051010377,
            0.0913236078997939560037414580745,
            0.214308479395630758357541267582,
            0.371932164583272302430853960483,
            0.545186684803426649032272229953,
            0.713175242855569481051313760251,
            0.855633742957854428514781479772,
            0.955366044710030149266878978142,
            1.0,
        ],
        dtype=np.float64,
    ),
    10: np.array(
        [
            0.0144124096488765486328267408108,
            0.074387389709196044635918185956,
            0.176116656162995281863175746073,
            0.30966757992763781705962046723,
            0.461970401081010934883143108681,
            0.618117234695294024639229751604,
            0.762823015185039614682693307147,
            0.881921021210001299807714888005,
            0.963742187116790539058835699232,
            1.0,
        ],
        dtype=np.float64,
    ),
}


def _lagrange_weights(nodes, x):
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    diff_x = x_arr[:, None] - nodes[None, :]
    n = len(nodes)
    w = np.ones((len(x_arr), n), dtype=np.float64)
    for l in range(n):
        for q in range(n):
            if q != l:
                w[:, l] *= diff_x[:, q] / (nodes[l] - nodes[q])
    return w


def _lagrange_deriv_weights(nodes, x):
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    diff_x = x_arr[:, None] - nodes[None, :]
    n = len(nodes)
    dw = np.zeros((len(x_arr), n), dtype=np.float64)
    for l in range(n):
        for j in range(n):
            if j == l:
                continue
            term = np.full(len(x_arr), 1.0 / (nodes[l] - nodes[j]), dtype=np.float64)
            for m in range(n):
                if (m != l) and (m != j):
                    term *= diff_x[:, m] / (nodes[l] - nodes[m])
            dw[:, l] += term
    return dw


def _eval_spatial_element(t_el, h_el, y_el, gl_nodes, xi_eval):
    """Evaluate 1D GL collocation solution(s) y_el (..., npts) at xi_eval in [0, 1]."""
    n_basis = len(gl_nodes)
    nsub = len(t_el) - 1
    xi_arr = np.atleast_1d(np.asarray(xi_eval, dtype=np.float64))
    out = np.empty(y_el.shape[:-1] + (len(xi_arr),), dtype=np.float64)
    end_mask = xi_arr >= 1.0 - 1e-15
    if end_mask.any():
        out[..., end_mask] = y_el[..., -1:]
    interior = ~end_mask
    if interior.any():
        xi_int = xi_arr[interior]
        sub_idx = np.clip(
            np.searchsorted(t_el[1:-1], xi_int, side="right"), 0, nsub - 1
        )
        theta = (xi_int - t_el[sub_idx]) / h_el[sub_idx]
        W = _lagrange_weights(gl_nodes, theta)
        idx_pts = sub_idx[:, None] * n_basis + np.arange(n_basis)[None, :]
        out[..., interior] = np.einsum("...xb,xb->...x", y_el[..., idx_pts], W)
    return out


def _reconstruct_hopf_data(entry, sol_index, profile_index, nx_kymo=384, nt_kymo=256):
    """Reconstruct uniform high-res kymograph and element data from serialized Radau/GL elements."""
    sol = entry.sol(sol_index)
    node = entry.node
    nstages = entry.nstages
    st = entry.ncol_time
    els = entry.elements_group(sol_index)
    if (els is None) or (st not in _RADAU_C):
        return None

    nt = entry.read_int(sol_index, "nt", 0)
    tau = sol["tau"][...].astype(np.float64, copy=False)
    gl_c = 0.5 * (leggauss(nstages)[0] + 1.0)
    gl_nodes = np.concatenate(([0.0], gl_c))
    n_basis = nstages + 1

    xi_eval = np.linspace(0.0, 1.0, nx_kymo)
    Y_grid = np.empty((nt, st, nx_kymo), dtype=np.float64)
    elem_list = []

    for e in range(nt):
        el = els[str(e)]
        t_el = el["t"][...].astype(np.float64, copy=False)
        h_el = el["h"][...].astype(np.float64, copy=False)
        nsub = len(t_el) - 1
        npts = nsub * n_basis + 1
        ys = (
            np.asarray(el["y_stages"][...], dtype=np.float64)
            .reshape(st, npts, node)[:, :, profile_index]
            .copy()
        )
        Y_grid[e] = _eval_spatial_element(t_el, h_el, ys, gl_nodes, xi_eval)
        elem_list.append((t_el, h_el, ys))

    tau_disp = np.linspace(0.0, 1.0, nt_kymo)
    rad_nodes = np.concatenate(([0.0], _RADAU_C[st]))
    el_idx = np.clip(np.searchsorted(tau[1:-1], tau_disp, side="right"), 0, nt - 1)
    dtau = tau[el_idx + 1] - tau[el_idx]
    theta_t = np.where(dtau > 0.0, (tau_disp - tau[el_idx]) / dtau, 0.0)
    Wt = _lagrange_weights(rad_nodes, theta_t)
    y_left = Y_grid[(el_idx - 1) % nt, st - 1, :]
    y_right = Y_grid[el_idx, :, :]
    kymo = Wt[:, 0:1] * y_left + np.einsum("ts,tsx->tx", Wt[:, 1:], y_right)

    return kymo, (tau, st, gl_nodes, gl_c, elem_list)


def _sample_hopf_profile_exact(elem_data, tau_val):
    """Evaluate exact Radau IIA temporal profile on the element's native adaptive GL spatial mesh."""
    tau, st, gl_nodes, gl_c, elem_list = elem_data
    nt = len(elem_list)
    tau_val = float(np.clip(tau_val, 0.0, 1.0))
    el_idx = int(np.clip(np.searchsorted(tau[1:-1], tau_val, side="right"), 0, nt - 1))
    dtau = float(tau[el_idx + 1] - tau[el_idx])
    theta_t = (tau_val - float(tau[el_idx])) / dtau if dtau > 0.0 else 0.0

    rad_nodes = np.concatenate(([0.0], _RADAU_C[st]))
    wt = _lagrange_weights(rad_nodes, theta_t)[0]

    t_el, h_el, ys_el = elem_list[el_idx]
    xi_el = np.append(
        np.append(
            t_el[:-1, None], t_el[:-1, None] + h_el[:, None] * gl_c, axis=1
        ).ravel(),
        t_el[-1],
    )

    t_prev, h_prev, ys_prev = elem_list[(el_idx - 1) % nt]
    if (len(t_prev) == len(t_el)) and np.array_equal(t_prev, t_el):
        y_left = ys_prev[st - 1]
    else:
        y_left = _eval_spatial_element(t_prev, h_prev, ys_prev[st - 1], gl_nodes, xi_el)

    y_prof = wt[0] * y_left
    for s in range(st):
        y_prof = y_prof + wt[s + 1] * ys_el[s]
    return xi_el, y_prof


def _sample_hopf_profile(kymo, tau_grid, tau_val):
    tau_val = float(np.clip(tau_val, 0.0, 1.0))
    if len(tau_grid) <= 1 or kymo.shape[0] <= 1:
        return kymo[0]
    idx_hi = int(np.searchsorted(tau_grid, tau_val, side="right"))
    if idx_hi <= 0:
        return kymo[0]
    if idx_hi >= len(tau_grid):
        return kymo[-1]
    idx_lo = idx_hi - 1
    dt = float(tau_grid[idx_hi] - tau_grid[idx_lo])
    w = (tau_val - float(tau_grid[idx_lo])) / dt if dt > 0.0 else 0.0
    return (1.0 - w) * kymo[idx_lo] + w * kymo[idx_hi]


def get_floquet_multipliers(file, solution_id):
    mr = file[f"{solution_id}/mu_real"][...]
    mi = file[f"{solution_id}/mu_imag"][...]
    return mr, mi


def gen_hopf_apds(entry, apd_value, apd_thresh=None):
    n = entry.nsolutions
    r = 1.0 - apd_value * 1e-2
    apds_mean = []
    apds_min = []
    apds_max = []
    for k in range(n):
        sol = entry.sol(k)
        L = entry.domain_length(k)
        c = entry.read_scalar(k, "wave_speed", entry.read_scalar(k, "c", sol["p"][0]))
        kymo = sol["kymograph"][:, :, 0]
        x = np.linspace(0, L, kymo.shape[1])
        vals = []
        for row in kymo:
            if apd_thresh is None:
                vmin, vmax = row.min(), row.max()
                thresh = vmin * (1 - r) + vmax * r
            else:
                thresh = float(apd_thresh)
            mask = row >= thresh
            if mask.any() and not mask.all():
                ishift = mask.argmin()
                if ishift:
                    mask = np.roll(mask, -ishift - 1)
                istart = mask.argmax()
                istop = len(row) - 1 - mask[::-1].argmax()
                vals.append((x[istop] - x[istart]) / abs(c))
        if vals:
            apds_min.append(min(vals))
            apds_max.append(max(vals))
            apds_mean.append(0.5 * (min(vals) + max(vals)))
        else:
            apds_min.append(0.0)
            apds_max.append(0.0)
            apds_mean.append(0.0)
    return np.array(apds_mean), np.array(apds_min), np.array(apds_max)


def gen_hopf_speed_extrema(entry, n_tau_sub=32):
    """Compute min and max instantaneous wave speed over one modulation period.

    Uses the freezing-frame L2 projection in co-moving/rescaled coordinates:
        c_inst(tau) = c + (L / T) * <u_tau, u_xi> / <u_xi, u_xi>
    evaluated on the serialized Radau IIA / Gauss-Legendre space-time collocation basis
    over the physical state variables u = (v, w).
    """
    n = entry.nsolutions
    node = entry.node
    nstages = entry.nstages
    st = entry.ncol_time

    diff_idx = np.sort(entry.diffusion_indices)
    aux_idx = diff_idx + 1 + np.arange(len(diff_idx), dtype=int)
    phys_mask = np.ones(node, dtype=bool)
    phys_mask[aux_idx] = False
    phys_idx = np.flatnonzero(phys_mask)
    n_phys = len(phys_idx)

    gl_x, gl_w = leggauss(nstages)
    gl_c = 0.5 * (gl_x + 1.0)
    gl_b = 0.5 * gl_w
    gl_nodes = np.concatenate(([0.0], gl_c))
    n_basis = nstages + 1
    D_gl = _lagrange_deriv_weights(gl_nodes, gl_c)

    if st in _RADAU_C:
        rad_nodes = np.concatenate(([0.0], _RADAU_C[st]))
        theta_samples = np.linspace(0.0, 1.0, n_tau_sub + 1)[1:]
        Wt_val = _lagrange_weights(rad_nodes, theta_samples)
        Wt_der = _lagrange_deriv_weights(rad_nodes, theta_samples)
    else:
        Wt_val = None
        Wt_der = None

    c_min = np.empty(n, dtype=np.float64)
    c_max = np.empty(n, dtype=np.float64)

    for k in range(n):
        sol = entry.sol(k)
        c_mean = entry.read_scalar(k, "wave_speed", entry.read_scalar(k, "c", sol["p"][0]))
        T_val = entry.read_scalar(k, "T", 0.0)
        L = entry.domain_length(k)

        if T_val <= 0.0:
            c_min[k] = c_mean
            c_max[k] = c_mean
            continue

        els = entry.elements_group(k)
        if (els is not None) and (Wt_val is not None):
            nt = entry.read_int(k, "nt", 0)
            tau = sol["tau"][...].astype(np.float64, copy=False)
            elem_list = []
            for e in range(nt):
                el = els[str(e)]
                t_el = el["t"][...].astype(np.float64, copy=False)
                h_el = el["h"][...].astype(np.float64, copy=False)
                nsub = len(t_el) - 1
                npts = nsub * n_basis + 1
                ys_phys = np.asarray(el["y_stages"][...], dtype=np.float64).reshape(
                    st, npts, node
                )[:, :, phys_idx]
                elem_list.append((t_el, h_el, ys_phys))

            c_lo = np.inf
            c_hi = -np.inf
            for e in range(nt):
                dtau_e = float(tau[e + 1] - tau[e])
                if dtau_e <= 0.0:
                    continue
                t_el, h_el, ys_el = elem_list[e]
                nsub = len(t_el) - 1
                t_prev, h_prev, ys_prev = elem_list[(e - 1) % nt]
                if (len(t_prev) == len(t_el)) and np.array_equal(t_prev, t_el):
                    u_left_sub = ys_prev[st - 1, :-1, :].reshape(nsub, n_basis, n_phys)
                else:
                    xi_sub = np.concatenate(
                        (t_el[:-1, None], t_el[:-1, None] + h_el[:, None] * gl_c[None, :]),
                        axis=1,
                    ).ravel()
                    u_left_sub = _eval_spatial_element(
                        t_prev, h_prev, ys_prev[st - 1].T, gl_nodes, xi_sub
                    ).T.reshape(nsub, n_basis, n_phys)

                U_all = np.empty((st + 1, nsub, n_basis, n_phys), dtype=np.float64)
                U_all[0] = u_left_sub
                U_all[1:] = ys_el[:, :-1, :].reshape(st, nsub, n_basis, n_phys)

                dU_dxi = (
                    np.einsum("ql,mklp->mkqp", D_gl, U_all)
                    / h_el[None, :, None, None]
                )
                u_tau = (
                    np.einsum("tm,mkqp->tkqp", Wt_der, U_all[:, :, 1:, :]) / dtau_e
                )
                u_xi = np.einsum("tm,mkqp->tkqp", Wt_val, dU_dxi)

                w_quad = h_el[:, None] * gl_b[None, :]
                num = np.einsum("tkqp,tkqp,kq->t", u_tau, u_xi, w_quad)
                den = np.einsum("tkqp,tkqp,kq->t", u_xi, u_xi, w_quad)
                c_e = np.where(den > 1e-30, c_mean + (L / T_val) * (num / den), c_mean)
                c_lo = min(c_lo, float(np.min(c_e)))
                c_hi = max(c_hi, float(np.max(c_e)))

            if np.isfinite(c_lo) and np.isfinite(c_hi):
                c_min[k] = c_lo
                c_max[k] = c_hi
            else:
                c_min[k] = c_mean
                c_max[k] = c_mean
        else:
            kymo = np.asarray(sol["kymograph"][:, :, phys_idx], dtype=np.float64)
            u = kymo[:-1, :-1, :]
            nt_k, nx_k, _ = u.shape
            du_dxi = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * (0.5 * nx_k)
            if "tau" in sol and len(sol["tau"]) == nt_k + 1:
                tau_k = sol["tau"][...].astype(np.float64, copy=False)
                dt_fwd = np.diff(tau_k)
                dt_bwd = np.roll(dt_fwd, 1)
                du_dtau = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (
                    dt_fwd + dt_bwd
                )[:, None, None]
            else:
                du_dtau = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) * (
                    0.5 * nt_k
                )
            num = np.sum(du_dtau * du_dxi, axis=(1, 2))
            den = np.sum(du_dxi * du_dxi, axis=(1, 2))
            c_inst = np.where(den > 1e-30, c_mean + (L / T_val) * (num / den), c_mean)
            c_min[k] = float(np.min(c_inst))
            c_max[k] = float(np.max(c_inst))

    return c_min, c_max


_RENDERING = True


def _set_rendering(do_rendering):
    global _RENDERING
    _RENDERING = do_rendering


class CollocatorSpline:
    __slots__ = ("t", "y", "K", "P")

    def __init__(self, t, y, K, P):
        self.P = P
        self.t = t
        self.y = y[:: len(self.P) + 1]
        self.K = K[:-1].reshape(-1, len(self.P) + 1, y.shape[1])[:, 1:, :]

    def __call__(self, x):
        s = len(self.P)
        t = self.t
        y = self.y
        P = self.P
        mask = np.searchsorted(self.t[:-1], x, side="right") - 1
        h = t[mask + 1] - t[mask]
        theta = (x - t[mask]) / h
        K = self.K[mask]
        z = np.tile(theta, (s, 1)).T.cumprod(axis=1).reshape(-1, s, 1)
        tmp = np.matmul(P, z)
        res = y[mask] + h[:, None] * np.matmul(K.transpose(0, 2, 1), tmp).reshape(
            -1, self.y.shape[1]
        )
        return res


def setup_rcparams(rc_file=None):
    if rc_file is not None:
        mpl.rc_file(rc_file, use_default_template=True)
        return

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = "Times New Roman"
    plt.rcParams["mathtext.it"] = "Times New Roman:italic"
    plt.rcParams["mathtext.bf"] = "Times New Roman:bold"
    plt.rcParams["figure.figsize"] = (8, 4)
    plt.rcParams["axes.labelsize"] = "x-large"
    plt.rcParams["legend.loc"] = "upper left"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=[
            "blue",
            "orange",
            "green",
            "red",
            "cyan",
            "magenta",
            "yellow",
            "black",
            "purple",
            "pink",
            "brown",
            "orange",
            "teal",
            "coral",
            "lightblue",
            "lime",
            "lavender",
            "turquoise",
            "darkgreen",
            "tan",
            "salmon",
            "gold",
        ]
    )
    tex_packages = ["bm", "amsmath"]
    plt.rcParams["text.latex.preamble"] = rf"\usepackage{{{'.'.join(tex_packages)}}}"


def print_rcparams():
    for key, value in plt.rcParams.items():
        if isinstance(value, (list, tuple)):
            print(f"{key}: {', '.join(map(str, value))}")
        elif isinstance(value, str) and value.startswith("#"):
            print(f"{key}: {value[1:]}")
        elif value is None:
            continue
        else:
            print(f"{key}: {value}")


def gen_l2_norms(entry):
    if entry.is_v2 and "summary/norm_l2" in entry.group:
        return np.asarray(entry.group["summary/norm_l2"][...], dtype=np.float64)

    n = entry.nsolutions
    ncol = entry.nstages
    node = entry.node
    gauss, weights = leggauss(ncol)
    gauss = 0.5 * (gauss + 1)
    norms = []

    for i in range(n):
        sol = entry.sol(i)
        if "norm_l2" in sol.attrs:
            norms.append(float(sol.attrs["norm_l2"]))
            continue
        if "norm_nv" in sol:
            norms.append(float(sol["norm_nv"][0]))
            continue

        ngrid = entry.read_int(i, "nnodes", 0)
        L = entry.domain_length(i)
        N = (ngrid - 1) * (ncol + 1) + 1
        indices = np.array(sorted(list(set(range(N)) - set(range(0, N, ncol + 1)))))

        h_arr = sol["solver/h"][:] if ("solver" in sol and "h" in sol["solver"]) else sol["h"][:]
        h2 = (0.5 * L) * h_arr
        h2 = h2[:, None]
        if "u" in sol:
            y = sol["u"][...]
        else:
            y = sol["state_curr"][: N * node].reshape(N, node)
        y = np.delete(y, 1, axis=1)

        integrand = (y[indices] * y[indices]).sum(axis=1)
        norm = np.sqrt(((h2 * integrand.reshape(ngrid - 1, ncol)) * weights).sum())

        norms.append(norm)

    return np.array(norms)


def get_eigenvalues(sols_group, solution_id):
    sg = sols_group[solution_id]
    if ("lambda_real" in sg) and ("lambda_imag" in sg):
        return np.asarray(sg["lambda_real"][...], dtype=np.float64), np.asarray(sg["lambda_imag"][...], dtype=np.float64)
    alphar = sg["alphar"][...]
    alphai = sg["alphai"][...]
    beta = sg["beta"][...]
    where = abs(beta) > (len(beta) * pow(2, -52))
    x = alphar[where] / beta[where]
    y = alphai[where] / beta[where]
    return x, y


def plot_spectrum(
    solution_id="data", file=None, ax=None, color="k", annotate=True, set_lim=True
):
    if file is None:
        file = globals()["file"]
    x, y = get_eigenvalues(file, solution_id)

    if ax is None:
        _, ax = plt.subplots(layout="constrained")

    sc = ax.scatter(x, y, c=color, s=6, zorder=13)
    if set_lim:
        dx = x.max() - x.min()
        dy = y.max() - y.min()
        ax.set_xlim(x.min() - 0.05 * dx, x.max() + 0.05 * dx)
        ax.set_ylim(y.min() - 0.05 * dy, y.max() + 0.05 * dy)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if annotate:
            ax.annotate(
                r"Re$(\lambda)$",
                xy=(1, 0),
                xycoords=("axes fraction", "data"),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=14,
            )
            ax.annotate(
                r"Im$(\lambda)$",
                xy=(0, 1),
                xycoords=("data", "axes fraction"),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=14,
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_position("zero")
    return sc


def index_apd_t_start(v, x, t, min_slope=0):
    vmax = v.max()
    vmin = v.min()
    thresh = vmin * (1 - t) + vmax * t
    thresh = 0.09
    dist_lo = np.inf
    j = -1
    for i in range(v.shape[0] - 1):
        dist = abs(v[i] - thresh)
        m = (v[i + 1] - v[i]) / (x[i + 1] - x[i])
        if (dist < dist_lo) and (m > min_slope):
            dist_lo = dist
            j = i
    return j


def index_apd_t_end(v, x, t, i0):
    vmax = v.max()
    vmin = v.min()
    thresh = vmin * (1 - t) + vmax * t
    thresh = 0.09
    dist_lo = np.inf
    j = -1
    for i in range(i0, v.shape[0] - 1):
        dist = abs(v[i] - thresh)
        m = (v[i + 1] - v[i]) / (x[i + 1] - x[i])
        if (dist < dist_lo) and (m < 0):
            dist_lo = dist
            j = i
    if (j == -1) or (j == v.shape[0] - 2):
        for i in range(i0 - 1):
            dist = abs(v[i] - thresh)
            m = (v[i + 1] - v[i]) / (x[i + 1] - x[i])
            if (dist < dist_lo) and (m < 0):
                dist_lo = dist
                j = i
    return j


def compute_apd_t(v, x, t, min_slope=0):
    vmax = v.max()
    vmin = v.min()
    thresh = vmin * (1 - t) + vmax * t
    thresh = 0.09

    i0 = index_apd_t_start(v, x, t, min_slope)
    i1 = index_apd_t_end(v, x, t, i0)
    # plt.figure()
    # plt.plot(x, v)
    # plt.plot(x[[i0, i1]], v[[i0, i1]], "ok")
    # plt.show()

    if v[i0] == thresh:
        x0s = x[i0]
    elif v[i0] < thresh:
        x0s = (thresh - v[i0]) * (x[i0 + 1] - x[i0]) / (v[i0 + 1] - v[i0]) + x[i0]
    else:
        x0s = (thresh - v[i0]) * (x[i0 - 1] - x[i0]) / (v[i0 - 1] - v[i0]) + x[i0]

    if v[i1] == thresh:
        x1s = x[i1]
    elif v[i1] < thresh:
        x1s = (thresh - v[i1]) * (x[i1 - 1] - x[i1]) / (v[i1 - 1] - v[i1]) + x[i1]
    else:
        x1s = (thresh - v[i1]) * (x[i1 + 1] - x[i1]) / (v[i1 + 1] - v[i1]) + x[i1]

    if x1s < x0s:
        x1s += (x[-1] - x[0]) - x0s
        return x1s

    return x1s - x0s


def compute_apd(v, vp, x, r, _index, _cs, apd_thresh=None, apd_sample=10000):
    N = int(apd_sample)
    if apd_thresh is None:
        vmin = v.min()
        vmax = v.max()
        thresh = vmin * (1 - r) + vmax * r
    else:
        thresh = float(apd_thresh)

    xdense = np.linspace(*x[[0, -1]], N)
    vdense = _cs(xdense)

    mask = vdense >= thresh
    ishift = mask.argmin()
    if ishift:
        vdense2 = np.roll(vdense, -ishift - 1)
        mask = np.roll(mask, -ishift - 1)

    istart = mask.argmax()
    istop = N - 1 - mask[::-1].argmax()

    return xdense[istop] - xdense[istart]


def gen_apds(entry, apd_value, apd_thresh=None, apd_sample=10000):
    n = entry.nsolutions
    ncol = entry.nstages
    node = entry.node
    P = entry.P
    gauss, _ = leggauss(ncol)
    gauss = 0.5 * (gauss + 1)
    APDs = []

    for i in range(n):
        sol = entry.sol(i)
        ngrid = entry.read_int(i, "nnodes", 0)
        L = entry.domain_length(i)
        N = (ngrid - 1) * (ncol + 1) + 1

        if "u" in sol:
            y = np.asarray(sol["u"][...], dtype=np.float64)
            t_nodes = np.asarray(sol["solver/t"][...], dtype=np.float64)
            yp_arr = np.asarray(sol["solver/ypold"][: N * node], dtype=np.float64).reshape(y.shape)
        else:
            y = sol["state_curr"][: N * node].reshape(N, node)
            t_nodes = sol["t"][...]
            yp_arr = sol["ypold"][: N * node].reshape(y.shape)

        t = t_nodes * L
        t = np.append(
            np.append(
                t[:-1, None], t[:-1, None] + np.diff(t)[:, None] * gauss, axis=1
            ).ravel(),
            t[-1],
        )
        sp = CollocatorSpline(t_nodes, y, yp_arr, P)
        _cs = lambda x: sp(x / L)[..., 0]
        APD = compute_apd(
            y[:, 0],
            y[:, 1],
            t,
            1 - apd_value * 1e-2,
            _index=i,
            _cs=_cs,
            apd_thresh=apd_thresh,
            apd_sample=apd_sample,
        )
        APDs.append(APD / sol["p"][0])

    return np.array(APDs)


class FileIndexPartition:
    def __init__(self, h5_files):
        partitions = []
        offset = 0
        for i, file in enumerate(h5_files):
            nsols = count_solutions(file)
            partitions.append((offset + i, nsols + offset + i))
            offset += nsols
        self.partitions = partitions

    def index(self, solution_index, throw=True):
        for i, (lo, hi) in enumerate(self.partitions):
            if lo <= solution_index < hi:
                return i
        if throw:
            raise RuntimeError("figure out")
        return -1


class DispersionCurve:
    def __init__(
        self,
        continuation_data,
        fignum=None,
        do_l2_norms=False,
        do_apds=False,
        do_amplitude=False,
        do_period=False,
        do_speed_extrema=False,
        apd_value=90,
        apd_thresh=None,
        apd_sample=10000,
        individual=False,
        no_stability=False,
        dispersion_mode="default",
        actual_spatial_period=False,
        spatial_period_units=None,
        wave_speed_units=None,
        wave_profile_units=None,
        center_wave=False,
        dispersion_labels=None,
        hide_bifurcation_points=False,
        fixed_solutions=None,
        starting_extents=None,
        dashed_unstable=False,
        apply_transforms=False,
        unstable_color="black",
        stable_color="red",
        stability_legend=False,
        branches=None,
    ):
        self.cpaths = np.array([continuation_data], dtype=object).ravel()
        self._open_files = tuple(h5py.File(file, "r") for file in self.cpaths)
        branch_filter = set(branches) if branches else None
        entries = []
        entry_labels = []
        for path, h5f in zip(self.cpaths, self._open_files):
            if is_v2_file(h5f):
                bgrp = h5f["branches"]
                for bname in sorted(bgrp.keys()):
                    if branch_filter is not None and bname not in branch_filter:
                        continue
                    be = BranchEntry(h5f, path, bname, bgrp[bname], is_v2=True)
                    if be.nsolutions > 0:
                        entries.append(be)
                        entry_labels.append(be.label)
            else:
                if count_solutions(h5f) > 0:
                    if branch_filter is None or "(root)" in branch_filter or "branch_0" in branch_filter:
                        be = BranchEntry(h5f, path, "(root)", h5f, is_v2=False)
                        entries.append(be)
                        entry_labels.append(be.label)
                if "hopf_branches" in h5f:
                    hb_group = h5f["hopf_branches"]
                    for bname in sorted(hb_group.keys()):
                        if branch_filter is not None and bname not in branch_filter:
                            continue
                        be = BranchEntry(h5f, path, bname, hb_group[bname], is_v2=False)
                        if be.nsolutions > 0:
                            entries.append(be)
                            entry_labels.append(be.label)

        if not entries:
            raise RuntimeError("No matching solution branches found in the provided HDF5 file(s).")

        self.continuation_data = tuple(entries)
        self.entry_labels = tuple(entry_labels)
        self.fip = FileIndexPartition(self.continuation_data)
        self.profile_index = 0

        first_file = self._open_files[0]
        if is_v2_file(first_file) and "model" in first_file:
            mod = first_file["model"]
            raw_names = list(mod["state_names"].asstr()[:]) if "state_names" in mod else [f"u{i}" for i in range(int(mod.attrs["node"]))]
            partial = r"\frac{\partial}{\partial \xi} "
            fmt_names = []
            for nm in raw_names:
                if nm.startswith("d") and nm.endswith("/dxi"):
                    base = nm[1:-4]
                    fmt_names.append(f"${{{partial}{base.replace('_', '}_{')}}}$")
                else:
                    fmt_names.append(f"${{{nm.replace('_', '}_{')}}}$")
            self.names = tuple(fmt_names)

            if apply_transforms and ("transforms" in mod):
                tg = mod["transforms"]
                sidx = tg["state_indices"][...]
                shifts = tg["shifts"][...]
                scales = tg["scales"][...]
                self.transforms = [
                    (int(i), float(sh), float(sc))
                    for i, sh, sc in zip(sidx, shifts, scales)
                ]
            else:
                self.transforms = None
        else:
            cmdline = "".join(map(chr, first_file["meta_data/cmdline"][:]))
            spec_path = None
            for tok in cmdline.split():
                if tok.endswith(".json") and os.path.exists(tok):
                    spec_path = tok
                    break
            if spec_path is None:
                spec_path = cmdline.split()[2]
            with open(spec_path) as spec_file:
                partial = r"\frac{\partial}{\partial \xi} "
                spec = json.load(spec_file)
                names = np.array(list(spec["system"].keys()), object)
                diff_idx = self.continuation_data[0].diffusion_indices
                names = np.insert(
                    names, diff_idx + 1, [partial + name for name in names[diff_idx]]
                )
                self.names = tuple(f"${{{name.replace('_', '}_{')}}}$" for name in names)

                if apply_transforms and ("transforms" in spec):
                    transforms = []
                    transforms_dict = spec["transforms"]
                    sysvars = list(spec["system"].keys())
                    for varname, (shift, scale) in transforms_dict.items():
                        transforms.append((sysvars.index(varname), shift, scale))
                else:
                    transforms = None
                self.transforms = transforms

        has_steady_spec = any(e.has_spectrum() for e in self.continuation_data)
        has_floquet = any(e.has_floquet() for e in self.continuation_data)
        has_hopf = any(e.is_hopf for e in self.continuation_data)
        if (not has_steady_spec and not has_floquet) or no_stability:
            self.stability_data = None
        else:
            self.stability_data = True

        self.individual = individual
        self.has_hopf = has_hopf
        self._gs = None
        self._layout_mode = None
        self.kymo_ax = None

        if self.stability_data is None:
            if not individual:
                if has_hopf:
                    fig = plt.figure(num=fignum, figsize=(12, 6), layout="constrained")
                    self.figs = (fig,)
                    self._gs = gridspec.GridSpec(2, 2, figure=fig)
                    self.ax1 = fig.add_subplot(self._gs[0, :])
                    self.ax2 = fig.add_subplot(self._gs[1, :])
                    self.kymo_ax = fig.add_subplot(self._gs[0, 1])
                    self.kymo_ax.set_visible(False)
                    self.kymo_ax.set_in_layout(False)
                    self.kymo_ax.set_navigate(False)
                else:
                    fig, (self.ax1, self.ax2) = plt.subplots(
                        num=fignum, figsize=(9, 6), layout="constrained", nrows=2
                    )
                    self.figs = (fig,)
            else:
                fig1, self.ax1 = plt.subplots(layout="constrained")
                fig2, self.ax2 = plt.subplots(layout="constrained")
                if has_hopf:
                    fig_k, self.kymo_ax = plt.subplots(layout="constrained")
                    self.figs = (fig1, fig2, fig_k)
                else:
                    self.figs = (fig1, fig2)
            self.spectrum_ax = None
        else:
            if not individual:
                fig = plt.figure(figsize=(12, 6), layout="constrained")
                self.figs = (fig,)
                self._gs = gridspec.GridSpec(2, 2, figure=fig)
                self.ax1 = fig.add_subplot(self._gs[0, 0])
                self.ax2 = fig.add_subplot(self._gs[1, 0])
                self.spectrum_ax = fig.add_subplot(self._gs[:, 1])
                self.kymo_ax = fig.add_subplot(self._gs[0, 1])
                self.kymo_ax.set_visible(False)
                self.kymo_ax.set_in_layout(False)
                self.kymo_ax.set_navigate(False)
            else:
                fig1, self.ax1 = plt.subplots(layout="constrained")
                fig2, self.ax2 = plt.subplots(layout="constrained")
                fig3, self.spectrum_ax = plt.subplots(layout="constrained")
                if has_hopf:
                    fig4, self.kymo_ax = plt.subplots(layout="constrained")
                    self.figs = (fig1, fig2, fig3, fig4)
                else:
                    self.figs = (fig1, fig2, fig3)

        self.do_l2_norms = do_l2_norms
        self.do_apds = do_apds
        self.do_amplitude = do_amplitude
        self.do_period = do_period
        self.do_speed_extrema = do_speed_extrema
        self.apd_value = apd_value
        self.apd_thresh = apd_thresh
        self.apd_sample = apd_sample
        self.kymo_im = None
        self.kymo_hline = None
        self.hopf_tau = 0.5
        self._dragging_kymo_line = False
        self._current_hopf = None
        self._hopf_cache = {}
        self.unit_circle_line = None
        self._spec_xlabel = None
        self._spec_ylabel = None
        self.spectrum_mode = None
        self.dispersion_mode, *self.dispersion_mode_colors = dispersion_mode.split(":")

        self.solution_index = 0
        self.initialized = False
        self.all_plots = []
        self.shift_activated = False
        self.digits_entered = []
        self.shown_solutions = [0]
        self.actual_spatial_period = actual_spatial_period
        self.spatial_period_units = spatial_period_units
        self.wave_speed_units = wave_speed_units
        self.wave_profile_units = wave_profile_units
        self.center_wave = center_wave
        self.dispersion_labels = dispersion_labels
        self.hide_bifurcation_points = hide_bifurcation_points
        self.dashed_unstable = dashed_unstable
        self.unstable_color = unstable_color
        self.stable_color = stable_color
        self.stability_legend = stability_legend

        if fixed_solutions is not None:
            self.fixed_solutions = tuple(int(index) for index in fixed_solutions)
        else:
            self.fixed_solutions = None

        self._init_dispersion()
        if self.fixed_solutions is not None:
            for index in self.fixed_solutions:
                index = ((index % self.nsolutions) + self.nsolutions) % self.nsolutions
                self._init_solution_plot(index)
            if len(self.fixed_solutions) == 0:
                for fig in self.figs[1:]:
                    plt.close(fig)
                self.figs = self.figs[:1]
        else:
            self._init_solution_plot()
            self._init_listeners()

        if starting_extents is not None:
            self._set_starting_extents(starting_extents)

        self.initialized = True

    def _set_starting_extents(self, extents):
        for item in extents:
            index, *extent = item.split(":")
            index = int(index)
            assert len(extent) == 4, "extent syntax is index:xlo:xhi:ylo:yhi"
            xlo, xhi, ylo, yhi = map(eval, extent)
            if index == 0:
                self.ax1.set_xlim(xlo, xhi)
                self.ax1.set_ylim(ylo, yhi)
            elif index == 1:
                self.ax2.set_xlim(xlo, xhi)
                self.ax2.set_ylim(ylo, yhi)
            elif (index == 2) and (self.spectrum_ax is not None):
                self.spectrum_ax.set_xlim(xlo, xhi)
                self.spectrum_ax.set_ylim(ylo, yhi)
            elif (index == 3) and (self.kymo_ax is not None):
                self.kymo_ax.set_xlim(xlo, xhi)
                self.kymo_ax.set_ylim(ylo, yhi)

    def _apply_layout(self, hopf_mode: bool):
        if self._layout_mode == hopf_mode:
            return
        self._layout_mode = hopf_mode
        if self.individual:
            return
        if self._gs is None:
            return
        if self.stability_data is not None:
            if hopf_mode:
                self.ax1.set_subplotspec(self._gs[0, 0])
                self.spectrum_ax.set_subplotspec(self._gs[1, 0])
                self.kymo_ax.set_subplotspec(self._gs[0, 1])
                self.ax2.set_subplotspec(self._gs[1, 1])
                self.kymo_ax.set_in_layout(True)
                self.kymo_ax.set_visible(True)
                self.kymo_ax.set_navigate(True)
            else:
                self.kymo_ax.set_visible(False)
                self.kymo_ax.set_in_layout(False)
                self.kymo_ax.set_navigate(False)
                self.ax1.set_subplotspec(self._gs[0, 0])
                self.ax2.set_subplotspec(self._gs[1, 0])
                self.spectrum_ax.set_subplotspec(self._gs[:, 1])
        else:
            if hopf_mode:
                self.ax1.set_subplotspec(self._gs[0, 0])
                self.kymo_ax.set_subplotspec(self._gs[0, 1])
                self.ax2.set_subplotspec(self._gs[1, 1])
                self.kymo_ax.set_in_layout(True)
                self.kymo_ax.set_visible(True)
                self.kymo_ax.set_navigate(True)
            else:
                self.kymo_ax.set_visible(False)
                self.kymo_ax.set_in_layout(False)
                self.kymo_ax.set_navigate(False)
                self.ax1.set_subplotspec(self._gs[0, :])
                self.ax2.set_subplotspec(self._gs[1, :])

    def _update_hopf_profile(self, reset_lims=False):
        if self._current_hopf is None:
            return
        kymo, tau_grid, x_grid, T_val, elem_data, x_lo, x_end, xform = (
            self._current_hopf
        )
        t_curr = self.hopf_tau * T_val
        if elem_data is not None:
            xi_el, y_prof = _sample_hopf_profile_exact(elem_data, self.hopf_tau)
            x_prof = x_lo + (x_end - x_lo) * xi_el
            if xform is not None:
                shift, scale = xform
                y_prof = y_prof * scale - shift
        else:
            x_prof = x_grid
            y_prof = _sample_hopf_profile(kymo, tau_grid, self.hopf_tau)
        self.sol_line.set_data(x_prof, y_prof)
        if self.kymo_hline is not None:
            self.kymo_hline.set_ydata([t_curr, t_curr])
        if reset_lims:
            self.ax2.set_xlim(float(x_lo), float(x_end))
            ymin = float(np.min(kymo))
            ymax = float(np.max(kymo))
            dy = ymax - ymin
            pad = 0.05 * dy if dy > 0 else 0.05
            self.ax2.set_ylim(ymin - pad, ymax + pad)
        self.ax2.set_title(f"$t = {t_curr:.4f}$ ($\\tau = {self.hopf_tau:.3f}$)")

    def reset(self):
        self.ax1.cla()
        self.ax2.cla()
        if self.stability_data is not None:
            self.spectrum_ax.cla()
        if self.kymo_ax is not None:
            self.kymo_ax.cla()
        self.kymo_im = None
        self.kymo_hline = None
        self.unit_circle_line = None
        self._spec_xlabel = None
        self._spec_ylabel = None
        self.spectrum_mode = None
        self._layout_mode = None
        self._current_hopf = None
        self._hopf_cache.clear()
        self.hopf_tau = 0.5
        self.all_plots.clear()

        self.initialized = False
        self._init_dispersion()
        self._init_solution_plot(self.solution_index)
        self.initialized = True

    def _default_dispersion_colors(self, ax, alpha, c, stability, c_upper=None):
        points = np.c_[alpha, c].reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        cmap = ListedColormap([self.unstable_color, self.stable_color])
        bounds = [0, 0.5, 1]
        norm = BoundaryNorm(bounds, cmap.N)
        lc = LineCollection(segments, cmap=cmap, norm=norm, picker=10)
        lc.set_array(np.array(stability))
        self.disp_line = ax.add_collection(lc)
        lc.set_linewidth(2)

        if (c_upper is not None) and np.isfinite(c_upper).any():
            points_u = np.c_[alpha, c_upper].reshape(-1, 1, 2)
            segments_u = np.concatenate([points_u[:-1], points_u[1:]], axis=1)
            lc_u = LineCollection(segments_u, cmap=cmap, norm=norm, picker=10)
            lc_u.set_array(np.array(stability))
            ax.add_collection(lc_u)
            lc_u.set_linewidth(2)

        if self.dashed_unstable:
            alpha_copy = alpha.copy()
            c_copy = c.copy()
            mask = (stability == 1) | (stability == -1)
            alpha_copy[mask] = np.nan
            c_copy[mask] = np.nan
            ax.plot(
                alpha_copy,
                c_copy,
                linestyle=(3, (3, 3)),
                color=ax.get_facecolor(),
                linewidth=lc.get_linewidth() * 1.05,
            )
            if (c_upper is not None) and np.isfinite(c_upper).any():
                cu_copy = c_upper.copy()
                cu_copy[mask] = np.nan
                ax.plot(
                    alpha_copy,
                    cu_copy,
                    linestyle=(3, (3, 3)),
                    color=ax.get_facecolor(),
                    linewidth=lc.get_linewidth() * 1.05,
                )

        if (stability != -1).any() and self.stability_legend:
            ax.plot([], [], color=self.stable_color, label="stable")
            ax.plot([], [], color=self.unstable_color, label="unstable")
            ax.legend()

    def _multi_colored_dispersion_colors(self, ax, alpha, c, stability, c_upper=None):
        if not self.dispersion_mode_colors:
            raise RuntimeError("need to specify color list")
        colors = self.dispersion_mode_colors[0].split(",")
        n_entries = len(self.continuation_data)
        if len(colors) < n_entries:
            raise RuntimeError(f"need to specify at least {n_entries} colors")

        points = np.c_[alpha, c].reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        cmap = ListedColormap(colors)
        N = max(2, n_entries)
        bounds = np.arange(N)
        bounds = np.insert(
            bounds.astype(float), bounds[1:], 0.5 * (bounds[:-1] + bounds[1:])
        )
        stability = [self.fip.index(i, False) for i in range(len(c))]
        norm = BoundaryNorm(bounds, max(2, cmap.N))
        lc = LineCollection(segments, cmap=cmap, norm=norm, picker=10)
        lc.set_array(np.array(stability))
        self.disp_line = ax.add_collection(lc)
        lc.set_linewidth(2)

        if (c_upper is not None) and np.isfinite(c_upper).any():
            points_u = np.c_[alpha, c_upper].reshape(-1, 1, 2)
            segments_u = np.concatenate([points_u[:-1], points_u[1:]], axis=1)
            lc_u = LineCollection(segments_u, cmap=cmap, norm=norm, picker=10)
            lc_u.set_array(np.array(stability))
            ax.add_collection(lc_u)
            lc_u.set_linewidth(2)

        if self.dispersion_labels is None:
            return
        if len(self.dispersion_labels) not in (len(self.cpaths), n_entries):
            print(self.dispersion_labels)
            raise RuntimeError(f"expected {n_entries} labels")

        for i, label in enumerate(self.dispersion_labels):
            ax.plot([], [], color=cmap(float(i)), label=label)
        ax.legend()

    def _color_mapped_dispersion_colors(self, ax, alpha, c, stability, c_upper=None):
        if not self.dispersion_mode_colors:
            raise RuntimeError("need to specify color map")
        cmap = plt.get_cmap(self.dispersion_mode_colors[0])
        points = np.c_[alpha, c].reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        N = max(2, len(self.continuation_data))
        bounds = np.arange(N)
        bounds = np.insert(
            bounds.astype(float), bounds[1:], 0.5 * (bounds[:-1] + bounds[1:])
        )
        stability = [self.fip.index(i, False) for i in range(len(c))]
        lc = LineCollection(
            segments, cmap=cmap, picker=10, norm=Normalize(0, N - 1, clip=True)
        )
        lc.set_array(np.array(stability))
        self.disp_line = ax.add_collection(lc)
        lc.set_linewidth(2)

        if (c_upper is not None) and np.isfinite(c_upper).any():
            points_u = np.c_[alpha, c_upper].reshape(-1, 1, 2)
            segments_u = np.concatenate([points_u[:-1], points_u[1:]], axis=1)
            lc_u = LineCollection(
                segments_u, cmap=cmap, picker=10, norm=Normalize(0, N - 1, clip=True)
            )
            lc_u.set_array(np.array(stability))
            ax.add_collection(lc_u)
            lc_u.set_linewidth(2)

        if self.dispersion_labels is None:
            return
        if len(self.dispersion_labels) not in (
            len(self.cpaths),
            len(self.continuation_data),
        ):
            print(self.dispersion_labels)
            raise RuntimeError(f"expected {len(self.continuation_data)} labels")

        for i, label in enumerate(self.dispersion_labels):
            _color = i / max(1, len(self.dispersion_labels) - 1)
            ax.plot([], [], color=cmap(_color), label=label)
        ax.legend()

    def _init_dispersion(self, ax=None):
        if ax is None:
            ax = self.ax1

        first_file = self._open_files[0]
        if is_v2_file(first_file) and "continuation_parameter" in first_file.attrs:
            raw_p = first_file.attrs["continuation_parameter"]
            param = raw_p.decode("utf-8") if isinstance(raw_p, bytes) else str(raw_p)
        else:
            base_parts = os.path.basename(self.cpaths[0]).split("-")
            param = base_parts[2] if len(base_parts) >= 3 else "param"
        if param == "GNa":
            param = "g_Na"
        elif param == "eps":
            param = r"\varepsilon"
        if param == "sps":
            if self.actual_spatial_period:
                label = r"$\Lambda$"
                if self.spatial_period_units is not None:
                    label = f"{label} ({self.spatial_period_units})"
                ax.set_xlabel(label)
            else:
                ax.set_xlabel(r"$\Lambda / \Lambda_0$")
        else:
            param = "_".join(f"{{{item}}}" for item in param.split("_"))
            param = f"${param}$"
            ax.set_xlabel(param)
        if self.wave_speed_units is not None:
            ax.set_ylabel(f"wave speed ({self.wave_speed_units})")
        else:
            ax.set_ylabel("wave speed")

        c_all = []
        c_upper_all = []
        alpha_all = []
        stability_all = []
        solution_types = []
        for entry in self.continuation_data:
            nsolutions = entry.nsolutions
            pmask = entry.pmask
            hopf_mode = entry.is_hopf
            c_upper = np.full(nsolutions, np.nan)

            if entry.is_v2 and "summary" in entry.group:
                sg = entry.group["summary"]
                alpha = np.asarray(sg["parameter"][...], dtype=np.float64)
                c = np.asarray(sg["wave_speed"][...], dtype=np.float64)
                st_arr = np.asarray(sg["solution_type"][...], dtype=int)
                solution_types.extend(st_arr.tolist())

                if hopf_mode:
                    if self.do_amplitude and "amplitude" in sg:
                        c = np.asarray(sg["amplitude"][...], dtype=np.float64)
                    elif self.do_period and "period" in sg:
                        c = np.asarray(sg["period"][...], dtype=np.float64)
                    elif self.do_l2_norms and "norm_l2" in sg:
                        c = np.asarray(sg["norm_l2"][...], dtype=np.float64)

                if self.stability_data and "n_unstable" in sg:
                    nu_arr = np.asarray(sg["n_unstable"][...], dtype=int)
                    stability = [(-1 if nu < 0 else (nu == 0)) for nu in nu_arr]
                else:
                    stability = [-1] * nsolutions
            else:
                stability = []
                c, alpha = np.empty((2, nsolutions))
                for k in range(nsolutions):
                    sk = entry.sol(k)
                    c[k], alpha[k] = sk["p"][...][pmask]
                    solution_types.append(int(sk["stype"][0]))
                    if hopf_mode:
                        if self.do_amplitude:
                            c[k] = sk["amplitude"][0]
                        elif self.do_period:
                            c[k] = sk["T"][0]
                        elif self.do_l2_norms:
                            c[k] = sk["norm_l2"][0]
                        if self.stability_data and ("floquet" in sk):
                            stable = int(sk["floquet/n_unstable"][0]) == 0
                            stability.append(stable)
                        else:
                            stability.append(-1)
                    else:
                        if self.stability_data and ("spectrum" in sk):
                            evals = get_eigenvalues(entry.sols, f"{k}/spectrum")
                            evals = evals[0] + 1j * evals[1]
                            evals = evals - evals[abs(evals).argmin()].real
                            stable = (evals.real <= 0).all()
                            stability.append(stable)
                        else:
                            stability.append(-1)

            if hopf_mode:
                if self.do_amplitude:
                    ax.set_ylabel(r"amplitude $A$")
                elif self.do_period:
                    ax.set_ylabel(r"period $T$")
                elif self.do_l2_norms:
                    ax.set_ylabel(r"$\|u\|_2$")
                elif self.do_speed_extrema:
                    c, c_upper = gen_hopf_speed_extrema(entry)
                elif self.do_apds:
                    c, apd_min, apd_max = gen_hopf_apds(entry, self.apd_value, apd_thresh=self.apd_thresh)
                    ax.plot(alpha, apd_min, "--", lw=1, alpha=0.6, color="gray")
                    ax.plot(alpha, apd_max, "--", lw=1, alpha=0.6, color="gray")
                    if self.wave_speed_units is not None:
                        ax.set_ylabel(f"APD{self.apd_value} ({self.wave_speed_units})")
                    else:
                        ax.set_ylabel(f"APD{self.apd_value}")
            else:
                if getattr(entry, "is_two_param", False) and (not self.do_l2_norms) and (not self.do_apds):
                    if entry.is_v2 and "summary/parameter2" in entry.group:
                        c = np.asarray(entry.group["summary/parameter2"][...], dtype=np.float64)
                    if entry.param2_name:
                        ax.set_ylabel(entry.param2_name)
                elif self.do_l2_norms:
                    c = gen_l2_norms(entry)
                    ax.set_ylabel(r"$\|u(\xi)\|_2$")
                elif self.do_apds:
                    c = gen_apds(
                        entry,
                        self.apd_value,
                        apd_thresh=self.apd_thresh,
                        apd_sample=self.apd_sample,
                    )
                    if self.wave_speed_units is not None:
                        ax.set_ylabel(f"APD{self.apd_value} ({self.wave_speed_units})")
                    else:
                        ax.set_ylabel(f"APD{self.apd_value}")

            if c_all:
                c_all.append(np.nan)
                c_upper_all.append(np.nan)
                alpha_all.append(np.nan)
                stability_all.append(False)
                solution_types.append(-1)

            c_all.extend(c)
            c_upper_all.extend(c_upper)
            alpha_all.extend(alpha)
            stability_all.extend(stability)

        # set bounds
        self.nsolutions = len(c_all)
        c = self.c = np.array(c_all)
        c_upper = self.c_upper = np.array(c_upper_all)
        alpha = self.alpha = np.array(alpha_all)
        if (param == "sps") and self.actual_spatial_period:
            self.alpha *= self.continuation_data[0].L0
        c_finite = c[np.isfinite(c)]
        cu_finite = c_upper[np.isfinite(c_upper)]
        c_min = float(min(c_finite.min(), cu_finite.min())) if cu_finite.size else float(c_finite.min())
        c_max = float(max(c_finite.max(), cu_finite.max())) if cu_finite.size else float(c_finite.max())
        alpha_min = alpha[np.isfinite(alpha)].min()
        alpha_max = alpha[np.isfinite(alpha)].max()
        stability = np.array(stability_all)
        dx = alpha_max - alpha_min
        dy = c_max - c_min
        ax.set_xlim(alpha_min - 0.05 * dx, alpha_max + 0.05 * dx)
        ax.set_ylim(c_min - 0.05 * dy, c_max + 0.05 * dy)

        # set colors
        if self.dispersion_mode == "default":
            self._default_dispersion_colors(ax, alpha, c, stability, c_upper=c_upper)
        elif self.dispersion_mode == "multi":
            self._multi_colored_dispersion_colors(ax, alpha, c, stability, c_upper=c_upper)
        elif self.dispersion_mode == "cmap":
            self._color_mapped_dispersion_colors(ax, alpha, c, stability, c_upper=c_upper)
        else:
            raise RuntimeError(f"dispersion mode '{self.dispersion_mode}' is not valid")

        if not self.hide_bifurcation_points:
            solution_types = np.array(solution_types)
            bif_specs = (
                (SADDLE_NODE, "violet", 13, "s", None),
                (TORUS_POINT, "limegreen", 13, "o", None),
                (BRANCH_POINT, "violet", 13, "^", None),
                (FOLD_PERIODIC, "darkorange", 14, "s", None),
                (PERIOD_DOUBLING, "deepskyblue", 14, "D", None),
                (NEIMARK_SACKER, "gold", 14, "*", 70),
                (STANDING_WAVE, "crimson", 14, "P", 70),
                (CUSP, "magenta", 15, "v", 70),
                (BOGDANOV_TAKENS, "red", 15, "*", 90),
                (GENERALIZED_HOPF, "darkorange", 15, "p", 70),
                (ZERO_HOPF, "cyan", 15, "h", 70),
                (DOUBLE_HOPF, "lime", 15, "H", 70),
                (FOLD_FLIP, "dodgerblue", 15, "X", 70),
            )
            for btype, bcolor, bzorder, bmarker, bsize in bif_specs:
                mask = solution_types == btype
                if not mask.any():
                    continue
                kw = {"c": bcolor, "zorder": bzorder, "marker": bmarker}
                if bsize is not None:
                    kw["s"] = bsize
                ax.scatter(alpha[mask], c[mask], **kw)
                um = mask & np.isfinite(c_upper)
                if um.any():
                    ax.scatter(alpha[um], c_upper[um], **kw)

    def _init_solution_plot(self, index=0):
        ax1 = self.ax1
        ax2 = self.ax2
        file_idx = self.fip.index(index)
        entry = self.continuation_data[file_idx]

        s = entry.nstages
        self.node = entry.node
        self.gauss = 0.5 * (np.polynomial.legendre.leggauss(s)[0] + 1)

        (self.sol_dot,) = ax1.plot(self.alpha[:1], self.c[:1], "o")
        (self.sol_line,) = ax2.plot([], [])
        self.all_plots.append(self.sol_dot)
        self.all_plots.append(self.sol_line)
        if self.actual_spatial_period:
            label = "$x$"
            if self.spatial_period_units is not None:
                label = f"{label} ({self.spatial_period_units})"
            ax2.set_xlabel(label)
        else:
            ax2.set_xlabel(r"$\xi$")
        if self.stability_data is not None:
            self.spectrum_points = self.spectrum_ax.scatter
            self.spectrum_sc = self.spectrum_ax.scatter(
                [], [], c=self.sol_line.get_color(), s=6, zorder=13
            )
            self.spectrum_mode = None
        self._plot_solution_at_index(index)

    def _update_inactive_solutions(self):
        for index, line in zip(self.shown_solutions[:-1], self.ax2.get_lines()):
            entry = self.continuation_data[self.fip.index(index)]
            if entry.is_hopf:
                continue
            sol_idx = index - self.fip.partitions[self.fip.index(index)][0]
            t, y = entry.read_profile(sol_idx, self.profile_index, self.actual_spatial_period, self.center_wave)
            if self.transforms is not None:
                for t_idx, shift, scale in self.transforms:
                    if t_idx == self.profile_index:
                        y = y * scale - shift
                        break
            line.set_data(t, y)

    def _plot_solution_at_index(self, index):
        index = ((index % self.nsolutions) + self.nsolutions) % self.nsolutions
        file_idx = self.fip.index(index)
        entry = self.continuation_data[file_idx]
        sol_index = index - self.fip.partitions[file_idx][0]
        hopf_mode = entry.is_hopf
        self.node = entry.node

        if np.isfinite(self.c_upper[index]):
            self.sol_dot.set_data(
                [self.alpha[index], self.alpha[index]],
                [self.c[index], self.c_upper[index]],
            )
        else:
            self.sol_dot.set_data(self.alpha[[index]], self.c[[index]])

        if hopf_mode:
            self._apply_layout(True)
            sol_grp = entry.sol(sol_index)
            cache_key = (file_idx, sol_index, self.profile_index)
            cached = self._hopf_cache.get(cache_key)
            if cached is None:
                cached = _reconstruct_hopf_data(entry, sol_index, self.profile_index)
                if cached is not None:
                    if len(self._hopf_cache) >= 32:
                        self._hopf_cache.pop(next(iter(self._hopf_cache)))
                    self._hopf_cache[cache_key] = cached
            if cached is not None:
                kymo, elem_data = cached
                tau_grid = np.linspace(0.0, 1.0, kymo.shape[0])
            else:
                elem_data = None
                kymo = sol_grp["kymograph"][:, :, self.profile_index]
                if "tau" in sol_grp:
                    tau_grid = sol_grp["tau"][...]
                else:
                    tau_grid = np.linspace(0.0, 1.0, kymo.shape[0])

            xform = None
            if self.transforms is not None:
                for t_idx, shift, scale in self.transforms:
                    if t_idx == self.profile_index:
                        kymo = kymo * scale - shift
                        xform = (shift, scale)
                        break
            x_hi = entry.domain_length(sol_index) if self.actual_spatial_period else 1.0
            T_val = entry.read_scalar(sol_index, "T", 0.0)
            c_val = entry.read_scalar(sol_index, "wave_speed", entry.read_scalar(sol_index, "c", sol_grp["p"][0]))
            A_val = entry.read_scalar(sol_index, "amplitude", 0.0)
            x_lo = (
                -0.5 * x_hi
                if (self.actual_spatial_period and self.center_wave)
                else 0.0
            )
            x_end = (
                0.5 * x_hi
                if (self.actual_spatial_period and self.center_wave)
                else x_hi
            )
            x_grid = np.linspace(x_lo, x_end, kymo.shape[1])

            kax = self.kymo_ax
            if self.kymo_im is None:
                self.kymo_im = kax.imshow(
                    kymo,
                    aspect="auto",
                    origin="lower",
                    extent=[x_lo, x_end, 0.0, T_val],
                    cmap="viridis",
                )
            else:
                self.kymo_im.set_visible(True)
                self.kymo_im.set_data(kymo)
                self.kymo_im.set_extent([x_lo, x_end, 0.0, T_val])
                self.kymo_im.autoscale()
            if self.kymo_hline is None:
                self.kymo_hline = kax.axhline(
                    self.hopf_tau * T_val,
                    color="white",
                    linestyle="--",
                    linewidth=1.6,
                    zorder=10,
                )
            else:
                self.kymo_hline.set_visible(True)

            kax.set_xlim(x_lo, x_end)
            kax.set_ylim(0.0, T_val)
            kax.set_xlabel(self.ax2.get_xlabel())
            kax.set_ylabel(r"time $t$")
            if np.isfinite(self.c_upper[index]):
                kax.set_title(
                    f"{self.names[self.profile_index]}  |  T={T_val:.4f}, c=[{self.c[index]:.4f}, {self.c_upper[index]:.4f}], A={A_val:.3e}"
                )
            else:
                kax.set_title(
                    f"{self.names[self.profile_index]}  |  T={T_val:.4f}, c={c_val:.4f}, A={A_val:.3e}"
                )

            for line in self.ax2.get_lines():
                if line is not self.sol_line:
                    line.set_visible(False)
            self._current_hopf = (
                kymo,
                tau_grid,
                x_grid,
                T_val,
                elem_data,
                x_lo,
                x_end,
                xform,
            )
            self._update_hopf_profile(reset_lims=True)
            ylabel = self.names[self.profile_index]
            if self.wave_profile_units is not None:
                ylabel = f"{ylabel} ({self.wave_profile_units})"
            self.ax2.set_ylabel(ylabel)

            if self.stability_data is not None:
                if self.unit_circle_line is None:
                    th = np.linspace(0, 2 * np.pi, 256)
                    (self.unit_circle_line,) = self.spectrum_ax.plot(
                        np.cos(th), np.sin(th), "--", color="gray", lw=1.0, zorder=1
                    )
                else:
                    self.unit_circle_line.set_visible(True)
                if "floquet" in sol_grp:
                    x, y = get_floquet_multipliers(entry.sols, f"{sol_index}/floquet")
                else:
                    x, y = [], []
                self.spectrum_sc.set_offsets(np.c_[x, y])
                self.spectrum_sc.set_sizes([16])
                lim = 1.35
                if len(x) > 0:
                    lim = max(1.35, 1.15 * float(np.max(np.hypot(x, y))))
                if (not self.initialized) or (self.spectrum_mode != "hopf"):
                    self.spectrum_ax.set_xlim(-lim, lim)
                    self.spectrum_ax.set_ylim(-lim, lim)
                self.spectrum_ax.set_aspect("equal", adjustable="box")
                if self._spec_xlabel is not None:
                    self._spec_xlabel.set_visible(False)
                if self._spec_ylabel is not None:
                    self._spec_ylabel.set_visible(False)
                self.spectrum_ax.set_xlabel(r"$\mathrm{Re}(\mu)$")
                self.spectrum_ax.set_ylabel(r"$\mathrm{Im}(\mu)$")
                self.spectrum_ax.spines[["top", "right"]].set_visible(False)
                self.spectrum_ax.spines[["left", "bottom"]].set_position(("axes", 0.0))
                self.spectrum_mode = "hopf"
        else:
            self._apply_layout(False)
            self._current_hopf = None
            if self.kymo_im is not None:
                self.kymo_im.set_visible(False)
            if self.kymo_hline is not None:
                self.kymo_hline.set_visible(False)
            for line in self.ax2.get_lines():
                line.set_visible(True)
            self.ax2.set_title("")
            t, y = entry.read_profile(sol_index, self.profile_index, self.actual_spatial_period, self.center_wave)
            if self.transforms is not None:
                for t_idx, shift, scale in self.transforms:
                    if t_idx == self.profile_index:
                        y = y * scale - shift
                        break

            self.sol_line.set_data(t, y)
            self.ax2.relim()
            self.ax2.autoscale_view(True, True, True)
            ylabel = self.names[self.profile_index]
            if self.wave_profile_units is not None:
                ylabel = f"{ylabel} ({self.wave_profile_units})"
            self.ax2.set_ylabel(ylabel)

            if self.stability_data is not None:
                if self.unit_circle_line is not None:
                    self.unit_circle_line.set_visible(False)
                self.spectrum_ax.set_aspect("auto")
                if f"{sol_index}/spectrum" in entry.sols:
                    x, y = get_eigenvalues(entry.sols, f"{sol_index}/spectrum")
                else:
                    x, y = np.array([]), np.array([])
                self.spectrum_sc.set_offsets(np.c_[x, y])
                self.spectrum_sc.set_sizes([6])
                if len(x) > 0:
                    self.spectrum_ax.dataLim.update_from_data_xy(
                        np.column_stack([x, y]), ignore=True
                    )
                    if (not self.initialized) or (self.spectrum_mode != "steady"):
                        dx = float(x.max() - x.min()) or 1.0
                        dy = float(y.max() - y.min()) or 1.0
                        self.spectrum_ax.set_xlim(
                            float(x.min()) - 0.05 * dx, float(x.max()) + 0.05 * dx
                        )
                        self.spectrum_ax.set_ylim(
                            float(y.min()) - 0.05 * dy, float(y.max()) + 0.05 * dy
                        )
                self.spectrum_ax.set_xlabel("")
                self.spectrum_ax.set_ylabel("")
                if self._spec_xlabel is None:
                    self._spec_xlabel = self.spectrum_ax.annotate(
                        r"$\mathrm{Re}(\lambda)$",
                        xy=(1, 0),
                        xycoords=("axes fraction", "data"),
                        xytext=(-4, 4),
                        textcoords="offset points",
                        ha="right",
                        va="bottom",
                    )
                    self._spec_xlabel.set_in_layout(False)
                else:
                    self._spec_xlabel.set_visible(True)
                if self._spec_ylabel is None:
                    self._spec_ylabel = self.spectrum_ax.annotate(
                        r"$\mathrm{Im}(\lambda)$",
                        xy=(0, 1),
                        xycoords=("data", "axes fraction"),
                        xytext=(-6, -4),
                        textcoords="offset points",
                        ha="right",
                        va="top",
                    )
                    self._spec_ylabel.set_in_layout(False)
                else:
                    self._spec_ylabel.set_visible(True)
                self.spectrum_ax.spines[["top", "right"]].set_visible(False)
                self.spectrum_ax.spines[["left", "bottom"]].set_position("zero")
                self.spectrum_mode = "steady"

        if self.initialized:
            for fig in self.figs:
                if _RENDERING:
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
            if _RENDERING:
                plt.pause(1e-4)
        else:
            for fig in self.figs:
                if _RENDERING:
                    fig.canvas.draw_idle()

    def on_pick(self, event):
        self.solution_index = event.ind[0]
        self.shown_solutions[-1] = self.solution_index
        self._plot_solution_at_index(self.solution_index)
        for fig in self.figs:
            if _RENDERING:
                fig.canvas.draw_idle()

    def show(self):
        plt.show()

    def on_press(self, event):
        if (event.key == "up") or (event.key == "n"):
            self.solution_index += 1
            self.solution_index = (
                (self.solution_index % self.nsolutions) + self.nsolutions
            ) % self.nsolutions
            if not np.isfinite(self.c[self.solution_index]):
                self.solution_index += 1
            self.shown_solutions[-1] = self.solution_index
            self._plot_solution_at_index(self.solution_index)
        elif (event.key == "down") or (event.key == "b"):
            self.solution_index -= 1
            self.solution_index = (
                (self.solution_index % self.nsolutions) + self.nsolutions
            ) % self.nsolutions
            if not np.isfinite(self.c[self.solution_index]):
                self.solution_index -= 1
            self.shown_solutions[-1] = self.solution_index
            self._plot_solution_at_index(self.solution_index)
        elif event.key == "tab":
            self.shown_solutions.append(self.solution_index)
            self._init_solution_plot(self.solution_index)
            self._plot_solution_at_index(self.solution_index)
        elif event.key == "escape":
            self.reset()
        elif event.key == "i":
            file_index = self.fip.index(self.solution_index)
            entry = self.continuation_data[file_index]
            index = self.solution_index - self.fip.partitions[file_index][0]
            print()
            print(f"file                   : {entry.path}")
            print(f"branch                 : {entry.branch_name} ({entry.branch_type})")
            print(f"solution index         : {index}")
            print(f"parameter value        : {self.alpha[self.solution_index]}")
            if self.stability_data is not None:
                wr, wi = self.spectrum_sc.get_offsets().T
                sizes = np.hypot(wr, wi)
                if sizes.size:
                    wr -= wr[sizes.argmin()]
                    mask = wr > 0
                    print(f"unstable eigenvalues   : {wr[mask] + 1j * wi[mask]!s}")
                    print(f"# unstable eigenvalues : {mask.sum()}")
                    print(f"approximate error      : {sizes.min()}")
        elif event.key == "shift":
            if self.shift_activated and self.digits_entered:
                self.profile_index = int("".join(self.digits_entered)) % len(self.names)
                self.digits_entered.clear()
                self._update_inactive_solutions()
                self._plot_solution_at_index(self.solution_index)
            else:
                self.shift_activated = True
                self.digits_entered.clear()
        elif event.key.isdigit():
            self.digits_entered.append(event.key)

    def _set_hopf_time_from_y(self, y_val):
        if self._current_hopf is None:
            return
        T_val = self._current_hopf[3]
        if T_val <= 0.0:
            return
        self.hopf_tau = float(np.clip(y_val / T_val, 0.0, 1.0))
        self._update_hopf_profile(reset_lims=False)
        if _RENDERING:
            if self.kymo_ax is not None:
                self.kymo_ax.figure.canvas.draw_idle()
            self.ax2.figure.canvas.draw_idle()

    def on_kymo_press(self, event):
        if self.kymo_ax is None or self._current_hopf is None:
            return
        if event.inaxes is not self.kymo_ax or event.button != 1 or event.ydata is None:
            return
        toolbar = getattr(event.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return
        self._dragging_kymo_line = True
        self._set_hopf_time_from_y(event.ydata)

    def on_kymo_motion(self, event):
        if (
            not self._dragging_kymo_line
            or self.kymo_ax is None
            or self._current_hopf is None
        ):
            return
        if event.inaxes is self.kymo_ax and event.ydata is not None:
            y_val = event.ydata
        else:
            _, y_val = self.kymo_ax.transData.inverted().transform((event.x, event.y))
        self._set_hopf_time_from_y(y_val)

    def on_kymo_release(self, event):
        if event.button == 1:
            self._dragging_kymo_line = False

    def _init_listeners(self):
        self.figs[0].canvas.mpl_connect("pick_event", self.on_pick)
        for fig in self.figs:
            fig.canvas.mpl_connect("key_press_event", self.on_press)
        if self.kymo_ax is not None:
            kfig = self.kymo_ax.figure
            kfig.canvas.mpl_connect("button_press_event", self.on_kymo_press)
            kfig.canvas.mpl_connect("motion_notify_event", self.on_kymo_motion)
            kfig.canvas.mpl_connect("button_release_event", self.on_kymo_release)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("files", nargs="*")
    parser.add_argument("--rc-file", default=None)
    parser.add_argument("--save", default=None)
    parser.add_argument("--dispersion-mode", default="default")
    parser.add_argument("--l2", default=False, action="store_true")
    parser.add_argument("--apd", default=False, action="store_true")
    parser.add_argument("--amplitude", default=False, action="store_true")
    parser.add_argument("--period", default=False, action="store_true")
    parser.add_argument("--speed-extrema", default=False, action="store_true")
    parser.add_argument("--individual", default=False, action="store_true")
    parser.add_argument("--no-stability", default=False, action="store_true")
    parser.add_argument("--apd-value", default=90, type=int)
    parser.add_argument("--apd-thresh", default=None, type=float)
    parser.add_argument("--apd-sample", default=10000, type=int)
    parser.add_argument("--actual-spatial-period", default=False, action="store_true")
    parser.add_argument("--center-wave", default=False, action="store_true")
    parser.add_argument("--spatial-period-units", default=None)
    parser.add_argument("--wave-speed-units", default=None)
    parser.add_argument("--wave-profile-units", default=None)
    parser.add_argument("--dispersion-labels", nargs="*", default=None)
    parser.add_argument("--branch", nargs="*", default=None)
    parser.add_argument("--hide-bifurcation-points", default=False, action="store_true")
    parser.add_argument("--fixed-solutions", nargs="*", default=None)
    parser.add_argument("--print-rc-file", default=False, action="store_true")
    parser.add_argument("--starting-extents", nargs="*", default=None)
    parser.add_argument("--dashed-unstable", default=False, action="store_true")
    parser.add_argument("--apply-transforms", default=False, action="store_true")
    parser.add_argument("--unstable-color", default="black")
    parser.add_argument("--stable-color", default="red")
    parser.add_argument("--stability-legend", default=False, action="store_true")

    args = parser.parse_args()

    setup_rcparams(args.rc_file)

    if args.print_rc_file:
        print_rcparams()

    if not args.files:
        exit()

    curve = DispersionCurve(
        args.files,
        do_l2_norms=args.l2,
        do_apds=args.apd,
        do_amplitude=args.amplitude,
        do_period=args.period,
        do_speed_extrema=args.speed_extrema,
        apd_value=args.apd_value,
        apd_thresh=args.apd_thresh,
        apd_sample=args.apd_sample,
        individual=args.individual,
        no_stability=args.no_stability,
        dispersion_mode=args.dispersion_mode,
        actual_spatial_period=args.actual_spatial_period,
        spatial_period_units=args.spatial_period_units,
        wave_speed_units=args.wave_speed_units,
        wave_profile_units=args.wave_profile_units,
        center_wave=args.center_wave,
        dispersion_labels=args.dispersion_labels,
        hide_bifurcation_points=args.hide_bifurcation_points,
        fixed_solutions=args.fixed_solutions,
        starting_extents=args.starting_extents,
        dashed_unstable=args.dashed_unstable,
        apply_transforms=args.apply_transforms,
        stable_color=args.stable_color,
        unstable_color=args.unstable_color,
        stability_legend=args.stability_legend,
        branches=args.branch,
    )
    if args.save is not None:
        save_dir = os.path.dirname(args.save)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        if args.individual and (len(curve.figs) > 1):
            base, ext = os.path.splitext(args.save)
            for i, fig in enumerate(curve.figs):
                fig.savefig(f"{base}-{i}{ext}")
        else:
            curve.figs[0].savefig(args.save)

    else:
        curve.show()
