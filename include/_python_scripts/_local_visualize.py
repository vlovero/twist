import argparse
import sys
import numpy as np
import h5py


BIF_SHORT = {
    0: "RG",
    1: "LP",
    2: "BP",
    3: "HB",
    4: "LPC",
    5: "PD",
    6: "NS",
}

BIF_COLORS = {
    1: "#d62728",  # LP
    2: "#9467bd",  # BP
    3: "#2ca02c",  # HB
    4: "#ff7f0e",  # LPC
    5: "#e377c2",  # PD
    6: "#17becf",  # NS
}


def scalar_int(dataset):
    return int(np.asarray(dataset[()]).reshape(-1)[0])


def scalar_float(dataset):
    return float(np.asarray(dataset[()]).reshape(-1)[0])


def decode_str(dataset):
    raw = dataset[()]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").rstrip("\x00")
    arr = np.asarray(raw)
    if arr.dtype.kind == "S":
        return arr.tobytes().decode("utf-8", errors="replace").rstrip("\x00")
    if arr.dtype.kind in ("i", "u"):
        return bytes(arr.astype(np.uint8).tolist()).decode("utf-8", errors="replace").rstrip("\x00")
    return str(raw)


def eval_gl_dense(tau_eval, Y_flat, yp_flat, t_grid, h_grid, P_mat, nsys, nstages):
    nnodes = len(t_grid)
    n_eval = len(tau_eval)
    out = np.empty((n_eval, nsys), dtype=float)
    bsize = nsys * (nstages + 1)

    for idx_out, tau in enumerate(tau_eval):
        xi = float(tau % 1.0)
        if tau >= 1.0 - 1e-12:
            k = nnodes - 2
            xi = 1.0
        else:
            pos = int(np.searchsorted(t_grid[:-1], xi, side="right")) - 1
            k = max(0, min(nnodes - 2, pos))

        stride = bsize * k
        hk = h_grid[k]
        theta = (xi - t_grid[k]) / hk
        z = np.array([theta ** (j + 1) for j in range(nstages)], dtype=float)
        q = P_mat @ z
        K = yp_flat[stride + nsys : stride + bsize].reshape(nstages, nsys)
        out[idx_out] = Y_flat[stride : stride + nsys] + hk * (q @ K)
    return out


def load_archive(h5_path):
    data = {
        "eq_branches": [],
        "lc_branches": [],
        "all_branches": [],
    }
    with h5py.File(h5_path, "r") as f:
        info = f["basic_info"]
        data["name"] = decode_str(info["name"])
        data["parameter_set"] = decode_str(info["parameter_set"])
        data["parameter"] = decode_str(info["parameter"])
        data["nsys"] = scalar_int(info["nsys"])
        state_str = decode_str(info["state_names"]) if "state_names" in info else ""
        data["state_names"] = [s for s in state_str.split("\n") if s] if state_str else [f"u{i}" for i in range(data["nsys"])]

        branches_grp = f["branches"]
        eq_names = []
        lc_names = []
        for bname in branches_grp.keys():
            bgrp = branches_grp[bname]
            btype = scalar_int(bgrp["branch_type"])
            if btype == 0:
                eq_names.append(bname)
            else:
                lc_names.append(bname)

        def sort_key(s):
            parts = s.split("_")
            return int(parts[-1]) if len(parts) > 1 and parts[-1].isdigit() else 0

        eq_names.sort(key=sort_key)
        lc_names.sort(key=sort_key)

        for bname in eq_names:
            bgrp = branches_grp[bname]
            count = scalar_int(bgrp["count"])
            if count == 0:
                continue
            pts = []
            for i in range(count):
                pg = bgrp[str(i)]
                stype = scalar_int(pg["stype"])
                pt = {
                    "index": i,
                    "p_val": float(bgrp["p_values"][i]),
                    "y": np.array(pg["y"], dtype=float),
                    "wr": np.array(pg["wr"], dtype=float),
                    "wi": np.array(pg["wi"], dtype=float),
                    "n_unstable": scalar_int(pg["n_unstable"]),
                    "stype": stype,
                    "omega": scalar_float(pg["hopf_info"]["omega"]) if "hopf_info" in pg else 0.0,
                    "l1": scalar_float(pg["hopf_info"]["l1"]) if "hopf_info" in pg else 0.0,
                }
                pts.append(pt)
            br = {
                "name": bname,
                "is_lc": False,
                "parent_branch": decode_str(bgrp["parent_branch"]) if "parent_branch" in bgrp else "",
                "parent_index": scalar_int(bgrp["parent_index"]) if "parent_index" in bgrp else -1,
                "p_values": np.array(bgrp["p_values"], dtype=float),
                "y_values": np.array(bgrp["y_values"], dtype=float),
                "n_unstable": np.array(bgrp["n_unstable"], dtype=int),
                "stypes": np.array(bgrp["stypes"], dtype=int),
                "pts": pts,
            }
            data["eq_branches"].append(br)
            data["all_branches"].append(br)

        for bname in lc_names:
            bgrp = branches_grp[bname]
            count = scalar_int(bgrp["count"])
            if count == 0:
                continue
            nstages = scalar_int(bgrp["nstages"])
            P_mat = np.array(bgrp["P"], dtype=float).reshape(nstages, nstages) if "P" in bgrp else None
            pts = []
            for i in range(count):
                pg = bgrp[str(i)]
                pt = {
                    "index": i,
                    "p_val": float(bgrp["p_values"][i]),
                    "T": scalar_float(pg["T"]),
                    "norm_l2": scalar_float(pg["norm_l2"]),
                    "trivial_err": scalar_float(pg["trivial_err"]),
                    "n_unstable": scalar_int(pg["n_unstable"]),
                    "stype": scalar_int(pg["stype"]),
                    "t": np.array(pg["t"], dtype=float),
                    "h": np.array(pg["h"], dtype=float),
                    "state_curr": np.array(pg["state_curr"], dtype=float),
                    "ypold": np.array(pg["ypold"], dtype=float),
                    "mu_real": np.array(pg["mu_real"], dtype=float) if "mu_real" in pg else None,
                    "mu_imag": np.array(pg["mu_imag"], dtype=float) if "mu_imag" in pg else None,
                }
                pts.append(pt)
            br = {
                "name": bname,
                "is_lc": True,
                "nstages": nstages,
                "P": P_mat,
                "parent_branch": decode_str(bgrp["parent_branch"]) if "parent_branch" in bgrp else "",
                "parent_index": scalar_int(bgrp["parent_index"]) if "parent_index" in bgrp else -1,
                "p_values": np.array(bgrp["p_values"], dtype=float),
                "T_values": np.array(bgrp["T_values"], dtype=float),
                "y_min": np.array(bgrp["y_min"], dtype=float),
                "y_max": np.array(bgrp["y_max"], dtype=float),
                "n_unstable": np.array(bgrp["n_unstable"], dtype=int),
                "stypes": np.array(bgrp["stypes"], dtype=int),
                "pts": pts,
            }
            data["lc_branches"].append(br)
            data["all_branches"].append(br)

    return data


def plot_segmented(ax, x, y, n_unst, color, lw=2.0, label=None):
    n = len(x)
    if n < 2:
        ax.plot(x, y, "o", color=color, markersize=3, label=label)
        return
    used_label = False
    i = 0
    while i < n - 1:
        st = n_unst[i] == 0
        j = i + 1
        while j < n - 1 and (n_unst[j] == 0) == st:
            j += 1
        ls = "-" if st else "--"
        lbl = label if not used_label else None
        used_label = True
        ax.plot(x[i : j + 1], y[i : j + 1], linestyle=ls, color=color, linewidth=lw, label=lbl)
        i = j


class LocalBifViewer:
    def __init__(self, data, init_var=0):
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        self.plt = plt
        self.data = data
        self.nsys = data["nsys"]
        self.var_idx = max(0, min(self.nsys - 1, init_var))
        self.phase_mode = False
        self.branches = data["all_branches"]

        if not self.branches:
            raise RuntimeError("No equilibrium or limit-cycle branches found in archive.")

        # Prefer starting selection on a Hopf or LC branch if present, else eq_0[0]
        self.br_idx = 0
        self.pt_idx = 0
        if data["lc_branches"]:
            self.br_idx = self.branches.index(data["lc_branches"][0])
            self.pt_idx = len(self.branches[self.br_idx]["pts"]) // 2

        self.fig = plt.figure(figsize=(14, 8))
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.28)
        self.ax_bif = self.fig.add_subplot(gs[:, 0])
        self.ax_sol = self.fig.add_subplot(gs[0, 1])
        self.ax_spec = self.fig.add_subplot(gs[1, 1])

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.redraw_all()

    def current_branch(self):
        return self.branches[self.br_idx]

    def current_point(self):
        return self.branches[self.br_idx]["pts"][self.pt_idx]

    def redraw_bif(self):
        ax = self.ax_bif
        ax.clear()
        v = self.var_idx
        vname = self.data["state_names"][v] if v < len(self.data["state_names"]) else f"u[{v}]"

        for b_i, br in enumerate(self.branches):
            p = br["p_values"]
            unst = br["n_unstable"]
            is_sel = b_i == self.br_idx
            if not br["is_lc"]:
                y = br["y_values"][:, v]
                col = "#1f77b4" if not is_sel else "#0b4f8c"
                plot_segmented(ax, p, y, unst, col, lw=(2.4 if is_sel else 1.7), label=f"{br['name']} (EQ)")
            else:
                ymin = br["y_min"][:, v]
                ymax = br["y_max"][:, v]
                col = "#d95f02" if not is_sel else "#b33900"
                plot_segmented(ax, p, ymax, unst, col, lw=(2.4 if is_sel else 1.7), label=f"{br['name']} (LC)")
                plot_segmented(ax, p, ymin, unst, col, lw=(2.4 if is_sel else 1.7), label=None)

            # Annotate codim-1 bifurcations
            for idx_b, st in enumerate(br["stypes"]):
                if st == 0:
                    continue
                tag = BIF_SHORT.get(int(st), "?")
                bcol = BIF_COLORS.get(int(st), "black")
                py = br["y_values"][idx_b, v] if not br["is_lc"] else br["y_max"][idx_b, v]
                ax.plot(p[idx_b], py, "o", color=bcol, markersize=7, zorder=6)
                ax.annotate(tag, (p[idx_b], py), textcoords="offset points", xytext=(4, 5), fontsize=8, fontweight="bold", color=bcol)

        # Highlight currently selected solution point
        br = self.current_branch()
        pt = self.current_point()
        if br["is_lc"]:
            ax.plot([pt["p_val"], pt["p_val"]], [br["y_min"][self.pt_idx, v], br["y_max"][self.pt_idx, v]], "ks", markersize=7, zorder=8)
        else:
            ax.plot(pt["p_val"], br["y_values"][self.pt_idx, v], "ks", markersize=8, zorder=8)

        ax.set_xlabel(self.data["parameter"], fontsize=11)
        ax.set_ylabel(f"{vname}  (solid: stable, dashed: unstable)", fontsize=11)
        ax.set_title(f"{self.data['name']} [{self.data['parameter_set']}] — Bifurcation Diagram", fontsize=12)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8, framealpha=0.85)

    def redraw_detail(self):
        br = self.current_branch()
        pt = self.current_point()
        v = self.var_idx
        vname = self.data["state_names"][v] if v < len(self.data["state_names"]) else f"u[{v}]"

        # Top-right: Solution profile / phase portrait
        ax = self.ax_sol
        ax.clear()
        if br["is_lc"] and br["P"] is not None:
            tau = np.linspace(0.0, 1.0, 400)
            Y_dense = eval_gl_dense(tau, pt["state_curr"], pt["ypold"], pt["t"], pt["h"], br["P"], self.nsys, br["nstages"])
            if self.phase_mode and self.nsys >= 2:
                v2 = (v + 1) % self.nsys
                v2name = self.data["state_names"][v2] if v2 < len(self.data["state_names"]) else f"u[{v2}]"
                ax.plot(Y_dense[:, v], Y_dense[:, v2], color="#b33900", linewidth=2.0)
                ax.set_xlabel(vname)
                ax.set_ylabel(v2name)
                ax.set_title(f"{br['name']}[{pt['index']}]  Phase Portrait  (T={pt['T']:.4g})")
            else:
                t_phys = pt["T"] * tau
                for r in range(self.nsys):
                    sname = self.data["state_names"][r] if r < len(self.data["state_names"]) else f"u[{r}]"
                    alpha = 1.0 if r == v else 0.45
                    lw = 2.0 if r == v else 1.2
                    ax.plot(t_phys, Y_dense[:, r], label=sname, alpha=alpha, linewidth=lw)
                ax.set_xlabel("t")
                ax.set_ylabel("State")
                ax.set_title(f"{br['name']}[{pt['index']}]  {self.data['parameter']}={pt['p_val']:.5g}, T={pt['T']:.5g}")
                ax.legend(loc="best", fontsize=8)
        else:
            idx = np.arange(self.nsys)
            ax.bar(idx, pt["y"], color="#1f77b4", alpha=0.85)
            ax.set_xticks(idx)
            ax.set_xticklabels(self.data["state_names"][: self.nsys], rotation=20 if self.nsys > 4 else 0)
            st_str = BIF_SHORT.get(pt["stype"], "RG")
            extra = f", omega={pt['omega']:.4g}, l1={pt['l1']:.4g}" if pt["stype"] == 3 else ""
            ax.set_title(f"{br['name']}[{pt['index']}] ({st_str})  {self.data['parameter']}={pt['p_val']:.5g}{extra}")
        ax.grid(True, alpha=0.25)

        # Bottom-right: Stability spectrum / Floquet unit circle
        ax_sp = self.ax_spec
        ax_sp.clear()
        if br["is_lc"]:
            th = np.linspace(0.0, 2.0 * np.pi, 256)
            ax_sp.plot(np.cos(th), np.sin(th), "k--", linewidth=1.0, alpha=0.5, label="|mu|=1")
            ax_sp.axhline(0.0, color="gray", linewidth=0.6, alpha=0.4)
            ax_sp.axvline(0.0, color="gray", linewidth=0.6, alpha=0.4)
            if pt["mu_real"] is not None:
                mr = pt["mu_real"]
                mi = pt["mu_imag"]
                mods = np.hypot(mr, mi)
                triv_idx = int(np.argmin(np.hypot(mr - 1.0, mi)))
                for j in range(len(mr)):
                    if j == triv_idx:
                        ax_sp.plot(mr[j], mi[j], "^", color="#2ca02c", markersize=8, label=f"trivial (err={pt['trivial_err']:.1e})")
                    elif mods[j] > 1.0:
                        ax_sp.plot(mr[j], mi[j], "o", color="#d62728", markersize=7)
                    else:
                        ax_sp.plot(mr[j], mi[j], "o", color="#1f77b4", markersize=7)
            ax_sp.set_aspect("equal", adjustable="datalim")
            ax_sp.set_xlabel("Re(mu)")
            ax_sp.set_ylabel("Im(mu)")
            ax_sp.set_title(f"Floquet Multipliers (unstable={pt['n_unstable']})")
            ax_sp.legend(loc="best", fontsize=8)
        else:
            ax_sp.axvline(0.0, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
            ax_sp.axhline(0.0, color="gray", linewidth=0.6, alpha=0.4)
            wr = pt["wr"]
            wi = pt["wi"]
            for j in range(len(wr)):
                col = "#d62728" if wr[j] > 0.0 else "#1f77b4"
                ax_sp.plot(wr[j], wi[j], "x" if wr[j] > 0.0 else "o", color=col, markersize=7)
            ax_sp.set_xlabel("Re(lambda)")
            ax_sp.set_ylabel("Im(lambda)")
            ax_sp.set_title(f"Jacobian Spectrum (unstable={pt['n_unstable']})")
        ax_sp.grid(True, alpha=0.25)

    def redraw_all(self):
        self.redraw_bif()
        self.redraw_detail()
        self.fig.suptitle(
            "Keys: [Left/Right] point  [Up/Down] branch  [v] var  [m] phase/time  [n/b] next/prev bif  [click] pick",
            fontsize=9,
            color="#444444",
            y=0.985,
        )
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        br = self.current_branch()
        npts = len(br["pts"])
        if event.key in ("right", "d"):
            self.pt_idx = (self.pt_idx + 1) % npts
        elif event.key in ("left", "a"):
            self.pt_idx = (self.pt_idx - 1) % npts
        elif event.key in ("up", "w"):
            self.br_idx = (self.br_idx + 1) % len(self.branches)
            self.pt_idx = min(self.pt_idx, len(self.current_branch()["pts"]) - 1)
        elif event.key in ("down", "s"):
            self.br_idx = (self.br_idx - 1) % len(self.branches)
            self.pt_idx = min(self.pt_idx, len(self.current_branch()["pts"]) - 1)
        elif event.key in ("v", "]"):
            self.var_idx = (self.var_idx + 1) % self.nsys
        elif event.key == "[":
            self.var_idx = (self.var_idx - 1) % self.nsys
        elif event.key == "m":
            self.phase_mode = not self.phase_mode
        elif event.key in ("n", "b"):
            step = 1 if event.key == "n" else -1
            for off in range(1, npts + 1):
                cand = (self.pt_idx + step * off) % npts
                if br["pts"][cand]["stype"] != 0:
                    self.pt_idx = cand
                    break
        else:
            return
        self.redraw_all()

    def on_click(self, event):
        if event.inaxes != self.ax_bif or event.xdata is None or event.ydata is None:
            return
        xlim = self.ax_bif.get_xlim()
        ylim = self.ax_bif.get_ylim()
        dx_scale = max(1e-12, abs(xlim[1] - xlim[0]))
        dy_scale = max(1e-12, abs(ylim[1] - ylim[0]))
        v = self.var_idx

        best_d2 = float("inf")
        best_b = self.br_idx
        best_p = self.pt_idx
        for bi, br in enumerate(self.branches):
            px = br["p_values"]
            ys = [br["y_max"][:, v], br["y_min"][:, v]] if br["is_lc"] else [br["y_values"][:, v]]
            for yarr in ys:
                d2 = ((px - event.xdata) / dx_scale) ** 2 + ((yarr - event.ydata) / dy_scale) ** 2
                idx = int(np.argmin(d2))
                if d2[idx] < best_d2:
                    best_d2 = d2[idx]
                    best_b = bi
                    best_p = idx
        self.br_idx = best_b
        self.pt_idx = best_p
        self.redraw_all()


def main():
    parser = argparse.ArgumentParser(description="TWIST Local Continuation Visualizer")
    parser.add_argument("h5_file", help="Path to local-continuation HDF5 archive")
    parser.add_argument("--save", default=None, help="Save figure to path instead of opening GUI")
    parser.add_argument("--var", type=int, default=0, help="Initial state variable index to plot")
    args = parser.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_archive(args.h5_file)
    viewer = LocalBifViewer(data, init_var=args.var)
    if args.save:
        viewer.fig.savefig(args.save, dpi=180, bbox_inches="tight")
        print(f"Saved bifurcation figure -> {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
