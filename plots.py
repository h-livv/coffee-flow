"""Plots for the 1D coffee-bed model.

Run directly:  python plots.py
Saves to figures/:
  run.png          one simulation in detail
  compare.png      pour schedules compared at equal total water
  bed.gif          animation of the bed, slice by slice
  convergence.png  numerical error vs grid size (validation)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.animation import FuncAnimation, PillowWriter

import model
import schedules
from simulate import simulate

FIG_DIR = Path(__file__).resolve().parent / "figures"


def _out(filename):
    """Make sure the folder for an output file exists; return its path."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def unpack(sol, p):
    """Split the solver output into named arrays.

    Returns t (n_t,), z (N,), c (N, n_t), s (N, n_t), M (n_t,).
    z is the depth of each box centre: 0 = top of bed, 1 = bottom.
    """
    N = p.N
    t = sol.t
    z = (np.arange(N) + 0.5) * p.dz
    c = sol.y[:N]
    s = sol.y[N:2 * N]
    M = sol.y[2 * N]
    return t, z, c, s, M


def plot_run(sol, p, filename=FIG_DIR / "run.png"):
    """Five panels: pour Q(t), heatmaps of c and s, final extraction vs depth,
    and what reaches the cup over time."""
    t, z, c, s, M = unpack(sol, p)
    Q = np.array([p.schedule(ti) for ti in t])

    fig = plt.figure(figsize=(11, 9), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.4, 1.2])

    # 1. Pour schedule
    ax_q = fig.add_subplot(grid[0, :])
    ax_q.plot(t, Q, color="tab:blue")
    ax_q.set_ylabel("pour rate Q")
    ax_q.set_xlabel("time (bed flushes)")
    ax_q.set_title("Pour schedule")
    ax_q.set_ylim(bottom=0)

    # 2. Heatmap of water strength c(z, t)
    ax_c = fig.add_subplot(grid[1, 0])
    mesh_c = ax_c.pcolormesh(t, z, c, shading="nearest", cmap="YlOrBr", vmin=0, vmax=1)
    ax_c.invert_yaxis()                      # top of the bed at the top
    ax_c.set_xlabel("time (bed flushes)")
    ax_c.set_ylabel("depth z (0 = top)")
    ax_c.set_title("Water strength c (1 = saturated)")
    fig.colorbar(mesh_c, ax=ax_c)

    # 3. Heatmap of grain fullness s(z, t)
    ax_s = fig.add_subplot(grid[1, 1])
    mesh_s = ax_s.pcolormesh(t, z, s, shading="nearest", cmap="copper", vmin=0, vmax=1)
    ax_s.invert_yaxis()
    ax_s.set_xlabel("time (bed flushes)")
    ax_s.set_ylabel("depth z (0 = top)")
    ax_s.set_title("Coffee left in grains s (1 = untouched)")
    fig.colorbar(mesh_s, ax=ax_s)

    # 4. Final extraction vs depth (the uniformity picture)
    E = 1 - s[:, -1]
    ax_e = fig.add_subplot(grid[2, 0])
    ax_e.plot(E, z, color="tab:brown")
    ax_e.invert_yaxis()
    ax_e.set_xlabel("extracted fraction 1 - s at end")
    ax_e.set_ylabel("depth z (0 = top)")
    ax_e.set_title(f"Final extraction profile (range {E.max() - E.min():.3f})")

    # 5. What comes out the bottom
    ax_o = fig.add_subplot(grid[2, 1])
    ax_o.plot(t, c[-1], label="outlet strength c (bottom box)")
    ax_o.plot(t, p.gamma * M, label="fraction of coffee in cup, γM")
    ax_o.set_xlabel("time (bed flushes)")
    ax_o.set_ylim(0, 1)
    ax_o.set_title("Output")
    ax_o.legend()

    fig.suptitle(f"Da = {p.Da}, r = {p.r}, φ_s = {p.phi_s}, N = {p.N}")
    fig.savefig(_out(filename), dpi=150)
    plt.close(fig)


def profile_stats(E):
    """Summary numbers for a final extraction profile E (one value per box).

    mean   : average extraction over the bed
    range  : max - min (top-to-bottom gap)
    cv     : std / mean, spread relative to how much was extracted.
             Use this (not range) to compare schedules: a schedule that
             extracts less overall can look 'more uniform' on range alone.
    """
    mean = E.mean()
    return {"mean": mean, "range": E.max() - E.min(), "cv": E.std() / mean}


def plot_comparison(runs, filename=FIG_DIR / "compare.png"):
    """Compare several runs: pour schedules, final profiles, cup over time,
    and a bar chart of the fair uniformity measure (cv).

    runs: list of (label, sol, p). Use equal-water schedules.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    ax_q, ax_e, ax_y, ax_b = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    labels, cvs, means = [], [], []
    for label, sol, p in runs:
        t, z, c, s, M = unpack(sol, p)
        E = 1 - s[:, -1]
        st = profile_stats(E)
        labels.append(label)
        cvs.append(st["cv"])
        means.append(st["mean"])

        t_fine = np.linspace(0, p.t_end, 2000)
        ax_q.plot(t_fine, [p.schedule(ti) for ti in t_fine], label=label)
        ax_e.plot(E, z, label=f"{label}: mean {st['mean']:.3f}, cv {st['cv']:.3f}")
        ax_y.plot(t, p.gamma * M, label=label)

    ax_q.set_xlabel("time (bed flushes)")
    ax_q.set_ylabel("pour rate Q")
    ax_q.set_title("Pour schedules (equal total water)")
    ax_q.set_ylim(bottom=0)
    ax_q.legend(fontsize=8)

    ax_e.invert_yaxis()
    ax_e.set_xlabel("extracted fraction 1 - s at end")
    ax_e.set_ylabel("depth z (0 = top)")
    ax_e.set_title("Final extraction profile")
    ax_e.legend(fontsize=8)

    ax_y.set_xlabel("time (bed flushes)")
    ax_y.set_ylabel("fraction of coffee in cup, γM")
    ax_y.set_title("Coffee reaching the cup")
    ax_y.legend(fontsize=8)

    order = np.argsort(cvs)
    ax_b.barh([labels[i] for i in order], [cvs[i] for i in order], color="tab:brown")
    for rank, i in enumerate(order):
        ax_b.text(cvs[i], rank, f"  cv {cvs[i]:.4f} (mean {means[i]:.3f})",
                  va="center", fontsize=8)
    ax_b.set_xlabel("non-uniformity  cv = std / mean  (lower = more even)")
    ax_b.set_title("Uniformity ranking")
    ax_b.set_xlim(0, max(cvs) * 1.6)

    fig.savefig(_out(filename), dpi=150)
    plt.close(fig)


def animate_run(sol, p, filename=FIG_DIR / "bed.gif", fps=15, every=2, dpi=80):
    """Animate the bed: c and s against depth, one frame per saved time.

    Left: the bed as a column of slices, coloured by water strength c.
    Right: c and s profiles against depth.
    every: use every n-th saved time as a frame (fewer frames = faster, smaller file).
    """
    t, z, c, s, M = unpack(sol, p)

    # Fixed layout: constrained layout would be recomputed every frame (slow).
    fig, (ax_bed, ax_prof) = plt.subplots(
        1, 2, figsize=(8, 5), width_ratios=[1, 3])
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.12, top=0.9, wspace=0.3)

    # Left: the column itself
    column = ax_bed.imshow(c[:, [0]], aspect="auto", cmap="YlOrBr", vmin=0, vmax=1,
                           extent=[0, 1, 1, 0])
    ax_bed.set_xticks([])
    ax_bed.set_ylabel("depth z (0 = top)")
    ax_bed.set_title("bed (colour = c)")

    # Right: profiles
    (line_c,) = ax_prof.plot(c[:, 0], z, label="water strength c")
    (line_s,) = ax_prof.plot(s[:, 0], z, label="coffee left in grains s")
    ax_prof.set_xlim(0, 1)
    ax_prof.invert_yaxis()
    ax_prof.set_xlabel("value")
    ax_prof.set_ylabel("depth z (0 = top)")
    ax_prof.legend(loc="upper right")
    title = ax_prof.set_title("")

    def update(k):
        column.set_data(c[:, [k]])
        line_c.set_xdata(c[:, k])
        line_s.set_xdata(s[:, k])
        title.set_text(f"t = {t[k]:.2f}   Q = {p.schedule(t[k]):.2f}   "
                       f"in cup: {p.gamma * M[k]:.3f}")
        return column, line_c, line_s, title

    anim = FuncAnimation(fig, update, frames=range(0, len(t), every), blit=False)
    anim.save(_out(filename), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


def plot_convergence(filename=FIG_DIR / "convergence.png", Ns=(25, 50, 100, 200, 400)):
    """Validation: error vs number of boxes for the linear steady state.

    With r = 0 (so gamma = 0, grains frozen, rate = 1 - c) the exact steady
    state is c(z) = 1 - exp(-Da z / Q). First-order upwind should give
    error proportional to dz: a slope-1 line on log-log axes.
    """
    Da, Q = 1.0, 1.0
    dzs, errs = [], []
    for N in Ns:
        p = model.Params(schedule=schedules.constant(Q), Da=Da, r=0.0, N=N, t_end=30.0)
        _, z, c, _, _ = unpack(simulate(p), p)
        z_face = (np.arange(N) + 1) * p.dz
        exact = 1.0 - np.exp(-Da * z_face / Q)
        dzs.append(p.dz)
        errs.append(np.max(np.abs(c[:, -1] - exact)))

    dzs, errs = np.array(dzs), np.array(errs)
    slope = np.polyfit(np.log(dzs), np.log(errs), 1)[0]

    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.loglog(dzs, errs, "o-", label=f"measured (slope {slope:.2f})")
    ax.loglog(dzs, errs[0] * dzs / dzs[0], "--", color="gray", label="slope 1 reference")
    ax.set_xlabel("box thickness Δz")
    ax.set_ylabel("max error vs exact steady state")
    ax.set_title("Grid convergence (first-order upwind)")
    ax.legend()
    fig.savefig(_out(filename), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # 1. One run in detail, plus its animation
    p = model.Params(schedule=schedules.constant(1.0))
    sol = simulate(p)
    plot_run(sol, p)
    animate_run(sol, p)

    # 2. Several schedules, all pouring the same total water W
    W, t_end = 10.0, 10.0
    candidates = {
        "constant": schedules.constant(1.0),
        "smooth pulses": schedules.smooth_pulses(2.0, 1.0, 0.5, 0.05),
        "sinusoid": schedules.sinusoid(1.0, 0.8, 2 * np.pi),
        "ramp up": schedules.ramp(0.2, 1.8, t_end),
        "ramp down": schedules.ramp(1.8, 0.2, t_end),
    }
    runs = []
    for label, sched in candidates.items():
        sched = schedules.scaled_to_water(sched, W, t_end)
        p = model.Params(schedule=sched, t_end=t_end)
        runs.append((label, simulate(p), p))
    plot_comparison(runs)

    # 3. Validation
    plot_convergence()