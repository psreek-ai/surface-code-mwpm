#!/usr/bin/env python3
"""
Generate publication-quality 2-panel figure `assets/threshold_curve.png`:
  Panel A: Logical error rate p_L vs physical error rate p (log scale) across
           code distances d = 3, 5, 7, 9, 11 with 95% CI error bars and threshold marker.
  Panel B: Rotated d = 7 surface code lattice showing real injected X errors,
           triggered Z-stabilizer defects, exact MWPM matched chains (interior &
           boundary), and degenerate stabilizer-equivalent recovery.
"""

import json
import os
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np


def build_z_stabs(d: int):
    stabs = []
    q_to_z = [[] for _ in range(d * d)]
    for pr in range(-1, d):
        for pc in range(0, d - 1):
            if ((pr + pc) & 1) != 0:
                continue
            sid = len(stabs)
            qs = []
            for dr in (0, 1):
                for dc in (0, 1):
                    r, c = pr + dr, pc + dc
                    if 0 <= r < d and 0 <= c < d:
                        q = r * d + c
                        qs.append(q)
                        q_to_z[q].append(sid)
            stabs.append({"id": sid, "pr": pr, "pc": pc, "qubits": qs})
    return stabs, q_to_z


def shortest_path_qubits(d: int, stabs, q_to_z, u: int, v: int):
    """Exact shortest path between Z-stabilizer u and v (or boundary -1/-2) in decoding graph."""
    n = len(stabs)
    b_left, b_right = n, n + 1
    adj = [[] for _ in range(n + 2)]
    for r in range(d):
        for c in range(d):
            q = r * d + c
            if c == 0:
                s = q_to_z[q][0]
                adj[s].append((b_left, q))
                adj[b_left].append((s, q))
            elif c == d - 1:
                s = q_to_z[q][0]
                adj[s].append((b_right, q))
                adj[b_right].append((s, q))
            else:
                s1, s2 = q_to_z[q]
                adj[s1].append((s2, q))
                adj[s2].append((s1, q))

    target = b_left if v == -1 else (b_right if v == -2 else v)
    prev = {u: None}
    prev_q = {}
    dq = deque([u])
    while dq:
        cur = dq.popleft()
        if cur == target:
            break
        for nxt, q in adj[cur]:
            if nxt >= n and nxt != target:
                continue
            if nxt not in prev:
                prev[nxt] = cur
                prev_q[nxt] = q
                dq.append(nxt)

    nodes = []
    qubits = []
    cur = target
    while cur != u:
        nodes.append(cur)
        qubits.append(prev_q[cur])
        cur = prev[cur]
    nodes.append(u)
    nodes.reverse()
    qubits.reverse()
    return nodes, qubits


def stab_center(stab, d: int):
    """Visual center (x, y) in data-qubit coordinates (x = col, y = d - 1 - row)."""
    pr, pc = stab["pr"], stab["pc"]
    cx = pc + 0.5
    if pr == -1:
        cy = (d - 1) + 0.38
    elif pr == d - 1:
        cy = -0.38
    else:
        cy = (d - 1) - (pr + 0.5)
    return cx, cy


def main():
    with open("threshold_results.json", "r") as f:
        data = json.load(f)

    os.makedirs("assets", exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, (ax_thr, ax_lat) = plt.subplots(
        1, 2,
        figsize=(14.4, 6.2),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.22},
        facecolor="#FFFFFF",
    )

    # =========================================================================
    # Panel A: Threshold Curve (Log Scale)
    # =========================================================================
    ax_thr.set_facecolor("#FAFBFD")

    distances = data["distances"]
    shots = data["shots_per_point"]
    palette = {
        3:  ("#2563EB", "o"),   # Royal Blue
        5:  ("#0891B2", "s"),   # Cyan / Teal
        7:  ("#059669", "^"),   # Emerald
        9:  ("#D97706", "D"),   # Amber
        11: ("#DC2626", "v"),   # Crimson
    }

    # Shade finite-size crossing region and mark asymptotic threshold (x-axis in %)
    ax_thr.axvspan(9.45, 10.35, color="#FEF3C7", alpha=0.60, zorder=1)
    ax_thr.axvline(10.3, color="#B45309", linestyle="--", linewidth=1.6, zorder=2)

    for d in distances:
        pts = sorted([r for r in data["results"] if r["d"] == d], key=lambda r: r["p"])
        ps = np.array([r["p"] for r in pts])
        pl = np.array([r["logical_error_rate"] for r in pts])
        se = np.array([r["stderr"] for r in pts])
        color, marker = palette.get(d, ("#334155", "o"))

        ax_thr.errorbar(
            ps * 100.0,
            pl,
            yerr=1.96 * se,
            color=color,
            marker=marker,
            markersize=6.8,
            linewidth=2.2,
            capsize=3.2,
            elinewidth=1.1,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=f"$d = {d}$  (${d*d}$ data qubits)",
            zorder=4,
        )

    ax_thr.set_yscale("log")
    ax_thr.set_xlim(3.5, 13.6)
    ax_thr.set_ylim(1.5e-3, 0.42)
    ax_thr.set_xlabel("Physical X-Error Rate $p$ (%)", fontweight="bold", color="#0F172A")
    ax_thr.set_ylabel("Logical X-Error Rate $p_L$ (log scale)", fontweight="bold", color="#0F172A")
    ax_thr.set_title("A. Code-Capacity Fault-Tolerance Threshold (Exact MWPM)", pad=12, color="#0F172A")

    ax_thr.grid(True, which="major", linestyle="-", color="#CBD5E1", alpha=0.65, linewidth=0.8)
    ax_thr.grid(True, which="minor", linestyle=":", color="#E2E8F0", alpha=0.7, linewidth=0.6)
    ax_thr.spines["top"].set_visible(False)
    ax_thr.spines["right"].set_visible(False)

    # Clear threshold & regime annotations
    ax_thr.annotate(
        "Asymptotic MWPM\n$p_{\\mathrm{th}} \\approx 10.3\\%$\n(finite-$d$ crossing ~9.5%)",
        xy=(10.3, 0.135),
        xytext=(10.75, 0.028),
        fontsize=8.6,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    ax_thr.text(
        6.15, 0.0023,
        "Sub-threshold ($p < p_{\\mathrm{th}}$):\nExponential error suppression\nwith code distance $d$",
        fontsize=8.6,
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#34D399", linewidth=0.9),
        zorder=5,
    )

    ax_thr.text(
        10.72, 0.295,
        "Super-threshold:\nHigher $d$ degrades $p_L$",
        fontsize=8.5,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#F87171", linewidth=0.9),
        zorder=5,
    )

    leg = ax_thr.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.0,
        title=f"Rotated Surface Code ({shots:,} shots/pt)",
        title_fontsize=8.8,
    )
    leg.get_title().set_fontweight("bold")

    # =========================================================================
    # Panel B: d = 7 Rotated Surface Code Syndrome & MWPM Chain Diagram
    # =========================================================================
    ex = data["d7_example"]
    d = ex["d"]
    stabs, q_to_z = build_z_stabs(d)
    err_set = set(ex["error_qubits"])
    corr_set = set(ex["correction_qubits"])
    def_set = set(ex["defect_stabs"])

    ax_lat.set_facecolor("#FAFBFD")
    ax_lat.set_aspect("equal")
    ax_lat.set_xlim(-1.15, d - 1 + 1.15)
    ax_lat.set_ylim(-1.18, d - 1 + 1.08)
    ax_lat.axis("off")
    ax_lat.set_title(
        f"B. $d={d}$ Rotated Lattice: Syndrome & MWPM Recovery",
        pad=12,
        color="#0F172A",
    )

    # Draw rough boundary strips (Left & Right)
    ax_lat.plot([-0.72, -0.72], [-0.15, d - 1 + 0.15], color="#EF4444", lw=2.4, ls="--", alpha=0.55, zorder=1)
    ax_lat.plot([d - 1 + 0.72, d - 1 + 0.72], [-0.15, d - 1 + 0.15], color="#EF4444", lw=2.4, ls="--", alpha=0.55, zorder=1)
    ax_lat.text(-0.96, (d - 1) / 2, "Rough X-Boundary (Left)", rotation=90, va="center", ha="center",
                fontsize=8.4, fontweight="bold", color="#B91C1C")
    ax_lat.text(d - 1 + 0.96, (d - 1) / 2, "Rough X-Boundary (Right)", rotation=270, va="center", ha="center",
                fontsize=8.4, fontweight="bold", color="#B91C1C")
    ax_lat.text((d - 1) / 2, d - 1 + 0.85, "Smooth Z-Boundary (Weight-2 Stabilizers)", va="center", ha="center",
                fontsize=8.2, fontweight="bold", color="#1D4ED8")

    # Draw X-stabilizer interior squares (subtle warm tint)
    for pr in range(0, d - 1):
        for pc in range(0, d - 1):
            if ((pr + pc) & 1) == 1:
                y_bot = (d - 1) - (pr + 1)
                rect = mpatches.Rectangle(
                    (pc, y_bot), 1.0, 1.0,
                    facecolor="#FEF9C3", edgecolor="#E2E8F0", linewidth=0.7, alpha=0.45, zorder=1
                )
                ax_lat.add_patch(rect)

    # Draw Z-stabilizer plaquettes (interior weight-4 squares + top/bottom weight-2 arches)
    for s in stabs:
        pr, pc = s["pr"], s["pc"]
        is_def = s["id"] in def_set
        fc = "#FDE68A" if is_def else "#DBEAFE"
        ec = "#D97706" if is_def else "#93C5FD"
        lw = 2.0 if is_def else 0.9
        alpha = 0.92 if is_def else 0.72

        if 0 <= pr <= d - 2:
            y_bot = (d - 1) - (pr + 1)
            patch = mpatches.Rectangle(
                (pc, y_bot), 1.0, 1.0,
                facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=2
            )
            ax_lat.add_patch(patch)
        elif pr == -1:
            wedge = mpatches.Wedge(
                (pc + 0.5, d - 1), 0.5, 0, 180,
                facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=2
            )
            ax_lat.add_patch(wedge)
        elif pr == d - 1:
            wedge = mpatches.Wedge(
                (pc + 0.5, 0), 0.5, 180, 360,
                facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=2
            )
            ax_lat.add_patch(wedge)

    # Draw exact MWPM matched paths through the decoding graph
    for u, v in ex["matched_pairs"]:
        nodes, qubits = shortest_path_qubits(d, stabs, q_to_z, u, v)
        pts_x, pts_y = [], []
        for idx_n, node in enumerate(nodes):
            if node < len(stabs):
                cx, cy = stab_center(stabs[node], d)
                pts_x.append(cx)
                pts_y.append(cy)
            else:
                # Boundary endpoint: route through the boundary data qubit to dashed boundary line
                q = qubits[-1]
                qr, qc = divmod(q, d)
                qy = (d - 1) - qr
                bx = -0.72 if node == len(stabs) else (d - 1 + 0.72)
                pts_x.append(qc)
                pts_y.append(qy)
                pts_x.append(bx)
                pts_y.append(qy)
            if idx_n < len(qubits) and nodes[idx_n + 1] < len(stabs):
                q = qubits[idx_n]
                qr, qc = divmod(q, d)
                pts_x.append(qc)
                pts_y.append((d - 1) - qr)

        is_boundary = (v < 0)
        line_col = "#7C3AED" if is_boundary else "#0D9488"
        ax_lat.plot(pts_x, pts_y, color=line_col, linewidth=3.1, solid_capstyle="round",
                    alpha=0.92, zorder=5)

    # Draw Z-syndrome defect markers (glowing amber diamonds)
    for sid in ex["defect_stabs"]:
        cx, cy = stab_center(stabs[sid], d)
        ax_lat.scatter([cx], [cy], s=145, marker="D", facecolor="#F59E0B",
                       edgecolor="#78350F", linewidth=1.4, zorder=7)

    # Draw all d*d data qubits
    for r in range(d):
        for c in range(d):
            q = r * d + c
            x, y = c, (d - 1) - r
            is_err = q in err_set
            is_corr = q in corr_set

            if is_err and is_corr:
                # Both error and correction (direct cancellation)
                ax_lat.scatter([x], [y], s=175, facecolor="#EF4444", edgecolor="#0F766E",
                               linewidth=2.6, zorder=8)
                ax_lat.text(x, y, "X", ha="center", va="center", fontsize=7.5,
                            fontweight="bold", color="white", zorder=9)
            elif is_err:
                ax_lat.scatter([x], [y], s=145, facecolor="#EF4444", edgecolor="#7F1D1D",
                               linewidth=1.4, zorder=8)
                ax_lat.text(x, y, "X", ha="center", va="center", fontsize=7.5,
                            fontweight="bold", color="white", zorder=9)
            elif is_corr:
                ax_lat.scatter([x], [y], s=145, facecolor="#CCFBF1", edgecolor="#0F766E",
                               linewidth=2.2, zorder=8)
                ax_lat.text(x, y, "C", ha="center", va="center", fontsize=7.2,
                            fontweight="bold", color="#0F766E", zorder=9)
            else:
                ax_lat.scatter([x], [y], s=58, facecolor="white", edgecolor="#475569",
                               linewidth=1.1, zorder=6)

    # Compact legend + verified outcome strip below lattice
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#EF4444", markeredgecolor="#7F1D1D",
               markersize=8, label="X Error"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCFBF1", markeredgecolor="#0F766E",
               markeredgewidth=1.8, markersize=8, label="MWPM Corr."),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#F59E0B", markeredgecolor="#78350F",
               markersize=7.5, label="Z-Defect"),
        Line2D([0], [0], color="#0D9488", lw=2.8, label="Pair Chain"),
        Line2D([0], [0], color="#7C3AED", lw=2.8, label="Boundary Chain"),
    ]
    ax_lat.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.0,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    status_txt = (
        f"5 X-Errors  •  {len(ex['defect_stabs'])} Z-Defects  •  "
        f"Weight-{len(ex['correction_qubits'])} Exact MWPM  •  "
        + ("✓ Logical State Preserved (Stabilizer-Equivalent)" if not ex["logical_error"] else "✗ Logical X Flip")
    )
    fig.text(
        0.745, 0.016, status_txt,
        ha="center", va="bottom",
        fontsize=8.3, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=0.9),
    )

    fig.subplots_adjust(left=0.065, right=0.965, top=0.90, bottom=0.14)
    out_png = "assets/threshold_curve.png"
    fig.savefig(out_png, dpi=220, facecolor=fig.get_facecolor())
    print(f"Saved publication figure -> {out_png}")


if __name__ == "__main__":
    main()
