"""Stock Matplotlib post-session drift report."""
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

import config

BG = "#ffffff"
TEXT = "#111111"
MUTED = "#555555"

OK = "tab:green"
THERMAL_C = "tab:orange"
AGING_C = "tab:red"
RECAL_C = "tab:purple"
LINE_PALETTE = ["tab:red", "tab:orange", "tab:blue", "tab:purple", "tab:green", "tab:brown"]

SHORT_NAMES = {"baro": "Barometer", "gyro": "Gyroscope", "air": "Airspeed", "mag": "Magnetometer", "flow": "Opt. Flow"}
SHORT_CODES = {"baro": "Baro", "gyro": "Gyro", "air": "Air", "mag": "Mag", "flow": "Flow"}
UNITS = {"baro": "hPa", "gyro": "deg/s", "air": "m/s", "mag": "µT", "flow": "px/s"}


def compute_drift_summary(sim):
    """Aggregate per-channel and per-sensor drift magnitudes and mechanisms."""
    s = sim.session
    duration = len(s["t"])
    channels = []

    for n in range(config.NUM_NODES):
        for kind, (_, noise, _, _, _) in config.SENSORS.items():
            key = (n, kind)
            th = np.asarray(s["thermal_bias"][key], dtype=float)
            ag = np.asarray(s["aging_bias"][key], dtype=float)
            tot = th + ag

            if tot.size == 0 or np.all(np.isnan(tot)):
                peak_th_s = peak_ag_s = peak_tot_s = peak_tot_phys = mean_s = 0.0
            else:
                peak_th_s = float(np.nanmax(np.abs(th))) / noise
                peak_ag_s = float(np.nanmax(np.abs(ag))) / noise
                idx_max = int(np.nanargmax(np.abs(tot)))
                peak_tot_phys = float(np.abs(tot[idx_max]))
                peak_tot_s = peak_tot_phys / noise
                mean_s = float(np.nanmean(np.abs(tot))) / noise

            flagged_steps = int(sum(s["flagged"][key]))
            recals = int(sim.base.recals[key])
            dead_fault = key in sim.base.faulty
            node_dead = n in sim.base.dead

            has_th = peak_th_s >= 1.5
            has_ag = peak_ag_s >= 1.0
            if has_th and has_ag:
                mechanism = "Thermal + Aging"
            elif has_ag:
                mechanism = "Aging"
            elif has_th:
                mechanism = "Thermal"
            elif flagged_steps > 0 or recals > 0 or dead_fault:
                mechanism = "Thermal" if s["cold_steps"][n] > 0 else "Aging"
            else:
                mechanism = "Nominal"

            channels.append({
                "node": n,
                "kind": kind,
                "key": key,
                "noise": noise,
                "peak_sigma": peak_tot_s,
                "peak_phys": peak_tot_phys,
                "peak_thermal_sigma": peak_th_s,
                "peak_aging_sigma": peak_ag_s,
                "mean_sigma": mean_s,
                "flagged_steps": flagged_steps,
                "recals": recals,
                "dead_fault": dead_fault,
                "node_dead": node_dead,
                "mechanism": mechanism,
                "drifted": mechanism != "Nominal",
                "signed_sigma_series": tot / noise,
            })

    by_kind = {}
    for kind in config.SENSORS:
        ch_kind = [c for c in channels if c["kind"] == kind]
        worst = max(ch_kind, key=lambda c: c["peak_sigma"])
        by_kind[kind] = {
            "worst": worst,
            "drifted_count": sum(1 for c in ch_kind if c["drifted"]),
            "peak_thermal_sigma": max(c["peak_thermal_sigma"] for c in ch_kind),
            "peak_aging_sigma": max(c["peak_aging_sigma"] for c in ch_kind),
            "peak_sigma": worst["peak_sigma"],
            "peak_phys": worst["peak_phys"],
        }

    pdr = (100.0 * s["packets_recv"] / s["packets_sent"]) if s["packets_sent"] else 100.0
    heaters_triggered = sum(1 for _, cat, _ in s["events"] if cat == "heat")
    return {
        "duration": duration,
        "pdr": pdr,
        "channels": channels,
        "by_kind": by_kind,
        "drifted_channels": [c for c in channels if c["drifted"]],
        "total_recals": sum(sim.base.recals.values()),
        "dead_nodes": len(sim.base.dead),
        "heaters_triggered": heaters_triggered,
        "total_flagged_steps": sum(c["flagged_steps"] for c in channels),
    }


def build_session_report(sim):
    """Build the post-session Matplotlib figure and return (fig, summary)."""
    summary = compute_drift_summary(sim)
    s = sim.session
    t_vals = np.asarray(s["t"], dtype=float)

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#666666",
        "toolbar": "None",
    })

    fig = plt.figure(figsize=(13.2, 7.6), facecolor=BG)
    try:
        fig.canvas.manager.set_window_title("Session Drift Report")
    except Exception:
        pass

    grid = fig.add_gridspec(
        2, 2,
        width_ratios=[1.0, 1.15],
        height_ratios=[1.0, 1.05],
        left=0.075, right=0.975, top=0.86, bottom=0.07,
        hspace=0.38, wspace=0.25,
    )

    n_drifted = len(summary["drifted_channels"])
    fig.text(0.035, 0.945, "Session Drift Report", fontsize=14, weight="bold")
    fig.text(
        0.035, 0.912,
        f"Steps: {summary['duration']}  |  PDR: {summary['pdr']:.1f}%  |  "
        f"Drifted: {n_drifted}/{len(summary['channels'])}  |  "
        f"Heaters: {summary['heaters_triggered']}  |  "
        f"Recals: {summary['total_recals']}  |  Dead nodes: {summary['dead_nodes']}",
        fontsize=9.0, color=MUTED, family="monospace",
    )
    fig.text(0.975, 0.018, "Press Esc or close window to exit", ha="right", fontsize=8, color=MUTED)

    # 1) Top-Left: Grouped Peak Thermal vs Peak Aging per sensor type
    ax1 = fig.add_subplot(grid[0, 0])
    ax1.set_title("Peak Drift by Sensor Type (sigma)", loc="left", fontsize=9.5, weight="bold")
    ax1.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.35)
    kinds = list(config.SENSORS.keys())[::-1]
    y_pos = np.arange(len(kinds))
    th_vals = [summary["by_kind"][k]["peak_thermal_sigma"] for k in kinds]
    ag_vals = [summary["by_kind"][k]["peak_aging_sigma"] for k in kinds]

    ax1.barh(y_pos - 0.17, th_vals, height=0.30, color=THERMAL_C, label="Thermal peak")
    ax1.barh(y_pos + 0.17, ag_vals, height=0.30, color=AGING_C, label="Aging peak")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([SHORT_NAMES[k] for k in kinds], fontsize=8.5)
    ax1.set_xlabel("Normalized peak drift (|bias| / sigma)", fontsize=8.2)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=5))

    max_bar = max(th_vals + ag_vals + [4.0])
    ax1.set_xlim(0, max_bar * 1.48)
    for idx, k in enumerate(kinds):
        info = summary["by_kind"][k]
        bar_end = max(th_vals[idx], ag_vals[idx])
        txt = (
            f"{info['peak_sigma']:.1f}σ ({info['peak_phys']:.2f} {UNITS[k]}, {info['drifted_count']}ch)"
            if info["drifted_count"] > 0 else f"{info['peak_sigma']:.1f}σ (nominal)"
        )
        ax1.text(bar_end + max_bar * 0.025, idx, txt, va="center", fontsize=7.6,
                 color=TEXT if info["drifted_count"] > 0 else MUTED, family="monospace")
    ax1.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True, framealpha=0.85)

    # 2) Top-Right: Signed drift trajectories over full session
    ax2 = fig.add_subplot(grid[0, 1])
    ax2.set_title("Drift Trajectories Over Time (signed bias / sigma)", loc="left", fontsize=9.5, weight="bold")
    ax2.grid(True, linestyle="-", linewidth=0.5, alpha=0.35)
    ax2.axhline(0.0, color="0.45", ls="--", lw=0.8)
    ax2.set_xlabel("Simulation step (t)", fontsize=8.2)
    ax2.set_ylabel("Signed bias / sigma", fontsize=8.2)
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))

    drifted_sorted = sorted(summary["drifted_channels"], key=lambda c: c["peak_sigma"], reverse=True)
    if drifted_sorted and t_vals.size > 0:
        for idx, ch in enumerate(drifted_sorted[:6]):
            col = LINE_PALETTE[idx % len(LINE_PALETTE)]
            tag = f"N{ch['node'] + 1} {SHORT_CODES[ch['kind']]} ({ch['mechanism']})"
            if ch["dead_fault"]:
                tag += " X"
            elif ch["recals"]:
                tag += f" R{ch['recals']}"
            y_series = ch["signed_sigma_series"]
            ax2.plot(t_vals, y_series, color=col, lw=1.5, label=tag, zorder=3)
            if ch["node_dead"]:
                valid = np.where(~np.isnan(y_series))[0]
                if valid.size > 0:
                    last_i = valid[-1]
                    ax2.scatter([t_vals[last_i]], [y_series[last_i]], marker="x", s=45, color=AGING_C, zorder=5)

        recal_ts = [ev_t for ev_t, cat, _ in s["events"] if cat == "recal"]
        heat_ts = [ev_t for ev_t, cat, _ in s["events"] if cat == "heat"]
        for rt in recal_ts:
            ax2.axvline(rt, color=RECAL_C, ls=":", lw=0.8, alpha=0.6)
        for ht in heat_ts:
            ax2.axvline(ht, color=THERMAL_C, ls="--", lw=0.8, alpha=0.5)
        if recal_ts:
            ax2.plot([], [], color=RECAL_C, ls=":", lw=1.0, label="Recal event")
        if heat_ts:
            ax2.plot([], [], color=THERMAL_C, ls="--", lw=1.0, label="Heater ON")
        y_lo, y_hi = ax2.get_ylim()
        ax2.set_ylim(y_lo, y_hi + max(5.0, (y_hi - y_lo) * 0.25))
        ax2.legend(loc="upper left", fontsize=7.0, ncol=2, frameon=True, framealpha=0.85)
    else:
        if t_vals.size > 0:
            mean_abs = np.nanmean([np.abs(c["signed_sigma_series"]) for c in summary["channels"]], axis=0)
            ax2.plot(t_vals, mean_abs, color=OK, lw=1.4, label="Network mean |bias|/sigma")
        ax2.set_ylim(-1.0, 3.0)
        ax2.text(0.5, 0.62, "All 50 channels stayed within nominal noise bounds",
                 transform=ax2.transAxes, ha="center", color=OK, fontsize=8.8, weight="bold")
        ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)

    # 3) Bottom-Left: 10 x 5 Heatmap (imshow)
    ax3 = fig.add_subplot(grid[1, 0])
    ax3.set_title("Node x Sensor Drift Map (Peak sigma & Mechanism)", loc="left", fontsize=9.5, weight="bold", pad=18)
    sensor_keys = list(config.SENSORS.keys())
    by_key = {c["key"]: c for c in summary["channels"]}

    heat_grid = np.zeros((config.NUM_NODES, len(sensor_keys)), dtype=float)
    for r in range(config.NUM_NODES):
        for c_idx, k in enumerate(sensor_keys):
            ch = by_key[r, k]
            if not ch["drifted"]:
                heat_grid[r, c_idx] = 0
            elif ch["mechanism"] == "Thermal":
                heat_grid[r, c_idx] = 1
            elif ch["mechanism"] == "Thermal + Aging":
                heat_grid[r, c_idx] = 2
            else:
                heat_grid[r, c_idx] = 3

    cmap = ListedColormap(["#f5f5f5", "#fff3e0", "#fce4ec", "#ffebee"])
    ax3.imshow(heat_grid, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax3.set_xticks(range(len(sensor_keys)))
    ax3.set_xticklabels([SHORT_CODES[k] for k in sensor_keys], fontsize=8.2)
    ax3.xaxis.tick_top()
    ax3.set_yticks(range(config.NUM_NODES))
    ax3.set_yticklabels([f"Node {r + 1}" for r in range(config.NUM_NODES)], fontsize=7.8, family="monospace")
    ax3.set_xticks(np.arange(-0.5, len(sensor_keys), 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, config.NUM_NODES, 1), minor=True)
    ax3.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.8)
    ax3.tick_params(which="minor", length=0)

    for r in range(config.NUM_NODES):
        for c_idx, k in enumerate(sensor_keys):
            ch = by_key[r, k]
            if not ch["drifted"]:
                txt, tc = "-", MUTED
            else:
                m_code = "T" if ch["mechanism"] == "Thermal" else ("T+A" if ch["mechanism"] == "Thermal + Aging" else "A")
                suffix = " X" if ch["dead_fault"] else (f" R{ch['recals']}" if ch["recals"] else "")
                txt = f"{ch['peak_sigma']:.0f}s {m_code}{suffix}"
                tc = "#e65100" if m_code == "T" else "#b71c1c"
            ax3.text(c_idx, r, txt, ha="center", va="center", fontsize=6.8,
                     family="monospace", weight="bold" if ch["drifted"] else "normal", color=tc)

    # 4) Bottom-Right: Breakdown bar chart + concise text summary
    subgrid = grid[1, 1].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.25)
    ax4 = fig.add_subplot(subgrid[0])
    ax4.set_title("Drift Causes & Mitigation Counts", loc="left", fontsize=9.5, weight="bold")
    ax4.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.35)

    th_only = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal")
    ag_only = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Aging")
    both = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal + Aging")
    recal_fixed = sum(1 for c in summary["drifted_channels"] if c["recals"] > 0 and not c["node_dead"])
    heat_fixed = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal" and not c["node_dead"])
    lost = sum(1 for c in summary["drifted_channels"] if c["dead_fault"])

    labels = ["Dead (3+ recals)", "Recalibrated", "Heater mitigated", "Thermal + Aging", "Aging only", "Thermal only"]
    vals = [lost, recal_fixed, heat_fixed, both, ag_only, th_only]
    cols = ["#b71c1c", RECAL_C, "tab:blue", "tab:pink", AGING_C, THERMAL_C]
    y4 = np.arange(len(labels))
    ax4.barh(y4, vals, height=0.58, color=cols)
    ax4.set_yticks(y4)
    ax4.set_yticklabels(labels, fontsize=7.8)
    ax4.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax4.set_xlim(0, max(vals + [2]) * 1.2)
    for idx, v in enumerate(vals):
        ax4.text(v + 0.08, idx, str(v), va="center", fontsize=7.8, family="monospace")

    ax4_txt = fig.add_subplot(subgrid[1])
    ax4_txt.set_xticks([])
    ax4_txt.set_yticks([])
    for i, (line_txt, col) in enumerate(_build_findings(summary)):
        ax4_txt.text(0.02, 0.84 - i * 0.22, line_txt, va="center", fontsize=7.8, family="monospace", color=col)

    def _on_key(event):
        if event.key in ("escape", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", _on_key)
    return fig, summary


def _build_findings(summary):
    drifted = sorted(summary["drifted_channels"], key=lambda c: c["peak_sigma"], reverse=True)
    if not drifted:
        return [
            ("- 0/50 channels drifted beyond nominal noise.", OK),
            (f"- {summary['duration']} steps observed; 0 heaters, 0 recalibrations.", MUTED),
            ("- Press c/b/g/a/m/o during live run to test drift detection.", MUTED),
        ]

    worst = drifted[0]
    unit = UNITS[worst["kind"]]
    outcome = "DEAD (node removed)" if worst["node_dead"] else (
        f"{worst['recals']} recal(s)" if worst["recals"] else "stabilized"
    )
    th_cnt = sum(1 for c in drifted if "Thermal" in c["mechanism"])
    ag_cnt = sum(1 for c in drifted if "Aging" in c["mechanism"])

    return [
        (f"- Worst: N{worst['node'] + 1} {SHORT_CODES[worst['kind']]} peak {worst['peak_sigma']:.1f}s ({worst['peak_phys']:.2f} {unit})", TEXT),
        (f"  Mechanism: {worst['mechanism']} -> {outcome}", MUTED),
        (f"- Split: {th_cnt} thermal, {ag_cnt} aging ({summary['total_flagged_steps']} flagged ch-steps)", MUTED),
        (f"- Survival: {config.NUM_NODES - summary['dead_nodes']}/{config.NUM_NODES} nodes alive ({summary['pdr']:.1f}% PDR)",
         OK if summary["dead_nodes"] == 0 else THERMAL_C),
    ]


def show_session_report(sim):
    """Build and display the post-session report window."""
    if not sim.session["t"]:
        return
    build_session_report(sim)
    plt.show()
