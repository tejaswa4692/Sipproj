"""Compact post-session Matplotlib drift report."""
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

import config

BG = "#0b0f17"
PANEL = "#111722"
GRID = "#1b2434"
SPINE = "#243044"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
DIM = "#64748b"

OK = "#22c55e"
THERMAL_C = "#f59e0b"
AGING_C = "#ef4444"
BOTH_C = "#fb7185"
RECAL_C = "#a78bfa"
LINE_PALETTE = ["#ef4444", "#f59e0b", "#38bdf8", "#a78bfa", "#34d399", "#fb7185"]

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

            drifted = mechanism != "Nominal"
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
                "drifted": drifted,
                "signed_sigma_series": tot / noise,
            })

    by_kind = {}
    for kind in config.SENSORS:
        ch_kind = [c for c in channels if c["kind"] == kind]
        worst = max(ch_kind, key=lambda c: c["peak_sigma"])
        drifted_count = sum(1 for c in ch_kind if c["drifted"])
        by_kind[kind] = {
            "worst": worst,
            "drifted_count": drifted_count,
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


def _style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, loc="left", fontsize=9.2, weight="bold", color=TEXT, pad=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(labelsize=8, colors=MUTED, length=3)


def build_session_report(sim):
    """Build the post-session Matplotlib figure and return (fig, summary)."""
    summary = compute_drift_summary(sim)
    s = sim.session
    t_vals = np.asarray(s["t"], dtype=float)

    plt.rcParams.update({
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "xtick.color": DIM,
        "ytick.color": DIM,
        "axes.edgecolor": SPINE,
        "toolbar": "None",
    })

    fig = plt.figure(figsize=(13.4, 7.8), facecolor=BG)
    try:
        fig.canvas.manager.set_window_title("Session Drift Report")
    except Exception:
        pass

    grid = fig.add_gridspec(
        2, 2,
        width_ratios=[1.0, 1.15],
        height_ratios=[1.0, 1.05],
        left=0.075, right=0.975, top=0.865, bottom=0.07,
        hspace=0.34, wspace=0.23,
    )

    # Header
    fig.text(0.035, 0.945, "Session Drift Report", fontsize=15.5, weight="bold", color=TEXT)
    n_drifted = len(summary["drifted_channels"])
    fig.text(
        0.035, 0.912,
        f"Duration: {summary['duration']} steps  ·  Packet Delivery: {summary['pdr']:.1f}%  ·  "
        f"Drifted Channels: {n_drifted}/{len(summary['channels'])}  ·  "
        f"Heaters Triggered: {summary['heaters_triggered']}  ·  "
        f"Recalibrations: {summary['total_recals']}  ·  Dead Nodes: {summary['dead_nodes']}",
        fontsize=9.0, color=MUTED, family="monospace",
    )
    status_lbl = "NOMINAL SESSION" if n_drifted == 0 else (
        f"{summary['dead_nodes']} NODE(S) LOST" if summary["dead_nodes"] else f"{n_drifted} CHANNELS DRIFTED"
    )
    status_col = OK if n_drifted == 0 else (AGING_C if summary["dead_nodes"] else THERMAL_C)
    fig.text(0.975, 0.942, f"● {status_lbl}", ha="right", va="center", fontsize=10.5, weight="bold", color=status_col)
    fig.text(0.975, 0.018, "Press Esc or close window to exit", ha="right", fontsize=8, color=DIM, family="monospace")

    # 1) Top-Left: How much each sensor type drifted (Grouped Peak Thermal vs Peak Aging in sigma)
    ax1 = fig.add_subplot(grid[0, 0])
    _style_ax(ax1, "HOW MUCH SENSORS DRIFTED · PEAK BIAS (σ)")
    ax1.grid(axis="x", color=GRID, lw=0.6)
    kinds = list(config.SENSORS.keys())[::-1]
    y_pos = np.arange(len(kinds))
    th_vals = [summary["by_kind"][k]["peak_thermal_sigma"] for k in kinds]
    ag_vals = [summary["by_kind"][k]["peak_aging_sigma"] for k in kinds]

    ax1.barh(y_pos - 0.17, th_vals, height=0.30, color=THERMAL_C, alpha=0.92, label="Thermal peak")
    ax1.barh(y_pos + 0.17, ag_vals, height=0.30, color=AGING_C, alpha=0.92, label="Aging peak")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([SHORT_NAMES[k] for k in kinds], fontsize=8.5, color=TEXT)
    ax1.set_xlabel("Normalized peak drift (|bias| / σ)", fontsize=8.2)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=5))

    max_bar = max(th_vals + ag_vals + [4.0])
    ax1.set_xlim(0, max_bar * 1.48)
    for idx, k in enumerate(kinds):
        info = summary["by_kind"][k]
        bar_end = max(th_vals[idx], ag_vals[idx])
        if info["drifted_count"] > 0:
            txt = f"{info['peak_sigma']:.1f}σ ({info['peak_phys']:.2f} {UNITS[k]}, {info['drifted_count']}ch)"
            col = TEXT
        else:
            txt = f"{info['peak_sigma']:.1f}σ (nominal)"
            col = DIM
        ax1.text(bar_end + max_bar * 0.025, idx, txt, va="center", fontsize=7.6, color=col, family="monospace")
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5, ncol=2)

    # 2) Top-Right: How they drifted over time (signed bias / sigma trajectories)
    ax2 = fig.add_subplot(grid[0, 1])
    _style_ax(ax2, "HOW THEY DRIFTED OVER TIME · SIGNED BIAS (σ)")
    ax2.grid(color=GRID, lw=0.6)
    ax2.axhline(0.0, color=DIM, ls="--", lw=0.8, alpha=0.7)
    ax2.set_xlabel("Simulation step (t)", fontsize=8.2)
    ax2.set_ylabel("Signed bias / σ", fontsize=8.2)
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))

    drifted_sorted = sorted(summary["drifted_channels"], key=lambda c: c["peak_sigma"], reverse=True)
    if drifted_sorted and t_vals.size > 0:
        shown = drifted_sorted[:6]
        for idx, ch in enumerate(shown):
            col = LINE_PALETTE[idx % len(LINE_PALETTE)]
            tag = f"N{ch['node'] + 1} {SHORT_CODES[ch['kind']]} ({ch['mechanism']})"
            if ch["dead_fault"]:
                tag += " ×"
            elif ch["recals"]:
                tag += f" R{ch['recals']}"
            y_series = ch["signed_sigma_series"]
            ax2.plot(t_vals, y_series, color=col, lw=1.5, label=tag, zorder=3)

            # Mark death on curve
            if ch["node_dead"]:
                valid = np.where(~np.isnan(y_series))[0]
                if valid.size > 0:
                    last_i = valid[-1]
                    ax2.scatter([t_vals[last_i]], [y_series[last_i]], marker="x", s=45, color=AGING_C, zorder=5)

        # Mark recalibration & heater events
        recal_ts = [ev_t for ev_t, cat, _ in s["events"] if cat == "recal"]
        heat_ts = [ev_t for ev_t, cat, _ in s["events"] if cat == "heat"]
        for rt in recal_ts:
            ax2.axvline(rt, color=RECAL_C, ls=":", lw=0.8, alpha=0.55)
        for ht in heat_ts:
            ax2.axvline(ht, color=THERMAL_C, ls="--", lw=0.7, alpha=0.38)
        if recal_ts:
            ax2.plot([], [], color=RECAL_C, ls=":", lw=1.0, label="Recal event")
        if heat_ts:
            ax2.plot([], [], color=THERMAL_C, ls="--", lw=1.0, label="Heater ON")
        y_lo, y_hi = ax2.get_ylim()
        ax2.set_ylim(y_lo, y_hi + max(5.0, (y_hi - y_lo) * 0.25))
        ax2.legend(loc="upper left", frameon=False, fontsize=7.0, ncol=2)
    else:
        if t_vals.size > 0:
            mean_abs = np.nanmean([np.abs(c["signed_sigma_series"]) for c in summary["channels"]], axis=0)
            ax2.plot(t_vals, mean_abs, color=OK, lw=1.4, label="Network mean |bias|/σ")
        ax2.set_ylim(-1.0, 3.0)
        ax2.text(0.5, 0.62, "All 50 channels stayed within nominal noise bounds",
                 transform=ax2.transAxes, ha="center", color=OK, fontsize=8.8, weight="bold")
        ax2.legend(loc="upper left", frameon=False, fontsize=7.5)

    # 3) Bottom-Left: 10 x 5 Node-Sensor Drift & Mechanism Heatmap
    ax3 = fig.add_subplot(grid[1, 0])
    _style_ax(ax3, "NODE × SENSOR DRIFT MAP (PEAK σ & MECHANISM)")
    ax3.set_title("NODE × SENSOR DRIFT MAP (PEAK σ & MECHANISM)", loc="left", fontsize=9.2, weight="bold", color=TEXT, pad=18)
    for spine in ax3.spines.values():
        spine.set_visible(False)

    sensor_keys = list(config.SENSORS.keys())
    ax3.set_xlim(-0.05, len(sensor_keys) + 0.05)
    ax3.set_ylim(-0.05, config.NUM_NODES + 0.05)
    ax3.invert_yaxis()
    ax3.set_xticks([c + 0.5 for c in range(len(sensor_keys))])
    ax3.set_xticklabels([SHORT_CODES[k] for k in sensor_keys], fontsize=8.2, color=TEXT, weight="bold")
    ax3.xaxis.tick_top()
    ax3.set_yticks([r + 0.5 for r in range(config.NUM_NODES)])
    ax3.set_yticklabels([f"Node {r + 1}" for r in range(config.NUM_NODES)], fontsize=7.8, color=MUTED, family="monospace")
    ax3.tick_params(length=0, pad=4)

    max_heat = max([c["peak_sigma"] for c in summary["channels"]] + [10.0])
    by_key = {c["key"]: c for c in summary["channels"]}
    for r in range(config.NUM_NODES):
        for c_idx, k in enumerate(sensor_keys):
            ch = by_key[r, k]
            if not ch["drifted"]:
                fc, ec, txt, tc = "#131c2b", "#1e293b", "·", DIM
            else:
                ratio = min(1.0, math.log1p(ch["peak_sigma"]) / math.log1p(max_heat))
                if ch["mechanism"] == "Thermal":
                    fc = (0.16 + 0.28 * ratio, 0.14 + 0.13 * ratio, 0.09)
                    ec = THERMAL_C
                    tc = "#fde68a"
                    m_code = "T"
                elif ch["mechanism"] == "Thermal + Aging":
                    fc = (0.24 + 0.25 * ratio, 0.11, 0.16)
                    ec = BOTH_C
                    tc = "#fecdd3"
                    m_code = "T+A"
                else:
                    fc = (0.20 + 0.30 * ratio, 0.09, 0.11)
                    ec = AGING_C
                    tc = "#fecaca"
                    m_code = "A"
                suffix = "×" if ch["dead_fault"] else (f"R{ch['recals']}" if ch["recals"] else "")
                txt = f"{ch['peak_sigma']:.0f}σ {m_code}" + (f" {suffix}" if suffix else "")

            rect = FancyBboxPatch(
                (c_idx + 0.07, r + 0.07), 0.86, 0.86,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                fc=fc, ec=ec, lw=0.85,
            )
            ax3.add_patch(rect)
            ax3.text(c_idx + 0.5, r + 0.52, txt, ha="center", va="center",
                     fontsize=6.6, family="monospace", weight="bold" if ch["drifted"] else "normal", color=tc)

    # 4) Bottom-Right: Mechanism Breakdown & Key Findings
    ax4 = fig.add_subplot(grid[1, 1])
    _style_ax(ax4, "DRIFT CAUSES, MITIGATIONS & FINDINGS")
    for spine in ax4.spines.values():
        spine.set_visible(False)
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)

    th_only = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal")
    ag_only = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Aging")
    both = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal + Aging")
    recal_fixed = sum(1 for c in summary["drifted_channels"] if c["recals"] > 0 and not c["node_dead"])
    heat_fixed = sum(1 for c in summary["drifted_channels"] if c["mechanism"] == "Thermal" and not c["node_dead"])
    lost = sum(1 for c in summary["drifted_channels"] if c["dead_fault"])

    bars = [
        ("Thermal drift channels", th_only, THERMAL_C),
        ("Aging drift channels", ag_only, AGING_C),
        ("Thermal + Aging", both, BOTH_C),
        ("Heater mitigated", heat_fixed, "#38bdf8"),
        ("Software recalibrated", recal_fixed, RECAL_C),
        ("Declared dead (3+ recals)", lost, "#dc2626"),
    ]
    bar_max = max([val for _, val, _ in bars] + [1])

    for i, (label, val, col) in enumerate(bars):
        y = 0.89 - i * 0.088
        ax4.text(0.02, y, label, va="center", fontsize=8.0, color=MUTED)
        ax4.add_patch(FancyBboxPatch((0.46, y - 0.024), 0.42, 0.048,
                                     boxstyle="round,pad=0.0,rounding_size=0.01", fc="#172030", ec="none"))
        if val > 0:
            w = 0.42 * (val / bar_max)
            ax4.add_patch(FancyBboxPatch((0.46, y - 0.024), max(0.018, w), 0.048,
                                         boxstyle="round,pad=0.0,rounding_size=0.01", fc=col, ec="none", alpha=0.88))
        ax4.text(0.91, y, str(val), va="center", ha="left", fontsize=8.2, weight="bold", color=TEXT, family="monospace")

    # Divider line
    ax4.plot([0.02, 0.98], [0.38, 0.38], color=SPINE, lw=0.8)

    # Concise findings block
    lines = _build_findings(summary)
    for i, (line_txt, col) in enumerate(lines):
        ax4.text(0.02, 0.31 - i * 0.072, line_txt, va="center", fontsize=7.9, family="monospace", color=col)

    def _on_key(event):
        if event.key in ("escape", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", _on_key)
    return fig, summary


def _build_findings(summary):
    drifted = sorted(summary["drifted_channels"], key=lambda c: c["peak_sigma"], reverse=True)
    if not drifted:
        return [
            ("• 0/50 channels drifted beyond nominal noise.", OK),
            (f"• {summary['duration']} steps observed; 0 heaters, 0 recalibrations.", MUTED),
            ("• Press C/B/G/A/M/O during live run to test drift detection.", DIM),
        ]

    worst = drifted[0]
    unit = UNITS[worst["kind"]]
    outcome = "DEAD (node removed)" if worst["node_dead"] else (
        f"{worst['recals']} recal(s)" if worst["recals"] else "stabilized"
    )
    th_cnt = sum(1 for c in drifted if "Thermal" in c["mechanism"])
    ag_cnt = sum(1 for c in drifted if "Aging" in c["mechanism"])

    lines = [
        (f"• Worst drifter: N{worst['node'] + 1} {SHORT_CODES[worst['kind']]} "
         f"peak {worst['peak_sigma']:.1f}σ ({worst['peak_phys']:.2f} {unit})", TEXT),
        (f"  How: {worst['mechanism']} drift -> {outcome}", MUTED),
        (f"• Breakdown: {th_cnt} thermal-affected, {ag_cnt} aging-affected ({summary['total_flagged_steps']} flagged ch-steps)", MUTED),
        (f"• Network survival: {config.NUM_NODES - summary['dead_nodes']}/{config.NUM_NODES} nodes alive "
         f"({summary['pdr']:.1f}% packet delivery)", OK if summary["dead_nodes"] == 0 else THERMAL_C),
    ]
    return lines


def show_session_report(sim):
    """Build and display the post-session report window."""
    if not sim.session["t"]:
        return
    build_session_report(sim)
    plt.show()
