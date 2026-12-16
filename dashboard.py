"""Stock Matplotlib live dashboard for the sensor network simulation."""
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

import config

KEYS = {"c": "cold", **{v[4]: k for k, v in config.SENSORS.items()}}
SHORT_NAMES = {"baro": "Baro", "gyro": "Gyro", "air": "Air", "mag": "Mag", "flow": "Flow"}
SENSOR_COLORS = {
    "baro": "tab:blue",
    "gyro": "tab:purple",
    "air": "tab:green",
    "mag": "tab:orange",
    "flow": "tab:red",
}

BG = "#ffffff"
AX_BG = "#ffffff"
TEXT = "#111111"
MUTED = "#555555"

OK = "tab:green"
NOMINAL_LINE = "tab:blue"
MEDIAN_LINE = "#111111"
WARN = "tab:orange"
BAD = "tab:red"
RECAL = "tab:purple"
DEAD = "0.55"


class Dashboard:
    def __init__(self, sim):
        self.sim = sim
        self.paused = False
        self.frame = 0
        self.marked = set()
        self._closed = False

        # Disable built-in matplotlib key shortcuts so C/B/G/A/M/O/R/Space work cleanly.
        plt.rcParams.update({
            **{k: [] for k in plt.rcParams if k.startswith("keymap.")},
            "figure.facecolor": BG,
            "axes.facecolor": AX_BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#666666",
            "toolbar": "None",
        })

        self.fig = plt.figure(figsize=(16.0, 9.2), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Sensor Network Simulation")
        except Exception:
            pass

        grid = self.fig.add_gridspec(
            3, 4,
            width_ratios=[1.05, 1.05, 1.08, 1.12],
            height_ratios=[1.0, 1.0, 1.0],
            left=0.045, right=0.98, top=0.885, bottom=0.065,
            hspace=0.42, wspace=0.25,
        )

        self.fig.text(0.045, 0.952, "Sensor Network Drift Simulation", fontsize=14, weight="bold")
        self.kpi_text = self.fig.text(0.98, 0.952, "", ha="right", va="center", fontsize=9.5, family="monospace")
        self.fig.text(
            0.045, 0.922,
            "Keys: [c] cold snap  [b] baro  [g] gyro  [a] airspeed  [m] mag  [o] flow  [r] clear faults  [space] pause  [esc] close & report",
            fontsize=8.5, color=MUTED,
        )

        # Columns 0 & 1: 5 sensor signal panels + enclosure temperature
        titles = {
            "baro": "Barometer (hPa)",
            "gyro": "Gyroscope (deg/s)",
            "air": "Airspeed (m/s)",
            "mag": "Magnetometer (µT)",
            "flow": "Optical Flow (px/s)",
            "temp": "Enclosure Temp (°C)",
        }
        self.signal_axes = {}
        self.signal_lines = {}
        self.median_lines = {}
        self.panel_badges = {}

        for idx, (kind, title) in enumerate(titles.items()):
            ax = self._panel(grid[idx // 2, idx % 2], title)
            ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.35)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(labelsize=8)
            self.signal_axes[kind] = ax
            self.signal_lines[kind] = [
                ax.plot([], [], color=NOMINAL_LINE, lw=0.8, alpha=0.28, zorder=2)[0]
                for _ in range(config.NUM_NODES)
            ]
            self.median_lines[kind] = ax.plot([], [], color=MEDIAN_LINE, lw=1.3, ls="--", zorder=5, label="Median")[0]
            if kind == "temp":
                ax.axhline(config.SETPOINT, color="tab:blue", ls="--", lw=0.9, alpha=0.7, label=f"Setpoint ({config.SETPOINT:.0f}°C)")
                ax.axhline(config.SETPOINT - 3, color=WARN, ls=":", lw=1.0, alpha=0.85, label=f"Heater < {config.SETPOINT - 3:.0f}°C")
                ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85)
            self.panel_badges[kind] = ax.text(
                0.99, 1.02, "OK", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.8, family="monospace", color=OK,
            )

        # Column 2 Row 0: Normalized ML Drift Residuals (|r| / sigma)
        self.res_ax = self._panel(grid[0, 2], "Normalized Residuals (|r| / sigma)")
        self.res_ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.35)
        self.res_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        self.res_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        self.res_ax.tick_params(labelsize=8)
        self.res_ax.axhline(3.0, color="0.45", ls="--", lw=0.9)
        self.res_lines = {
            kind: self.res_ax.plot([], [], color=SENSOR_COLORS[kind], lw=1.3, label=SHORT_NAMES[kind])[0]
            for kind in config.SENSORS
        }
        self.res_ax.legend(loc="upper left", ncol=5, fontsize=7, frameon=True, framealpha=0.85,
                           handlelength=1.2, columnspacing=0.7, handletextpad=0.3)

        # Column 2 Row 1: Fault & Mitigation Timeline
        self.tl_ax = self._panel(grid[1, 2], "Fault & Mitigation Timeline")
        self.tl_ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.35)
        self.tl_ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        self.tl_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        self.tl_ax.tick_params(labelsize=8)
        self.tl_drift_line, = self.tl_ax.plot([], [], color=BAD, lw=1.5, label="Drifting")
        self.tl_heat_line, = self.tl_ax.plot([], [], color=WARN, lw=1.3, label="Heaters")
        self.tl_dead_line, = self.tl_ax.plot([], [], color="0.35", lw=1.2, ls="--", label="Dead")
        self.tl_fill = None

        self.tl_ax2 = self.tl_ax.twinx()
        self.tl_ax2.tick_params(axis="y", colors=RECAL, labelsize=7.5)
        self.tl_ax2.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        self.tl_recal_line, = self.tl_ax2.plot([], [], color=RECAL, lw=1.3, ls=":", label="Recals")
        l1, lb1 = self.tl_ax.get_legend_handles_labels()
        l2, lb2 = self.tl_ax2.get_legend_handles_labels()
        self.tl_ax.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=4, fontsize=6.8,
                          frameon=True, framealpha=0.85, handlelength=1.1, columnspacing=0.6, handletextpad=0.3)

        # Column 2 Row 2: 10 x 6 Channel Status Matrix (standard imshow grid)
        self._init_matrix(self._panel(grid[2, 2], "Channel Status & Recals"))

        # Column 3 Rows 0-1: Network Topology Map
        self._init_map(self._panel(grid[:2, 3], "Network Topology"))

        # Column 3 Row 2: Event Log
        log_ax = self._panel(grid[2, 3], "Event Log")
        log_ax.set_xticks([])
        log_ax.set_yticks([])
        self.log_texts = [
            log_ax.text(0.03, 0.90 - i * 0.112, "", transform=log_ax.transAxes,
                        family="monospace", fontsize=7.6, va="center")
            for i in range(8)
        ]

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)

    def _panel(self, spec, title):
        ax = self.fig.add_subplot(spec, facecolor=AX_BG)
        ax.set_title(title, loc="left", fontsize=9.5, weight="bold", pad=6)
        return ax

    def _init_matrix(self, ax):
        ax.set_title("Channel Status & Recals", loc="left", fontsize=9.5, weight="bold", pad=18)
        cols = ["B", "G", "A", "M", "O", "Temp"]
        self.matrix_data = np.zeros((config.NUM_NODES, len(cols)), dtype=float)
        # Discrete pastel colormap: 0=OK(light green), 1=Recal(light purple), 2=Cold/Heat(light amber), 3=Drift(light red), 4=Dead(light gray)
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#e8f5e9", "#ede7f6", "#fff3e0", "#ffebee", "#e0e0e0"])
        self.matrix_im = ax.imshow(self.matrix_data, cmap=cmap, vmin=0, vmax=4, aspect="auto")

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(config.NUM_NODES))
        ax.set_yticklabels([f"N{r + 1}" for r in range(config.NUM_NODES)], fontsize=7.5, family="monospace")
        ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, config.NUM_NODES, 1), minor=True)
        ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", length=2)

        self.matrix_labels = {}
        kinds = list(config.SENSORS.keys()) + ["temp"]
        for r in range(config.NUM_NODES):
            for c, kind in enumerate(kinds):
                self.matrix_labels[r, kind] = ax.text(
                    c, r, "OK", ha="center", va="center",
                    fontsize=6.8, family="monospace", color=TEXT,
                )

    def _init_map(self, ax):
        ax.set(xlim=(-1.72, 1.72), ylim=(-1.58, 1.44), xticks=[], yticks=[], aspect="equal")
        ax.add_patch(Circle((0, 0), 0.21, fc="#e3f2fd", ec="tab:blue", lw=1.6, zorder=3))
        ax.text(0, 0, "BASE", ha="center", va="center", weight="bold", fontsize=8.5, color="tab:blue", zorder=4)

        self.pos = []
        self.links = []
        self.packets = []
        self.halos = []
        self.rings = []
        self.dots = []
        self.temps = []

        for i in range(config.NUM_NODES):
            a = 2 * math.pi * i / config.NUM_NODES - math.pi / 2
            x, y = math.cos(a), math.sin(a)
            self.pos.append((x, y))
            self.links.append(ax.plot([0, x], [0, y], color="#cccccc", lw=1.0, zorder=1)[0])
            self.packets.append(ax.plot([], [], "o", ms=3.8, color="tab:blue", zorder=2)[0])
            self.halos.append(ax.add_patch(Circle((x, y), 0.20, fc=WARN, ec="none", alpha=0, zorder=2)))
            self.rings.append(ax.add_patch(Circle((x, y), 0.135, fc="white", ec=OK, lw=2.2, zorder=3)))
            self.dots.append([
                ax.add_patch(Circle((x - 0.10 + 0.05 * j, y - 0.185), 0.021, color=OK, zorder=4))
                for j in range(len(config.SENSORS))
            ])
            ax.text(x, y, str(i + 1), ha="center", va="center", weight="bold", fontsize=8.5, color=TEXT, zorder=4)
            ha = "right" if x < -0.25 else ("left" if x > 0.25 else "center")
            tx = x * 1.33 if abs(x) > 0.25 else x
            ty = (y - 0.31) if y < -0.85 else (y + 0.23 if y > 0.85 else y * 1.15)
            self.temps.append(ax.text(tx, ty, "", ha=ha, va="center", fontsize=7.5, color=MUTED, family="monospace"))

        ax.text(
            0.0, -1.49,
            "Green=OK  Red=Drift  Purple=Recal  Orange=Heat  X=Dead",
            ha="center", va="center", fontsize=6.5, color=MUTED,
        )

    def _mark_dead(self, i):
        if i in self.marked:
            return
        self.marked.add(i)
        x, y = self.pos[i]
        ax = self.rings[i].axes
        for dy in (-0.12, 0.12):
            ax.plot([x - 0.12, x + 0.12], [y - dy, y + dy], color=BAD, lw=2.8, zorder=5)
        kinds = "+".join(k.upper() for n, k in sorted(self.sim.base.faulty) if n == i)
        self.temps[i].set_text(f"DEAD:{kinds}")
        self.temps[i].set_color(BAD)
        self.temps[i].set_weight("bold")
        self.links[i].set_visible(False)
        self.packets[i].set_visible(False)

    def on_key(self, event):
        if event.key in KEYS:
            self.sim.inject(KEYS[event.key])
        elif event.key == "r":
            self.sim.clear_faults()
        elif event.key == " ":
            self.paused = not self.paused
        elif event.key == "escape":
            plt.close(self.fig)

    def on_close(self, _event):
        self._closed = True
        if hasattr(self, "anim") and self.anim.event_source is not None:
            self.anim.event_source.stop()

    def _sensor_dot_color(self, i, kind):
        if (i, kind) in self.sim.base.faulty:
            return DEAD
        if self.sim.base.flag[i, kind]:
            return BAD
        if self.sim.base.recals[i, kind] > 0:
            return RECAL
        return OK

    def _update_signals(self):
        t = self.sim.env.t
        for kind, lines in self.signal_lines.items():
            series_list = self.sim.history[kind]
            drifting_nodes = []
            heating_nodes = []

            for i, (line, data) in enumerate(zip(lines, series_list)):
                xs = range(t - len(data), t)
                line.set_data(xs, list(data))
                if i in self.sim.base.dead:
                    line.set_color(DEAD)
                    line.set_linewidth(0.6)
                    line.set_alpha(0.25)
                    line.set_zorder(1)
                elif kind != "temp" and self.sim.base.flag[i, kind]:
                    line.set_color(BAD)
                    line.set_linewidth(1.6)
                    line.set_alpha(0.95)
                    line.set_zorder(4)
                    drifting_nodes.append(f"N{i + 1}")
                elif kind == "temp" and (self.sim.nodes[i].heating or self.sim.nodes[i].cold):
                    line.set_color(WARN)
                    line.set_linewidth(1.5)
                    line.set_alpha(0.92)
                    line.set_zorder(3)
                    heating_nodes.append(f"N{i + 1}")
                else:
                    line.set_color(NOMINAL_LINE)
                    line.set_linewidth(0.8)
                    line.set_alpha(0.28)
                    line.set_zorder(2)

            med = self.sim.median_history[kind]
            self.median_lines[kind].set_data(range(t - len(med), t), list(med))

            ax = self.signal_axes[kind]
            ax.relim()
            ax.autoscale_view()

            badge = self.panel_badges[kind]
            if kind == "temp":
                if heating_nodes:
                    badge.set_text(f"THERMAL: {','.join(heating_nodes[:3])}")
                    badge.set_color(WARN)
                else:
                    badge.set_text("OK")
                    badge.set_color(OK)
            elif drifting_nodes:
                badge.set_text(f"DRIFT: {','.join(drifting_nodes[:3])}")
                badge.set_color(BAD)
            else:
                badge.set_text("OK")
                badge.set_color(OK)

    def _update_analytics(self):
        t = self.sim.env.t
        max_res = 5.0
        for kind, line in self.res_lines.items():
            data = list(self.sim.residual_history[kind])
            line.set_data(range(t - len(data), t), data)
            if data:
                max_res = max(max_res, max(data) * 1.15)
        self.res_ax.set_xlim(max(0, t - 200), max(10, t))
        self.res_ax.set_ylim(0, max_res)

        tl = self.sim.timeline
        xs = list(tl["t"])
        if xs:
            drifting = list(tl["drifting"])
            heating = list(tl["heating"])
            dead = list(tl["dead"])
            recals = list(tl["recals"])
            self.tl_drift_line.set_data(xs, drifting)
            self.tl_heat_line.set_data(xs, heating)
            self.tl_dead_line.set_data(xs, dead)
            self.tl_recal_line.set_data(xs, recals)

            if self.tl_fill is not None:
                self.tl_fill.remove()
            self.tl_fill = self.tl_ax.fill_between(xs, 0, drifting, color=BAD, alpha=0.12)

            self.tl_ax.set_xlim(xs[0], max(xs[-1], xs[0] + 10))
            self.tl_ax.set_ylim(0, max(3, max(drifting + heating + dead) + 1))
            self.tl_ax2.set_ylim(0, max(3, max(recals) + 1))

        kinds = list(config.SENSORS.keys())
        for n, node in enumerate(self.sim.nodes):
            is_dead = n in self.sim.base.dead
            for c_idx, kind in enumerate(kinds):
                lbl = self.matrix_labels[n, kind]
                if (n, kind) in self.sim.base.faulty:
                    self.matrix_data[n, c_idx] = 3
                    lbl.set_text("X")
                    lbl.set_color("#b71c1c")
                elif is_dead:
                    self.matrix_data[n, c_idx] = 4
                    lbl.set_text("-")
                    lbl.set_color(MUTED)
                elif self.sim.base.flag[n, kind]:
                    r = self.sim.base.recals[n, kind]
                    self.matrix_data[n, c_idx] = 3
                    lbl.set_text(f"R{r}!" if r else "DRF")
                    lbl.set_color("#b71c1c")
                elif self.sim.base.recals[n, kind] > 0:
                    r = self.sim.base.recals[n, kind]
                    self.matrix_data[n, c_idx] = 1
                    lbl.set_text(f"R{r}")
                    lbl.set_color("#4a148c")
                else:
                    self.matrix_data[n, c_idx] = 0
                    lbl.set_text("OK")
                    lbl.set_color("#1b5e20")

            t_lbl = self.matrix_labels[n, "temp"]
            if is_dead:
                self.matrix_data[n, 5] = 4
                t_lbl.set_text("OFF")
                t_lbl.set_color(MUTED)
            elif node.heating:
                self.matrix_data[n, 5] = 2
                t_lbl.set_text(f"{node.temperature:.0f}H")
                t_lbl.set_color("#e65100")
            elif node.temperature < config.SETPOINT - 3:
                self.matrix_data[n, 5] = 2
                t_lbl.set_text(f"{node.temperature:.0f}C")
                t_lbl.set_color("#0d47a1")
            else:
                self.matrix_data[n, 5] = 0
                t_lbl.set_text(f"{node.temperature:.0f}°")
                t_lbl.set_color(TEXT)

        self.matrix_im.set_data(self.matrix_data)

    def _update_map_and_header(self):
        pulse = 0.5 + 0.5 * math.sin(self.frame / 2.2)
        for i, node in enumerate(self.sim.nodes):
            colors = [self._sensor_dot_color(i, k) for k in config.SENSORS]
            for dot, c in zip(self.dots[i], colors):
                dot.set_color(c)
            if i in self.sim.base.dead:
                self.rings[i].set_edgecolor(DEAD)
                self.halos[i].set_alpha(0)
                self._mark_dead(i)
                continue
            alarm = BAD in colors
            self.rings[i].set_edgecolor(BAD if alarm else (RECAL if RECAL in colors else OK))
            self.halos[i].set_color(WARN if node.heating else BAD)
            self.halos[i].set_alpha(0.18 + 0.30 * pulse if (node.heating or alarm) else 0)
            self.links[i].set_color(BAD if alarm else "#cccccc")
            f = 1 - ((self.frame + i * 3) % 12) / 12
            x, y = self.pos[i]
            self.packets[i].set_data([x * f], [y * f])
            self.packets[i].set_color(BAD if alarm else "tab:blue")
            self.temps[i].set_text(f"{node.temperature:.1f}°")
            self.temps[i].set_color(WARN if node.heating else MUTED)

        bad = sum(self.sim.base.flag.values())
        heaters = sum(1 for n in self.sim.nodes if n.heating and n.id not in self.sim.base.dead)
        recals = sum(self.sim.base.recals.values())
        dead = len(self.sim.base.dead)
        pdr = self.sim.timeline["pdr"][-1] if self.sim.timeline["pdr"] else 100.0
        state = "PAUSED" if self.paused else ("DEAD" if dead else ("DRIFT" if bad else ("HEATING" if heaters else "NOMINAL")))
        self.kpi_text.set_text(
            f"t={self.sim.env.t:04d} | PDR={pdr:4.1f}% | Drifting={bad} | Heaters={heaters} | Recals={recals} | Dead={dead} | [{state}]"
        )
        self.kpi_text.set_color(BAD if (bad or dead) else (WARN if (heaters or self.paused) else OK))

    def _update_log(self):
        log = list(self.sim.base.log)
        for i, text in enumerate(self.log_texts):
            msg = log[i] if i < len(log) else ""
            text.set_text(msg)
            if "DEAD" in msg or "drift" in msg:
                text.set_color("#c62828")
            elif "heating" in msg or ">>" in msg:
                text.set_color("#ef6c00")
            elif "recalibration" in msg:
                text.set_color("#6a1b9a")
            else:
                text.set_color("#2e7d32")

    def update(self, _):
        if self._closed:
            return
        if not self.paused:
            self.sim.step()
            self.frame += 1
        self._update_signals()
        self._update_analytics()
        self._update_map_and_header()
        self._update_log()

    def run(self):
        self.anim = FuncAnimation(self.fig, self.update, interval=100, cache_frame_data=False)
        plt.show()
        if self.sim.env.t > 0:
            from report import show_session_report
            show_session_report(self.sim)
