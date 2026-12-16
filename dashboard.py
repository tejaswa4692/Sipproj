"""Engineering telemetry live dashboard for the sensor network simulation."""
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import MaxNLocator

import config

KEYS = {"c": "cold", **{v[4]: k for k, v in config.SENSORS.items()}}
SHORT_NAMES = {"baro": "Baro", "gyro": "Gyro", "air": "Air", "mag": "Mag", "flow": "Flow"}
SENSOR_COLORS = {
    "baro": "#38bdf8",
    "gyro": "#a78bfa",
    "air": "#34d399",
    "mag": "#fbbf24",
    "flow": "#fb7185",
}

BG = "#0b0f17"
PANEL = "#111722"
GRID = "#1b2434"
SPINE = "#243044"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
DIM = "#64748b"

OK = "#22c55e"
NOMINAL_LINE = "#5b7fa6"
MEDIAN_LINE = "#f1f5f9"
WARN = "#f59e0b"
BAD = "#ef4444"
RECAL = "#a78bfa"
DEAD = "#475569"


class Dashboard:
    def __init__(self, sim):
        self.sim = sim
        self.paused = False
        self.frame = 0
        self.marked = set()
        self._closed = False

        plt.rcParams.update({
            **{k: [] for k in plt.rcParams if k.startswith("keymap.")},
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": DIM,
            "ytick.color": DIM,
            "axes.edgecolor": SPINE,
            "toolbar": "None",
        })

        self.fig = plt.figure(figsize=(16.5, 9.4), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("Sensor Network Drift Telemetry")
        except Exception:
            pass

        grid = self.fig.add_gridspec(
            3, 4,
            width_ratios=[1.05, 1.05, 1.08, 1.12],
            height_ratios=[1.0, 1.0, 1.0],
            left=0.045, right=0.985, top=0.885, bottom=0.065,
            hspace=0.40, wspace=0.23,
        )

        # Header & live KPI strip
        self.fig.text(0.045, 0.953, "Sensor Network Drift Telemetry", fontsize=16, weight="bold", color=TEXT)
        self.fig.text(
            0.045, 0.924,
            f"{config.NUM_NODES} nodes  ·  {len(config.SENSORS)} sensors/node  ·  Random Forest residual detector",
            fontsize=8.8, color=MUTED,
        )
        self.kpi_text = self.fig.text(0.845, 0.942, "", ha="right", va="center", fontsize=9.2, family="monospace", color=MUTED)
        self.banner = self.fig.text(0.985, 0.942, "", ha="right", va="center", fontsize=10.5, weight="bold", color=OK)

        # Footer keybind guide
        self.fig.text(
            0.045, 0.018,
            "[C] Cold snap   [B] Baro   [G] Gyro   [A] Airspeed   [M] Mag   [O] Flow (aging)   "
            "[R] Clear faults   [Space] Pause   [Esc / Close] End & Report",
            fontsize=8.4, color=DIM, family="monospace",
        )

        # Columns 0 & 1: 5 sensor signal panels + enclosure temperature
        titles = {**{k: v[0].replace("  ", " · ") for k, v in config.SENSORS.items()}, "temp": "ENCLOSURE TEMP · °C"}
        self.signal_axes = {}
        self.signal_lines = {}
        self.median_lines = {}
        self.panel_badges = {}

        for idx, (kind, title) in enumerate(titles.items()):
            ax = self._panel(grid[idx // 2, idx % 2], title)
            ax.grid(color=GRID, lw=0.6, alpha=0.85)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(labelsize=7.5, length=2.5)
            self.signal_axes[kind] = ax
            self.signal_lines[kind] = [
                ax.plot([], [], color=NOMINAL_LINE, lw=0.8, alpha=0.32, zorder=2)[0]
                for _ in range(config.NUM_NODES)
            ]
            self.median_lines[kind] = ax.plot([], [], color=MEDIAN_LINE, lw=1.25, ls="--", alpha=0.88, zorder=5)[0]
            if kind == "temp":
                ax.axhline(config.SETPOINT, color="#38bdf8", ls="--", lw=0.85, alpha=0.55, zorder=1)
                ax.axhline(config.SETPOINT - 3, color=WARN, ls=":", lw=0.95, alpha=0.65, zorder=1)
                ax.text(0.02, 0.08, f"Setpoint {config.SETPOINT:.0f}°C  |  Heater < {config.SETPOINT - 3:.0f}°C",
                        transform=ax.transAxes, fontsize=7, color=DIM)
            self.panel_badges[kind] = ax.text(
                0.99, 1.03, "NOMINAL", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, weight="bold", color=OK, family="monospace",
            )

        # Column 2 Row 0: Normalized ML Drift Residuals (|r| / sigma)
        self.res_ax = self._panel(grid[0, 2], "NORMALIZED RESIDUALS · |r| / σ")
        self.res_ax.grid(color=GRID, lw=0.6, alpha=0.85)
        self.res_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        self.res_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        self.res_ax.tick_params(labelsize=7.5, length=2.5)
        self.res_ax.axhline(3.0, color=DIM, ls="--", lw=0.8, alpha=0.7)
        self.res_lines = {
            kind: self.res_ax.plot([], [], color=SENSOR_COLORS[kind], lw=1.3, label=SHORT_NAMES[kind])[0]
            for kind in config.SENSORS
        }
        self.res_ax.legend(
            loc="upper left", ncol=5, frameon=False, fontsize=6.8,
            handlelength=1.1, columnspacing=0.8, handletextpad=0.35,
        )

        # Column 2 Row 1: Fault & Mitigation Timeline
        self.tl_ax = self._panel(grid[1, 2], "FAULT & MITIGATION TIMELINE")
        self.tl_ax.grid(color=GRID, lw=0.6, alpha=0.85)
        self.tl_ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        self.tl_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        self.tl_ax.tick_params(labelsize=7.5, length=2.5)
        self.tl_drift_line, = self.tl_ax.plot([], [], color=BAD, lw=1.5, label="Drifting")
        self.tl_heat_line, = self.tl_ax.plot([], [], color=WARN, lw=1.3, label="Heaters")
        self.tl_dead_line, = self.tl_ax.plot([], [], color=MUTED, lw=1.2, ls="--", label="Dead nodes")
        self.tl_fill = None

        self.tl_ax2 = self.tl_ax.twinx()
        self.tl_ax2.spines["top"].set_visible(False)
        self.tl_ax2.spines["left"].set_visible(False)
        self.tl_ax2.spines["right"].set_color(SPINE)
        self.tl_ax2.tick_params(axis="y", colors=RECAL, labelsize=7.2, length=2.5)
        self.tl_ax2.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        self.tl_recal_line, = self.tl_ax2.plot([], [], color=RECAL, lw=1.25, ls=":", label="Recals")
        lines_1, labels_1 = self.tl_ax.get_legend_handles_labels()
        lines_2, labels_2 = self.tl_ax2.get_legend_handles_labels()
        self.tl_ax.legend(
            lines_1 + lines_2, labels_1 + labels_2,
            loc="upper left", ncol=4, frameon=False, fontsize=6.6,
            handlelength=1.1, columnspacing=0.7, handletextpad=0.3,
        )

        # Column 2 Row 2: 10 x 6 Channel Health & Recal Matrix
        mat_ax = self._panel(grid[2, 2], "CHANNEL HEALTH & RECAL MATRIX")
        mat_ax.set_title("CHANNEL HEALTH & RECAL MATRIX", loc="left", fontsize=8.8, weight="bold", color=TEXT, pad=18)
        self._init_matrix(mat_ax)

        # Column 3 Rows 0-1: Network Topology Map
        self._init_map(self._panel(grid[:2, 3], "NETWORK TOPOLOGY"))

        # Column 3 Row 2: Event Log
        log_ax = self._panel(grid[2, 3], "EVENT LOG")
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
        ax = self.fig.add_subplot(spec, facecolor=PANEL)
        ax.set_title(title, loc="left", fontsize=8.8, weight="bold", color=TEXT, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE)
        ax.spines["bottom"].set_color(SPINE)
        return ax

    def _init_matrix(self, ax):
        cols = ["B", "G", "A", "M", "O", "TEMP"]
        n_cols = len(cols)
        n_rows = config.NUM_NODES
        ax.set_xlim(-0.05, n_cols + 0.05)
        ax.set_ylim(-0.05, n_rows + 0.05)
        ax.invert_yaxis()
        ax.set_xticks([c + 0.5 for c in range(n_cols)])
        ax.set_xticklabels(cols, fontsize=7.5, color=MUTED, weight="bold")
        ax.xaxis.tick_top()
        ax.set_yticks([r + 0.5 for r in range(n_rows)])
        ax.set_yticklabels([f"N{r + 1}" for r in range(n_rows)], fontsize=7.5, color=MUTED, family="monospace")
        ax.tick_params(length=0, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)

        self.matrix_cells = {}
        self.matrix_labels = {}
        kinds = list(config.SENSORS.keys()) + ["temp"]
        for r in range(n_rows):
            for c, kind in enumerate(kinds):
                rect = FancyBboxPatch(
                    (c + 0.08, r + 0.08), 0.84, 0.84,
                    boxstyle="round,pad=0.02,rounding_size=0.12",
                    fc="#162822", ec="#223630", lw=0.8,
                )
                ax.add_patch(rect)
                txt = ax.text(
                    c + 0.5, r + 0.52, "OK", ha="center", va="center",
                    fontsize=6.5, family="monospace", weight="bold", color=OK,
                )
                self.matrix_cells[r, kind] = rect
                self.matrix_labels[r, kind] = txt

    def _init_map(self, ax):
        ax.set(xlim=(-1.72, 1.72), ylim=(-1.58, 1.44), xticks=[], yticks=[], aspect="equal")
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.add_patch(Circle((0, 0), 0.21, fc="#17253b", ec="#38bdf8", lw=1.6, zorder=3))
        ax.text(0, 0, "BASE", ha="center", va="center", weight="bold", fontsize=8.5, color="#38bdf8", zorder=4)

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
            self.links.append(ax.plot([0, x], [0, y], color="#23324d", lw=1.1, zorder=1)[0])
            self.packets.append(ax.plot([], [], "o", ms=3.8, color="#38bdf8", zorder=2)[0])
            self.halos.append(ax.add_patch(Circle((x, y), 0.20, fc=WARN, ec="none", alpha=0, zorder=2)))
            self.rings.append(ax.add_patch(Circle((x, y), 0.135, fc=PANEL, ec=OK, lw=2.2, zorder=3)))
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
            "● OK   ● Drift   ● Recal   ● Heater   × Dead   |   dots: B G A M O",
            ha="center", va="center", fontsize=7.0, color=DIM, family="monospace",
        )

    def _mark_dead(self, i):
        if i in self.marked:
            return
        self.marked.add(i)
        x, y = self.pos[i]
        ax = self.rings[i].axes
        for dy in (-0.12, 0.12):
            ax.plot([x - 0.12, x + 0.12], [y - dy, y + dy], color=BAD, lw=3.0, zorder=5)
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
                    line.set_alpha(0.18)
                    line.set_zorder(1)
                elif kind != "temp" and self.sim.base.flag[i, kind]:
                    line.set_color(BAD)
                    line.set_linewidth(1.65)
                    line.set_alpha(0.95)
                    line.set_zorder(4)
                    drifting_nodes.append(f"N{i + 1}")
                elif kind == "temp" and (self.sim.nodes[i].heating or self.sim.nodes[i].cold):
                    line.set_color(WARN)
                    line.set_linewidth(1.55)
                    line.set_alpha(0.92)
                    line.set_zorder(3)
                    heating_nodes.append(f"N{i + 1}")
                else:
                    line.set_color(NOMINAL_LINE)
                    line.set_linewidth(0.8)
                    line.set_alpha(0.32)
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
                    badge.set_text("NOMINAL")
                    badge.set_color(OK)
            elif drifting_nodes:
                badge.set_text(f"DRIFT: {','.join(drifting_nodes[:3])}")
                badge.set_color(BAD)
            else:
                badge.set_text("NOMINAL")
                badge.set_color(OK)

    def _update_analytics(self):
        t = self.sim.env.t
        # 1) Normalized residuals
        max_res = 5.0
        for kind, line in self.res_lines.items():
            data = list(self.sim.residual_history[kind])
            line.set_data(range(t - len(data), t), data)
            if data:
                max_res = max(max_res, max(data) * 1.15)
        self.res_ax.set_xlim(max(0, t - 200), max(10, t))
        self.res_ax.set_ylim(0, max_res)

        # 2) Fault & Mitigation Timeline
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
            self.tl_fill = self.tl_ax.fill_between(xs, 0, drifting, color=BAD, alpha=0.14)

            self.tl_ax.set_xlim(xs[0], max(xs[-1], xs[0] + 10))
            self.tl_ax.set_ylim(0, max(3, max(drifting + heating + dead) + 1))
            self.tl_ax2.set_ylim(0, max(3, max(recals) + 1))

        # 3) 10 x 6 Matrix
        for n, node in enumerate(self.sim.nodes):
            is_dead = n in self.sim.base.dead
            for kind in config.SENSORS:
                rect = self.matrix_cells[n, kind]
                lbl = self.matrix_labels[n, kind]
                if (n, kind) in self.sim.base.faulty:
                    rect.set_facecolor("#2b151a")
                    rect.set_edgecolor(BAD)
                    lbl.set_text("×")
                    lbl.set_color(BAD)
                elif is_dead:
                    rect.set_facecolor("#151a24")
                    rect.set_edgecolor("#222b3a")
                    lbl.set_text("-")
                    lbl.set_color(DIM)
                elif self.sim.base.flag[n, kind]:
                    r = self.sim.base.recals[n, kind]
                    rect.set_facecolor("#3d161b")
                    rect.set_edgecolor(BAD)
                    lbl.set_text(f"R{r}!" if r else "DRF")
                    lbl.set_color("#fca5a5")
                elif self.sim.base.recals[n, kind] > 0:
                    r = self.sim.base.recals[n, kind]
                    rect.set_facecolor("#211c3a")
                    rect.set_edgecolor(RECAL)
                    lbl.set_text(f"R{r}")
                    lbl.set_color("#ddd6fe")
                else:
                    rect.set_facecolor("#142720")
                    rect.set_edgecolor("#1e3d31")
                    lbl.set_text("OK")
                    lbl.set_color(OK)

            t_rect = self.matrix_cells[n, "temp"]
            t_lbl = self.matrix_labels[n, "temp"]
            if is_dead:
                t_rect.set_facecolor("#151a24")
                t_rect.set_edgecolor("#222b3a")
                t_lbl.set_text("OFF")
                t_lbl.set_color(DIM)
            elif node.heating:
                t_rect.set_facecolor("#382510")
                t_rect.set_edgecolor(WARN)
                t_lbl.set_text(f"{node.temperature:.0f}°H")
                t_lbl.set_color("#fcd34d")
            elif node.temperature < config.SETPOINT - 3:
                t_rect.set_facecolor("#18293d")
                t_rect.set_edgecolor("#38bdf8")
                t_lbl.set_text(f"{node.temperature:.0f}°C")
                t_lbl.set_color("#7dd3fc")
            else:
                t_rect.set_facecolor("#142230")
                t_rect.set_edgecolor("#213447")
                t_lbl.set_text(f"{node.temperature:.0f}°")
                t_lbl.set_color(MUTED)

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
            self.halos[i].set_alpha(0.18 + 0.34 * pulse if (node.heating or alarm) else 0)
            self.links[i].set_color(BAD if alarm else "#23324d")
            f = 1 - ((self.frame + i * 3) % 12) / 12
            x, y = self.pos[i]
            self.packets[i].set_data([x * f], [y * f])
            self.packets[i].set_color(BAD if alarm else "#38bdf8")
            self.temps[i].set_text(f"{node.temperature:.1f}°")
            self.temps[i].set_color(WARN if node.heating else MUTED)

        bad = sum(self.sim.base.flag.values())
        heaters = sum(1 for n in self.sim.nodes if n.heating and n.id not in self.sim.base.dead)
        recals = sum(self.sim.base.recals.values())
        dead = len(self.sim.base.dead)
        pdr = self.sim.timeline["pdr"][-1] if self.sim.timeline["pdr"] else 100.0
        self.kpi_text.set_text(
            f"t={self.sim.env.t:04d}  |  PDR {pdr:4.1f}%  |  Heaters {heaters}  |  Recals {recals}  |  Dead {dead}"
        )
        if self.paused:
            self.banner.set_text("PAUSED")
            self.banner.set_color(WARN)
        elif dead > 0:
            self.banner.set_text(f"● {bad} DRIFTING · {dead} DEAD")
            self.banner.set_color(BAD)
        elif bad > 0:
            self.banner.set_text(f"● {bad} DRIFTING")
            self.banner.set_color(BAD)
        elif heaters > 0:
            self.banner.set_text(f"● HEATING ({heaters})")
            self.banner.set_color(WARN)
        else:
            self.banner.set_text("● ALL NOMINAL")
            self.banner.set_color(OK)

    def _update_log(self):
        log = list(self.sim.base.log)
        for i, text in enumerate(self.log_texts):
            msg = log[i] if i < len(log) else ""
            text.set_text(msg)
            if "DEAD" in msg or "drift" in msg:
                text.set_color("#f87171")
            elif "heating" in msg or ">>" in msg:
                text.set_color("#fbbf24")
            elif "recalibration" in msg:
                text.set_color("#c4b5fd")
            else:
                text.set_color("#34d399")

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
