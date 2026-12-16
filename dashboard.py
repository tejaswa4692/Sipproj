"""Dark neon live dashboard."""
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import math
import config

KEYS = {"c": "cold", **{v[4]: k for k, v in config.SENSORS.items()}}
BG, PANEL, TEXT, DIM = "#070b16", "#0e1526", "#e6f1ff", "#5b6b8c"
OK, BAD, DEAD, HOT = "#00f5a0", "#ff2e63", "#4a4f5c", "#ffb000"
COLORS = ["#00e5ff", "#ff4dd2", "#b4ff39", "#ffd166", "#9d7bff",
          "#ff7a45", "#3cffd0", "#5b9dff", "#ff6b8b", "#f2f2f2"]


class Dashboard:
    def __init__(self, sim):
        self.sim, self.paused, self.frame = sim, False, 0
        self.marked = set()
        plt.rcParams.update({**{k: [] for k in plt.rcParams if k.startswith("keymap.")},
                             "text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM,
                             "ytick.color": DIM, "axes.edgecolor": "#1d2a47", "toolbar": "None"})
        self.fig = plt.figure(figsize=(17, 9.5), facecolor=BG)
        grid = self.fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.25], left=0.05, right=0.98,
                                     top=0.89, bottom=0.05, hspace=0.35, wspace=0.08)
        self.fig.text(0.05, 0.955, "SENSOR NETWORK  //  BASE STATION", fontsize=19, weight="bold", color=COLORS[0])
        self.banner = self.fig.text(0.98, 0.955, "", ha="right", fontsize=14, weight="bold")
        self.fig.text(0.05, 0.922, "C cold snap    B baro   G gyro   A airspeed   M mag   O optical flow  (aging)    R remove faults    SPACE pause",
                      fontsize=9, color=DIM)

        titles = {**{k: v[0] for k, v in config.SENSORS.items()}, "temp": "ENCLOSURE TEMP  °C"}
        self.lines, self.glows = {}, {}
        for row, (kind, title) in enumerate(titles.items()):
            ax = self.panel(grid[row // 2, row % 2], title)
            ax.grid(color="#1d2a47", lw=0.6)
            self.glows[kind] = [ax.plot([], [], color=c, lw=5, alpha=0.12)[0] for c in COLORS]
            self.lines[kind] = [ax.plot([], [], color=c, lw=1.1)[0] for c in COLORS]

        self.draw_map(self.panel(grid[:2, 2], "NETWORK MAP   dots = B G A M O"))
        ax = self.panel(grid[2, 2], "EVENT LOG")
        ax.set_xticks([])
        ax.set_yticks([])
        self.log = [ax.text(0.03, 0.9 - i * 0.115, "", transform=ax.transAxes, family="monospace",
                            fontsize=8.5, va="center") for i in range(8)]
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def panel(self, spec, title):
        ax = self.fig.add_subplot(spec, facecolor=PANEL)
        ax.set_title(title, loc="left", fontsize=10, weight="bold", color=TEXT)
        return ax

    def draw_map(self, ax):
        ax.set(xlim=(-1.4, 1.4), ylim=(-1.3, 1.3), xticks=[], yticks=[], aspect="equal")
        ax.add_patch(Circle((0, 0), 0.2, color=COLORS[0], alpha=0.2))
        ax.text(0, 0, "BASE", ha="center", va="center", weight="bold")
        self.pos, self.links, self.packets = [], [], []
        self.halos, self.rings, self.dots, self.temps = [], [], [], []
        for i in range(config.NUM_NODES):
            a = 2 * math.pi * i / config.NUM_NODES
            x, y = math.cos(a), math.sin(a)
            self.pos.append((x, y))
            self.links.append(ax.plot([0, x], [0, y], color="#1d2a47", lw=1, zorder=0)[0])
            self.packets.append(ax.plot([], [], "o", ms=4, color=COLORS[0])[0])
            self.halos.append(ax.add_patch(Circle((x, y), 0.2, color=HOT, alpha=0)))
            self.rings.append(ax.add_patch(Circle((x, y), 0.135, fc=PANEL, lw=3)))
            self.dots.append([ax.add_patch(Circle((x - 0.12 + 0.06 * j, y - 0.19), 0.025, color=OK, zorder=4))
                              for j in range(len(config.SENSORS))])
            ax.text(x, y, str(i + 1), ha="center", va="center", weight="bold", fontsize=9)
            self.temps.append(ax.text(x * 1.27, y * 1.22, "", ha="center", va="center", fontsize=8, color=DIM))

    def mark_dead(self, i):
        if i in self.marked:
            return
        self.marked.add(i)
        x, y = self.pos[i]
        ax = self.rings[i].axes
        for dy in (-0.14, 0.14):
            ax.plot([x - 0.14, x + 0.14], [y - dy, y + dy], color="#ff0033", lw=4, zorder=5)
        kinds = " + ".join(k.upper() for n, k in sorted(self.sim.base.faulty) if n == i)
        self.temps[i].set_text(f"DEAD: {kinds}")
        self.temps[i].set_color("#ff0033")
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

    def color(self, i, kind):
        if (i, kind) in self.sim.base.faulty:
            return DEAD
        return BAD if self.sim.base.flag[i, kind] else OK

    def update_map(self):
        pulse = 0.5 + 0.5 * math.sin(self.frame / 2)
        for i, node in enumerate(self.sim.nodes):
            colors = [self.color(i, k) for k in config.SENSORS]
            for dot, c in zip(self.dots[i], colors):
                dot.set_color(c)
            if i in self.sim.base.dead:
                self.rings[i].set_edgecolor(DEAD)
                self.halos[i].set_alpha(0)
                self.mark_dead(i)
                continue
            alarm = BAD in colors
            self.rings[i].set_edgecolor(BAD if alarm else OK)
            self.halos[i].set_color(HOT if node.heating else BAD)
            self.halos[i].set_alpha(0.2 + 0.4 * pulse if node.heating or alarm else 0)
            self.links[i].set_color(BAD if alarm else "#1d2a47")
            f = 1 - ((self.frame + i * 3) % 12) / 12     # packet moves node -> base
            x, y = self.pos[i]
            self.packets[i].set_data([x * f], [y * f])
            self.temps[i].set_text(f"{node.temperature:.1f}°")
        bad, dead = sum(self.sim.base.flag.values()), len(self.sim.base.dead)
        self.banner.set_text(f"● {bad} DRIFTING   {dead} DEAD" if bad or dead else "● ALL NOMINAL")
        self.banner.set_color(BAD if bad or dead else OK)

    def update(self, _):
        if not self.paused:
            self.sim.step()
            self.frame += 1
        for kind, lines in self.lines.items():
            for line, glow, data in zip(lines, self.glows[kind], self.sim.history[kind]):
                xs = range(self.sim.env.t - len(data), self.sim.env.t)
                line.set_data(xs, list(data))
                glow.set_data(xs, list(data))
            ax = lines[0].axes
            ax.relim()
            ax.autoscale_view()
        self.update_map()
        log = list(self.sim.base.log)
        for i, text in enumerate(self.log):
            msg = log[i] if i < len(log) else ""
            text.set_text(msg)
            text.set_color(BAD if "drift" in msg or "DEAD" in msg else HOT if "heating" in msg or ">>" in msg else OK)

    def run(self):
        self.anim = FuncAnimation(self.fig, self.update, interval=100, cache_frame_data=False)
        plt.show()
