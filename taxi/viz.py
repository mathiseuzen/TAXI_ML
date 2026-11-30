"""Interactive map of the simulated fleet: demand heatmap by zone, taxis moving on it, sliders for day, hour, demand
and speed, and a choice of policy.  python -m taxi.viz [--split test] [--model PATH] [--selftest]"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, RadioButtons, Slider

from .config import OUT
from .model import NumpyPolicy
from .policies import BASELINES
from .sim import BUSY, IDLE, MOVE, OFF, PICKUP, City, FleetSim

COL = np.array([[0.98, 0.78, 0.10, 1.0], [0.20, 0.85, 0.30, 1.0]])  # yellow cab gold, green cab green
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SHOW = {"both": [0, 1], "yellow": [0], "green": [1]}
DEBOUNCE = 0.4  # s: a dragged slider restarts the day only once the user lets it rest


class App:
    def __init__(self, city, policies):
        self.c, self.policies = city, policies
        self.pol_name, self.show, self.playing = next(iter(policies)), "both", True
        self.pending, self.changed_at, self.sim = False, 0.0, None
        z = city.zones
        self.cx, self.cy = z["cx"], z["cy"]
        off = z["ring_offsets"]
        self.ring_zone = z["ring_zone"].astype(int)
        rings = [z["ring_xy"][off[r]:off[r + 1]] for r in range(len(off) - 1)]
        # fixed colour scale over the split, so the map really darkens at night and brightens with the demand slider
        self.vmax = float(np.percentile(city.D.sum(1), 99.5))

        self.fig = plt.figure(figsize=(15, 9))
        self.ax = self.fig.add_axes([0.01, 0.20, 0.62, 0.74])
        self.ax.set_aspect("equal")
        self.ax.set_xticks([]), self.ax.set_yticks([])
        self.ax.set_facecolor("#20202a")
        self.polys = PolyCollection(rings, cmap="magma", norm=PowerNorm(0.5, 0, self.vmax),
                                    edgecolors="#55556a", linewidths=0.3)
        self.ax.add_collection(self.polys)
        xy = z["ring_xy"]
        self.ax.set_xlim(xy[:, 0].min() - 3000, xy[:, 0].max() + 3000)
        self.ax.set_ylim(xy[:, 1].min() - 3000, xy[:, 1].max() + 3000)
        cb = self.fig.colorbar(self.polys, ax=self.ax, fraction=0.03, pad=0.01)
        cb.set_label("client arrivals per hour in the zone (observed x demand slider)")
        self.dots = self.ax.scatter([], [], s=[], zorder=3)
        self.ax.legend(handles=[
            Line2D([], [], ls="", marker="o", color=COL[0], label="yellow cab, client on board"),
            Line2D([], [], ls="", marker="o", color=COL[1], label="green cab, client on board"),
            Line2D([], [], ls="", marker="o", mfc=COL[0], mec="white", mew=1.2, ms=8, label="driving empty (to client or zone)"),
            Line2D([], [], ls="", marker="o", color=COL[0], alpha=0.35, ms=4, label="idle, waiting"),
        ], loc="upper left", fontsize=8, facecolor="#30303a", labelcolor="white", framealpha=0.8)
        self.title = self.ax.set_title("", fontsize=13)

        f = self.fig
        n = len(city.dates)
        self.s_day = Slider(f.add_axes([0.10, 0.12, 0.45, 0.025]), "day", 0, n - 1, valinit=0, valstep=1)
        self.s_hour = Slider(f.add_axes([0.10, 0.085, 0.45, 0.025]), "hour", 0, 23, valinit=8, valstep=1)
        self.s_dem = Slider(f.add_axes([0.10, 0.05, 0.45, 0.025]), "demand x", 0.25, 3.0, valinit=1.0)
        self.s_speed = Slider(f.add_axes([0.10, 0.015, 0.45, 0.025]), "min / frame", 1, 15, valinit=3, valstep=1)
        self.s_day.on_changed(self._restart_later)
        self.s_hour.on_changed(self._restart_later)
        self.s_dem.on_changed(self._demand)
        self._day_label()

        self.r_pol = RadioButtons(f.add_axes([0.70, 0.62, 0.13, 0.03 + 0.035 * len(policies)]), list(policies))
        self.r_pol.on_clicked(self._policy)
        f.text(0.70, 0.62 + 0.035 + 0.035 * len(policies), "policy", fontsize=10, weight="bold")
        self.r_show = RadioButtons(f.add_axes([0.85, 0.62, 0.10, 0.13]), list(SHOW))
        self.r_show.on_clicked(self._show)
        f.text(0.85, 0.76, "heatmap and taxis", fontsize=10, weight="bold")
        self.b_play = Button(f.add_axes([0.70, 0.53, 0.10, 0.05]), "pause")
        self.b_play.on_clicked(self._toggle)
        self.info = f.text(0.70, 0.48, "", fontsize=10, family="monospace", va="top")
        self.restart()

    # ---- controls
    def _day_label(self):
        d = np.datetime64(self.c.dates[int(self.s_day.val)], "D")
        self.s_day.valtext.set_text(f"{d} {DAYS[d.astype(object).weekday()]}")

    def _restart_later(self, _):
        self._day_label()
        self.pending, self.changed_at = True, time.time()

    def _demand(self, v):
        if self.sim is not None:
            self.sim.demand_scale = v
        self.draw()

    def _policy(self, name):
        self.pol_name = name
        self.restart()

    def _show(self, name):
        self.show = name
        self.draw()

    def _toggle(self, _):
        self.playing = not self.playing
        self.b_play.label.set_text("pause" if self.playing else "play")

    # ---- simulation
    def restart(self):
        self.pending = False
        self.title.set_text("simulating...")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()  # show the message before the (several second) fast-forward
        di, h = int(self.s_day.val), int(self.s_hour.val)
        self.sim = FleetSim(self.c, di, self.policies[self.pol_name], seed=0, demand_scale=self.s_dem.val)
        self.sim.run(h * 60)
        self.jit = np.random.default_rng(1).uniform(-600, 600, (self.sim.n, 2))  # feet, so taxis of a zone spread
        self.draw()

    def frame(self, _=None):
        if self.pending and time.time() - self.changed_at > DEBOUNCE:
            self.restart()
        elif self.playing and self.sim.t < 24 * 60:
            for _ in range(int(self.s_speed.val)):
                self.sim.step()
            self.s_hour.eventson = False  # follow the clock without restarting
            self.s_hour.set_val(min(self.sim.hour, 23) if self.sim.t < 1440 else 23)
            self.s_hour.eventson = True
            self.draw()
        return ()

    # ---- drawing
    def draw(self):
        s, c, types = self.sim, self.c, SHOW[self.show]
        h = min(max(s.t, 0) // 60, 23)
        dem = c.D[s.di][types, h].sum(0) * s.demand_scale
        self.polys.set_array(dem[self.ring_zone])

        fz, tz = s.seg[:, 0].astype(int), s.seg[:, 1].astype(int)
        span = s.seg[:, 3] - s.seg[:, 2]
        frac = np.where(span > 0, np.clip((s.t - s.seg[:, 2]) / np.where(span > 0, span, 1), 0, 1), 1)
        x = self.cx[fz] + (self.cx[tz] - self.cx[fz]) * frac + self.jit[:, 0]
        y = self.cy[fz] + (self.cy[tz] - self.cy[fz]) * frac + self.jit[:, 1]
        st = s.state
        vis = (st != OFF) & np.isin(s.type, types)
        empty = (st == PICKUP) | (st == MOVE)
        face = COL[s.type].copy()
        face[st == IDLE, 3] = 0.35
        edge = np.where(empty[:, None], [[1, 1, 1, 1]], face)
        size = np.select([st == BUSY, empty, st == IDLE], [9, 16, 4], 0)
        self.dots.set_offsets(np.c_[x, y][vis])
        self.dots.set_facecolors(face[vis])
        self.dots.set_edgecolors(edge[vis])
        self.dots.set_linewidths(np.where(empty, 0.9, 0)[vis])
        self.dots.set_sizes(size[vis])

        t = max(s.t, 0)
        end = "  (end of day)" if s.t >= 1440 else ""
        self.title.set_text(f"NYC taxi fleet, {s.date:%a %d %b %Y} {t // 60:02d}:{t % 60:02d}, policy {self.pol_name}{end}")
        on = st != OFF
        sm = s.res.summary()
        lines = [f"date       {s.date:%Y-%m-%d %A}", f"time       {t // 60:02d}:{t % 60:02d}",
                 f"policy     {self.pol_name}", "",
                 f"on duty    {(on & (s.type == 0)).sum():5d} yellow", f"           {(on & (s.type == 1)).sum():5d} green",
                 f"idle       {(st == IDLE).sum():5d}", f"busy       {(st == BUSY).sum():5d}",
                 f"empty drive{empty.sum():6d}", f"waiting    {s.q_zone.size:5d} clients", "",
                 "cumulative since 00:00 (incl. fast-forward)",
                 f"empty share  {sm['empty_share']:6.1%}", f"served share {sm['served_share']:6.1%}",
                 f"mean wait    {sm['wait_min']:5.1f} min"]
        self.info.set_text("\n".join(lines))
        self.fig.canvas.draw_idle()


def load_policies(model):
    from .config import ROOT
    from .es import ESPolicy
    from .flow import flow
    b3es = ROOT / "models" / "b3_es.npz"  # the final policy (chosen on validation), shown first
    pol = {"B3 ES": ESPolicy(b3es)} if b3es.exists() else {}
    pol.update(BASELINES, **{"B3 flow": flow})
    path = Path(model) if model else next((p for p in (OUT / "dqn_best.npz", ROOT / "models" / "dqn_v1.npz") if p.exists()),
                                          OUT / "dqn_best.npz")
    if path.exists():
        pol["DQN"] = NumpyPolicy(path)
    elif model:
        sys.exit(f"model file not found: {path}")
    return pol


def selftest(city, policies):
    plt.switch_backend("Agg")
    app = App(city, policies)
    app.s_day.set_val(min(3, len(city.dates) - 1))
    app.s_hour.set_val(17)
    app.changed_at = 0  # skip the debounce
    app.frame()
    assert app.sim.t == 17 * 60, app.sim.t
    app.s_dem.set_val(2.0)
    assert app.sim.demand_scale == 2.0
    app.r_pol.set_active(len(policies) - 1)  # last policy: DQN when a model exists
    for _ in range(10):
        app.frame()
    assert app.sim.t == 17 * 60 + 30 and app.s_hour.val == 17
    assert len(app.dots.get_offsets()) > 100
    assert "torch" not in sys.modules
    OUT.mkdir(parents=True, exist_ok=True)
    app.fig.savefig(OUT / "viz_selftest.png", dpi=90)
    print(f"selftest ok: {len(app.dots.get_offsets())} taxis drawn, policy {app.pol_name}, saved {OUT / 'viz_selftest.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model", help="exported DQN weights (.npz); default outputs/dqn_best.npz, else models/dqn_v1.npz")
    ap.add_argument("--selftest", action="store_true", help="headless check, saves outputs/viz_selftest.png")
    a = ap.parse_args()
    policies = load_policies(a.model)
    print(f"loading the {a.split} split (about 30 s)...")
    city = City(a.split)
    if a.selftest:
        return selftest(city, policies)
    app = App(city, policies)
    app.anim = FuncAnimation(app.fig, app.frame, interval=60, cache_frame_data=False)  # kept alive by the reference
    plt.show()


if __name__ == "__main__":
    main()
