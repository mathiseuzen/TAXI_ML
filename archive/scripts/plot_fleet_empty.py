"""Charts of the empty-time fleet: how it learns, when it moves, and where it sends the taxis.

Usage: python scripts/plot_fleet_empty.py   (after scripts/run_fleet_empty.py)
Writes reports/figures/fleet_empty_learning.png, fleet_empty_when.png and fleet_empty_where.png.
Decisions come from the greedy policies run on the 2025-2026 parameters (base fleet size), so random actions do not
blur the rule. A "move" is a decision to drive empty to another zone; a "stay" is a decision to wait where the taxi is.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import simulator as sim  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
LOOKUP = ROOT / "data" / "raw" / "taxi_zone_lookup.csv"
SPLIT, SIZE = "test", 1.5
EMPTY, INCOME = "Live, empty time", "Live, income"
COLOR = {EMPTY: "#009E73", INCOME: "#0072B2", "B2 stay put": "#E69F00", "Local greedy (sees the crowd)": "#7f7f7f",
         "Policy learned for one taxi": "#D55E00"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CROWD = ["empty", "a few", "busy", "crowded"]  # other idle taxis / clients per hour: <0.15, <0.5, <1.5, above


def clean(ax, axis="y"):
    ax.grid(axis=axis, color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def rate(stat, axis):
    """Share of decisions that are moves, summing `stat` (..., stay/move) over the axes given."""
    s = stat.sum(axis=axis)
    return s[..., 1] / np.maximum(s.sum(axis=-1), 1)


def learning(summary, train) -> None:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    s = summary[(summary["size"] == SIZE) & (summary["split"] == "train")].set_index("policy")
    for ax, col, title in ((a1, "empty_share", "Share of the time without a client (lower is better)"),
                           (a2, "served_share", "Share of the observed pickups served (higher is better)")):
        for obj, name in (("busy_time", EMPTY), ("income", INCOME)):
            d = train[train["objective"] == obj]
            ax.plot(d["episode"], d[col], color=COLOR[name], linewidth=2.4, label=name)
        for name in ("B2 stay put", "Local greedy (sees the crowd)"):
            ax.axhline(s.loc[name, col], color=COLOR[name], linestyle="--", linewidth=1.4, label=f"{name} (no learning)")
        ax.set_xlabel("Training episode (one simulated week each)")
        ax.set_title(title, fontsize=10.5)
        clean(ax)
    a1.set_ylabel("2022-2024 parameters, fleet of 3,480 taxis")
    a1.legend(frameon=False, fontsize=8.5)

    t = summary[(summary["size"] == SIZE) & (summary["split"] == SPLIT)].set_index("policy")
    names = ["B2 stay put", "Local greedy (sees the crowd)", "Policy learned for one taxi", f"{INCOME} (greedy)",
             f"{EMPTY} (greedy)", f"{EMPTY} (5 % random)"]
    y = np.arange(len(names))[::-1]
    drive = t.loc[names, "drive_share"].to_numpy()
    wait = t.loc[names, "empty_share"].to_numpy() - drive
    cols = [COLOR.get(n, COLOR.get(n.rsplit(" (", 1)[0])) for n in names]
    a3.barh(y, drive, color=cols, height=0.62)
    a3.barh(y, wait, left=drive, color=cols, alpha=0.45, height=0.62)
    for yi, n, d, w in zip(y, names, drive, wait):
        a3.text(d + w + 0.005, yi, f"{d + w:.3f}   served {t.loc[n, 'served_share']:.0%}", va="center", fontsize=8.5)
    a3.set_yticks(y, [n.replace(" (sees the crowd)", "") for n in names], fontsize=9)
    a3.set_xlim(0, 1.0)
    a3.set_xlabel("Share of the time without a client, 2025-2026")
    a3.set_title("Test period: solid = driving empty, light = waiting", fontsize=10.5)
    clean(a3, "x")
    fig.suptitle("Learning to cut empty time: a fleet of 3,480 taxis, one shared policy "
                 "(random actions fall from 30 % to 5 % during training)")
    fig.tight_layout()
    fig.savefig(FIGS / "fleet_empty_learning.png", dpi=150)


def when(stats, env) -> None:
    st = {n: stats[f"stat|{n} (greedy)|{SPLIT}"] for n in (EMPTY, INCOME)}
    heat = {n: rate(st[n], (2, 3)) for n in st}
    top = max(np.nanmax(h) for h in heat.values())
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], width_ratios=[1, 1, 0.9], hspace=0.38, wspace=0.28)
    axes = []
    for j, n in enumerate((EMPTY, INCOME)):
        ax = fig.add_subplot(gs[0, j])
        axes.append(ax)
        im = ax.imshow(heat[n], aspect="auto", cmap="Blues", vmin=0, vmax=top)
        ax.set_yticks(range(7), DAYS)
        ax.set_xticks(range(0, 24, 2))
        ax.set_title(f"{n}: share of idle taxis that move", fontsize=10.5)
        ax.set_xlabel("Hour of day")
    cb = fig.colorbar(im, cax=fig.add_axes([0.70, 0.56, 0.012, 0.3]))
    cb.set_label("share of decisions that are a move")

    ax = fig.add_subplot(gs[1, 0])  # demand by hour, same x as the heatmaps
    ax.bar(range(24), env.R.sum(axis=2).mean(axis=0), color="#bbbbbb")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Observed pickups per hour, 2025-2026")
    ax.set_title("Demand: when the clients are", fontsize=10.5)
    clean(ax)
    ax = fig.add_subplot(gs[1, 1])
    for n in (EMPTY, INCOME):
        ax.plot(range(24), rate(st[n], (0, 2, 3)), color=COLOR[n], linewidth=2.4, label=n)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of idle decisions that are a move")
    ax.set_ylim(bottom=0)
    ax.set_title("When the taxis move", fontsize=10.5)
    ax.legend(frameon=False)
    clean(ax)

    ax = fig.add_subplot(gs[1, 2])  # stay or move, by how busy the zone is and how crowded
    order = np.argsort(-env.R.sum(axis=(0, 1)))
    groups = {"20 busiest zones": order[:20], "next 60": order[20:80], "other zones": order[80:]}
    width = 0.26
    for g, ((label, zs), color) in enumerate(zip(groups.items(), ["#003d2e", "#009E73", "#8fd6c2"])):
        part = st[EMPTY][:, :, zs].sum(axis=(0, 1, 2))  # (crowd, stay/move)
        n_dec = part.sum(axis=1)
        r = np.where(n_dec >= 300, part[:, 1] / np.maximum(n_dec, 1), np.nan)  # bins with few decisions are left out
        ax.bar(np.arange(4) + (g - 1) * width, r, width, color=color, label=label)
    ax.set_xticks(range(4), CROWD)
    ax.set_xlabel("Idle taxis already in the zone (relative to its clients per hour)")
    ax.set_ylabel("Share of idle decisions that are a move")
    ax.set_title("Stay or move: busy zone, crowd (empty-time policy)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    clean(ax)
    fig.suptitle("When does the fleet move? 2025-2026 parameters, fleet of 3,480 taxis, greedy policies")
    fig.savefig(FIGS / "fleet_empty_when.png", dpi=150, bbox_inches="tight")


def where(stats, env) -> None:
    names = pd.read_csv(LOOKUP).set_index("LocationID")
    ns = int(stats["n_seeds"])
    st = stats[f"stat|{EMPTY} (greedy)|{SPLIT}"]
    flows = stats[f"flows|{EMPTY} (greedy)|{SPLIT}"] / ns  # moves per simulated week, from zone (row) to zone (column)
    np.fill_diagonal(flows, 0)
    pmf = np.diff(env.P_cdf, axis=3, prepend=0)
    pickups = env.R.sum(axis=(0, 1))
    deficit = pickups - np.einsum("whz,whzk->k", env.R, pmf)  # clients that start in the zone minus trips that end there
    net_in = flows.sum(axis=0) - flows.sum(axis=1)  # empty taxis that arrive minus those that leave
    label = [names.loc[z, "Zone"] for z in env.zones]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1.15, 0.9, 1.1]})

    ok = (np.abs(deficit) + np.abs(net_in)) > 0
    a1.scatter(deficit[ok], net_in[ok], s=22, color=COLOR[EMPTY], alpha=0.75, linewidths=0)
    r = np.corrcoef(deficit[ok], net_in[ok])[0, 1]
    for i in np.argsort(-(np.abs(deficit) + np.abs(net_in)))[:9]:
        a1.annotate(label[i], (deficit[i], net_in[i]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    a1.axhline(0, color="#999999", linewidth=0.8)
    a1.axvline(0, color="#999999", linewidth=0.8)
    a1.set_xlabel("Clients starting in the zone minus trips ending there, per week\n<- taxis pile up   |   taxis are missing ->")
    a1.set_ylabel("Empty taxis arriving minus leaving, per week")
    a1.set_title(f"Does the fleet go where taxis are missing? (correlation {r:.2f})", fontsize=10.5)
    clean(a1, "both")

    bor = names.loc[env.zones, "Borough"].to_numpy()
    kept = [b for b in ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"] if (bor == b).any()]
    m = np.array([[flows[np.ix_(bor == a, bor == b)].sum() for b in kept] for a in kept])
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    a2.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(kept)):
        for j in range(len(kept)):
            a2.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.55 else "black")
    a2.set_xticks(range(len(kept)), kept, rotation=35, ha="right")
    a2.set_yticks(range(len(kept)), [f"{k} ({int(m[i].sum()):,}/wk)" for i, k in enumerate(kept)], fontsize=9)
    a2.set_xlabel("Taxi goes to")
    a2.set_ylabel("Taxi leaves from (empty moves per week)")
    a2.set_title("Where the moves go (share of each borough's departures)", fontsize=10.5)

    dec = st.sum(axis=(0, 1, 3))  # (zone, stay/move)
    n_dec = dec.sum(axis=1)
    big = n_dec >= 200
    a3.scatter(pickups[big], dec[big, 1] / n_dec[big], s=np.sqrt(n_dec[big]) * 1.6, color=COLOR[EMPTY], alpha=0.6,
               linewidths=0)
    for i in np.argsort(-pickups)[:8]:
        a3.annotate(label[i], (pickups[i], dec[i, 1] / max(n_dec[i], 1)), fontsize=8, xytext=(4, 3),
                    textcoords="offset points")
    a3.set_xscale("log")
    a3.set_xlabel("Pickups per week in the zone (log scale)")
    a3.set_ylabel("Share of idle decisions in the zone that are a move")
    a3.set_title("Where it stays (dot size = number of decisions)", fontsize=10.5)
    clean(a3, "both")
    fig.suptitle("Where does the fleet send its taxis? Empty-time policy, 2025-2026 parameters, 3,480 taxis")
    fig.tight_layout()
    fig.savefig(FIGS / "fleet_empty_where.png", dpi=150)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(REPORTS / "fleet_empty_summary.csv")
    train = pd.read_csv(REPORTS / "fleet_empty_training.csv")
    stats = np.load(ROOT / "data" / "processed" / "fleet_empty_stats.npz")
    env = sim.Env(SPLIT)
    learning(summary, train)
    when(stats, env)
    where(stats, env)
    print(f"Written to {FIGS}")
