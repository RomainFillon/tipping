#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
REPLICATION HEADER
  PRODUCES   fig_ceiling_map.pdf, fig_ceiling_map.png
  FEEDS      Figure fig:ceilmap (Section 4.2, "When to stop: the planner's ceiling near a fold")
  INPUTS     02_output/planner/fixed_ceiling.json, written by 02_solvers/fixed_ceiling.py;
             02_output/computed.json (the values of the four FIGURE_MACROS); imports
             fixed_ceiling.analyse
  SEED       none (deterministic)
  RUNTIME    under 10 s
  IMPLEMENTS no equation: it draws the best fixed ceiling fixed_ceiling.py computed, as a date

fig_ceiling_map.py -- the optimal stopping date against the cost of abatement, one curve per starting
distance from the boundary.

For each (g, eta*_now) of the sweep outside the noise layer, fixed_ceiling.analyse gives the best fixed
ceiling eps_bar*, and the optimal stopping date is
    t* = (eps_now - eps_bar*) M*/E_0      (years from today; M*/E_0 = years_per_eps of the run).
The classification is fixed_ceiling.py's: "today" (eps_bar* = eps_now) is drawn at zero; "exhaustion"
(a stop within YEARS_GAP years of t_c, or never) is drawn ON the line t_c; an interior ceiling at its t*.
The six points of g of each row are joined by straight segments, without smoothing. The row
eta*_now = 1.25 is omitted.

Inside the noise layer (eta*_now <= 1) the choice on the sweep is binary, stop today or never, and the
bottom strip draws it: stop today for g below g_switch (ceilGSwitchEtaOne, at eta*_now = 1), never
above.

NOTHING IS RECOMPUTED HERE. t_c and g_switch are the macro values read from computed.json, never typed in.
The script checks that t_c agrees with eps_now * years_per_eps to the rounding of the macro, and that on
the row F the distance t_c - t* lies between ceilYearsBeforeTcFLo and ceilYearsBeforeTcFHi once rounded
to the year, as those macros are; it stops otherwise.


Usage:  python 01_code/03_figures/fig_ceiling_map.py    (writes into the current directory)
"""
# The macros whose values this figure prints or draws. make_tables_values.py
# reads this tuple (as text, without running the script) and refuses to drop any of them
# from values.tex: a number on a figure must stay traceable to a macro.
FIGURE_MACROS = (
    "ceilGSwitchEtaOne",
    "tcAMOCmedBudget",
    "ceilYearsBeforeTcFLo",
    "ceilYearsBeforeTcFHi",
)

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "02_solvers"))
import fixed_ceiling as fc  # noqa: E402

DATA = CODE.parent / "02_output" / "planner" / "fixed_ceiling.json"
COMPUTED = CODE.parent / "02_output" / "computed.json"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# Blues from light (eta*_now = 1.5) to dark (F), and the two colours of the strip.
COLS = {1.5: "#9ec5f4", 2.0: "#6da7ec", 3.0: "#2a78d6", "F": "#1c4d8a"}
C_TODAY, C_NEVER, C_BAND, C_TEXT = "#1c4d8a", "#7a5a1e", "#f3e4c8", "0.3"
G_ARROW = 0.08

for p, who in ((DATA, "02_solvers/fixed_ceiling.py"), (COMPUTED, "04_tables_values/collect_computed.py")):
    if not p.exists():
        raise SystemExit("[ERROR] fig_ceiling_map.py: %s is missing; run %s first" % (p, who))
D = json.loads(DATA.read_text(encoding="utf-8"))
C = json.loads(COMPUTED.read_text(encoding="utf-8"))
MAC = {}
for k in FIGURE_MACROS:
    if k not in C:
        raise SystemExit("[ERROR] fig_ceiling_map.py: macro %s is not in computed.json" % k)
    MAC[k] = C[k]["value"]
TC = float(MAC["tcAMOCmedBudget"])
GSW = float(MAC["ceilGSwitchEtaOne"])
LO, HI = float(MAC["ceilYearsBeforeTcFLo"]), float(MAC["ceilYearsBeforeTcFHi"])

Y, GAP, E_NOW, F = D["years_per_eps"], D["YEARS_GAP"], D["eps_now"], D["F"]
GS = D["GS"]
R = {c["eta"]: dict(ebar=np.array(c["ebar"]), U1=np.array(c["U1"]), U2=np.array(c["U2"]), never=c["never"])
     for c in D["cases"]}
ROWS = [1.5, 2.0, 3.0, F]
for eta in ROWS:
    if eta not in D["ETAS_OUT"]:
        raise SystemExit("[ERROR] fig_ceiling_map.py: row eta*_now = %g is not in the sweep" % eta)

# t_c of the macro against the run's eps_now * M*/E_0: equal to the rounding of the macro
if abs(E_NOW * Y - TC) > 0.5:
    raise SystemExit("[ERROR] fig_ceiling_map.py: eps_now M*/E_0 = %.4g years, tcAMOCmedBudget = %s"
                     % (E_NOW * Y, MAC["tcAMOCmedBudget"]))
# g_switch of the macro against the switch fixed_ceiling.py saved
if fc.fmt_sig(D["g_switch"]["1"]) != MAC["ceilGSwitchEtaOne"]:
    raise SystemExit("[ERROR] fig_ceiling_map.py: g_switch %.4g against ceilGSwitchEtaOne = %s"
                     % (D["g_switch"]["1"], MAC["ceilGSwitchEtaOne"]))


def point(eta, g):
    """(category, t* drawn, t* computed, t_c - t* computed) for one case of the sweep."""
    a = fc.analyse(R[eta], g)
    t_star = (E_NOW - a["e_star"]) * Y
    if a["at_now"]:
        return "today", 0.0, t_star, a["e_star"] * Y
    if a["e_star"] * Y > GAP:
        return "interior", t_star, t_star, a["e_star"] * Y
    return "exhaustion", TC, t_star, a["e_star"] * Y


PTS = {eta: [point(eta, g) for g in GS] for eta in ROWS}

# on the row F: t_c - t* between the two macros, once rounded to the year as they are
gaps_F = [p[3] for p in PTS[F]]
if not all(p[0] == "interior" for p in PTS[F]):
    raise SystemExit("[ERROR] fig_ceiling_map.py: a ceiling on the row F is not interior: %s"
                     % [p[0] for p in PTS[F]])
if not (LO - 0.5 <= min(gaps_F) and max(gaps_F) < HI + 0.5
        and round(min(gaps_F)) == LO and round(max(gaps_F)) == HI):
    raise SystemExit("[ERROR] fig_ceiling_map.py: on the row F, t_c - t* runs from %.3g to %.3g years; "
                     "ceilYearsBeforeTcFLo = %s, ceilYearsBeforeTcFHi = %s"
                     % (min(gaps_F), max(gaps_F), MAC["ceilYearsBeforeTcFLo"], MAC["ceilYearsBeforeTcFHi"]))

fig, ax = plt.subplots(figsize=(5.8, 4.0))
YMIN, YMAX = -8.0, TC + 15.0

# the feasibility bound
ax.axhline(TC, color="k", lw=1.0)
ax.text(0.0105, TC + 2.5, "date of exhaustion $t_c$: the feasibility bound", fontsize=8, va="bottom")

# one curve per starting distance, the six points of g joined by segments; a point where the best
# ceiling is exhaustion sits on t_c as a filled disc, and the segment leading to it is dashed
starts = []
for eta in ROWS:
    col = COLS["F" if eta == F else eta]
    ys = [p[1] for p in PTS[eta]]
    exh = [p[0] == "exhaustion" for p in PTS[eta]]
    for k in range(len(GS) - 1):
        ax.plot(GS[k:k + 2], ys[k:k + 2], color=col, lw=1.6, zorder=3,
                ls=(0, (3, 2)) if exh[k + 1] else "-", solid_capstyle="round")
    for k in range(len(GS)):
        if exh[k]:
            ax.plot(GS[k], ys[k], "o", color=col, ms=4.5, zorder=4, clip_on=False)
    lbl = r"$\eta^*_{\mathrm{now}}=F$" if eta == F else r"$\eta^*_{\mathrm{now}}=%g$" % eta
    starts.append([ys[0], lbl, col])
# labels at the left end of each curve, g = 0.01, right-aligned, in the vertical order of the curves there;
# the left axis is set outward to leave them room
starts.sort()
MIN_SEP = 7.0
for k in range(1, len(starts)):
    starts[k][0] = max(starts[k][0], starts[k - 1][0] + MIN_SEP)
for y, lbl, col in starts:
    ax.annotate(lbl, (0.01, y), xytext=(-3, 0), textcoords="offset points", ha="right", va="center",
                fontsize=8, color=col, annotation_clip=False)
ax.spines["left"].set_position(("outward", 46))

# inside the noise layer: the binary choice, on the strip below zero
ax.axhspan(YMIN, 0, color=C_BAND, lw=0, zorder=0)
ax.plot([0.01, GSW], [0, 0], color=C_TODAY, lw=3, solid_capstyle="butt", zorder=4)
ax.plot([GSW, 0.5], [0, 0], color=C_NEVER, lw=3, solid_capstyle="butt", zorder=4)
ax.plot([GSW, GSW], [-2, 3], color="0.2", lw=1, zorder=5)
ax.text(GSW * 1.04, -5, r"$g_{\mathrm{switch}}$", fontsize=7.5, va="center", color=C_TEXT)
ax.text(0.011, 2.5, "stop today", fontsize=8, color=C_TODAY, va="bottom")
ax.text(0.5, 2.5, "never stop (run the budget out)", fontsize=8, color=C_NEVER, va="bottom", ha="right")
ax.text(0.011, -5, r"inside the noise layer ($\eta^*_{\mathrm{now}} \leq 1$): no date to choose",
        fontsize=6.5, va="center", color=C_TEXT)

# years gained at g = 0.08 on the row eta*_now = 2: the segment between the two sweep points around it
lg = np.log(GS)
y2 = float(np.interp(np.log(G_ARROW), lg, [p[1] for p in PTS[2.0]]))
ax.annotate("", xy=(G_ARROW, TC), xytext=(G_ARROW, y2),
            arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.8, shrinkA=0, shrinkB=0))
# the label sits to the right of the arrow, in the gap between the rows 2 and 3
y3 = float(np.interp(np.log(G_ARROW), lg, [p[1] for p in PTS[3.0]]))
ax.text(G_ARROW * 1.025, 0.5 * (y2 + y3) + 9, "years gained by stopping\nat the optimum\nrather than at exhaustion",
        fontsize=6, color=C_TEXT, va="center", linespacing=1.05)

ax.set_xscale("log")
ax.set_xlim(0.01, 0.5)
ax.set_ylim(YMIN, YMAX)
ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel(r"Abatement cost as a share of the loss, $g$")
ax.set_ylabel("Optimal stopping date (years from today)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()

fig.savefig("fig_ceiling_map.pdf", metadata={"CreationDate": None})
fig.savefig("fig_ceiling_map.png", dpi=200)
for eta in ROWS:
    print("eta*_now = %-6.4g " % eta + "  ".join("g=%g %s t*=%.1f" % (g, p[0], p[2]) for g, p in zip(GS, PTS[eta])))
print("fig_ceiling_map: t_c = %s (tcAMOCmedBudget), g_switch = %s (ceilGSwitchEtaOne); row F: t_c - t* from "
      "%.2f to %.2f years (ceilYearsBeforeTcFLo/Hi = %s/%s); arrow at g = %g from t* = %.1f"
      % (MAC["tcAMOCmedBudget"], MAC["ceilGSwitchEtaOne"], min(gaps_F), max(gaps_F),
         MAC["ceilYearsBeforeTcFLo"], MAC["ceilYearsBeforeTcFHi"], G_ARROW, y2))
