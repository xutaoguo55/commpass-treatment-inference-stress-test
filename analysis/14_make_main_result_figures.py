#!/usr/bin/env python3
"""Generate publication-ready empirical result figures for the manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GRAY = "#666666"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def label(ax, letter):
    ax.text(-0.17, 1.07, letter, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top")


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


# Figure 2: treatment-definition and time-alignment stress tests.
grace = json.load(open(DERIVED / "grace_period_effect_sensitivity_24m.json"))
asct = json.load(open(DERIVED / "asct_time_alignment_stress_test.json"))
windows = np.array([1, 7, 14, 30, 60, 90])
fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.55), gridspec_kw={"wspace": .58, "width_ratios": [1.15, 1.05, 1.25]})
for endpoint, color, marker, name in [
    ("mortality", BLUE, "o", "Mortality"),
    ("treatment_failure", ORANGE, "s", "Death/second line"),
]:
    y = np.array([grace[str(w)][endpoint]["risk_difference_mean"] for w in windows])
    lo = np.array([grace[str(w)][endpoint]["ci95_low_approx"] for w in windows])
    hi = np.array([grace[str(w)][endpoint]["ci95_high_approx"] for w in windows])
    axes[0].errorbar(windows, y, yerr=[y-lo, hi-y], color=color, marker=marker,
                     lw=1.2, ms=4, capsize=2, label=name)
axes[0].axhline(0, color="black", lw=.7, ls="--")
axes[0].set(xlabel="Regimen-label window (days)", ylabel="24-month risk difference\n(PI+IMiD minus PI+alkylator)")
axes[0].set_xticks(windows)
axes[0].legend(frameon=False, loc="upper right")
label(axes[0], "A")

n_imid = [grace[str(w)]["n_PI_plus_IMiD"] for w in windows]
n_alk = [grace[str(w)]["n_PI_plus_alkylator"] for w in windows]
axes[1].plot(windows, n_imid, color=BLUE, marker="o", label="PI+IMiD")
axes[1].plot(windows, n_alk, color=ORANGE, marker="s", label="PI+alkylator")
axes[1].fill_between(windows, n_alk, n_imid, color="#BBBBBB", alpha=.16)
axes[1].set(xlabel="Regimen-label window (days)", ylabel="Patients classified (n)")
axes[1].set_xticks(windows)
axes[1].legend(frameon=False)
label(axes[1], "B")

asct_rows = [
    ("Future ASCT coded baseline", asct["incorrect_future_ASCT_as_baseline"]["asct_within_365_as_if_baseline"]),
    ("365-day landmark", asct["landmark_365"]["asct_before_landmark"]),
    ("Time-varying ASCT", asct["time_varying_ASCT"]["asct_tv"]),
]
ypos = np.arange(3)[::-1]
hr = np.array([r[1]["hazard_ratio"] for r in asct_rows])
lo = np.array([r[1]["ci95_low"] for r in asct_rows]); hi = np.array([r[1]["ci95_high"] for r in asct_rows])
axes[2].errorbar(hr, ypos, xerr=[hr-lo, hi-hr], fmt="o", color=GREEN, capsize=2)
axes[2].axvline(1, color="black", lw=.7, ls="--")
axes[2].set_yticks(ypos, ["Future ASCT\ncoded baseline", "365-day\nlandmark", "Time-varying\nASCT"])
axes[2].tick_params(axis="y", labelsize=6.5)
axes[2].set(xlabel="Associational mortality\nhazard ratio", xlim=(0.15, 1.05))
axes[2].text(.02, -.32, "Not causal ASCT effects", transform=axes[2].transAxes, fontsize=7, color=GRAY)
label(axes[2], "C")
save(fig, "Figure2_time_alignment_stress_tests")


# Figure 3: negative molecular HTE gate and missing-outcome sensitivity.
hte = json.load(open(DERIVED / "crossfit_molecular_hte_gate_24m.json"))
mnar = json.load(open(DERIVED / "missing_outcome_mnar_sensitivity_day1_24m.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": .42})
offsets = {"mortality": .11, "treatment_failure": -.11}
for endpoint, color, name in [("mortality", BLUE, "Mortality"), ("treatment_failure", ORANGE, "Death/second line")]:
    states = hte[endpoint]["molecular_states"]
    y = np.arange(1, 5) + offsets[endpoint]
    rd = np.array([x["risk_difference"] for x in states])
    lo = np.array([x["ci95_low"] for x in states]); hi = np.array([x["ci95_high"] for x in states])
    axes[0].errorbar(rd, y, xerr=[rd-lo, hi-rd], fmt="o", color=color, capsize=2,
                     label=f"{name} (global P={hte[endpoint]['pc1_to_pc5_global_wald_p']:.3f})")
axes[0].axvline(0, color="black", lw=.7, ls="--")
axes[0].set_yticks(range(1, 5), [f"State {i}" for i in range(1, 5)])
axes[0].invert_yaxis()
axes[0].set(xlabel="24-month risk difference\n(PI+IMiD minus PI+alkylator)", ylabel="Outcome-blind molecular state")
axes[0].text(.16, 1.045, "Blue: mortality (global P=0.937); orange: death/second line (P=0.684)",
             transform=axes[0].transAxes, va="bottom", fontsize=6.5, color=GRAY)
label(axes[0], "A")

for endpoint, color, marker, name in [("mortality", BLUE, "o", "Mortality"), ("treatment_failure", ORANGE, "s", "Death/second line")]:
    equal = [x for x in mnar[endpoint]["mnar_grid"] if x["delta_alkylator"] == x["delta_imid"]]
    axes[1].plot([x["delta_alkylator"] for x in equal], [x["mean_risk_difference"] for x in equal],
                 color=color, marker=marker, label=f"{name}: common delta")
    lo, hi = mnar[endpoint]["full_differential_delta_rd_range"]
    axes[1].fill_between([-2, 2], [lo, lo], [hi, hi], color=color, alpha=.08)
    axes[1].axhline(mnar[endpoint]["mar_aipw_rd_mean"], color=color, ls="--", lw=1)
axes[1].axhline(0, color="black", lw=.7)
axes[1].set(xlabel="Common MNAR log-odds shift (delta)", ylabel="24-month risk difference")
axes[1].text(.03, .97, "Dashed: MAR AIPW\nShading: arm-specific delta range", transform=axes[1].transAxes,
             va="top", fontsize=7, color=GRAY)
axes[1].text(.03, .05, "Blue: mortality\nOrange: death/second line", transform=axes[1].transAxes,
             fontsize=7, color=GRAY)
label(axes[1], "B")
save(fig, "Figure3_hte_and_missingness_stability")


# Figure 4: external prognostic transport, including disease-stage failure.
transport = json.load(open(DERIVED / "gse24080_transport_validation.json"))
stage = json.load(open(DERIVED / "gse57317_stage_transport_validation.json"))
rows = transport["results"]
labels = [f"{x['subset']} — {'OS' if x['outcome']=='os_24m' else 'EFS'}\n({x['events']}/{x['n']} events)" for x in rows]
ypos = np.arange(len(rows))[::-1]
auc = np.array([x["frozen_score_auc"] for x in rows])
alo = np.array([x["frozen_score_auc_ci95"][0] for x in rows]); ahi = np.array([x["frozen_score_auc_ci95"][1] for x in rows])
orv = np.array([x["adjusted_score_odds_ratio_per_sd"] for x in rows])
olo = np.array([x["adjusted_score_or_ci95_hc1"][0] for x in rows]); ohi = np.array([x["adjusted_score_or_ci95_hc1"][1] for x in rows])
colors = [GRAY, GRAY, BLUE, BLUE]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), gridspec_kw={"wspace": .52, "hspace": .78})
for i in range(len(rows)):
    axes[0, 0].errorbar(auc[i], ypos[i], xerr=[[auc[i]-alo[i]], [ahi[i]-auc[i]]], fmt="o", color=colors[i], capsize=2)
    axes[0, 1].errorbar(orv[i], ypos[i], xerr=[[orv[i]-olo[i]], [ohi[i]-orv[i]]], fmt="o", color=colors[i], capsize=2)
axes[0, 0].axvline(.5, color="black", lw=.7, ls="--")
axes[0, 0].set_yticks(ypos, labels)
axes[0, 0].set(xlabel="GSE24080 frozen-score AUC (95% CI)", xlim=(.45, .82))
label(axes[0, 0], "A")
axes[0, 1].axvline(1, color="black", lw=.7, ls="--")
axes[0, 1].set_yticks(ypos, [])
axes[0, 1].set(xlabel="GSE24080 adjusted OR per SD (95% CI)", xlim=(.7, 3.5))
label(axes[0, 1], "B")

c = stage["harrell_c_index"]; clo, chi = stage["harrell_c_index_bootstrap_ci95"]
axes[1, 0].errorbar(c, 0, xerr=[[c-clo], [chi-c]], fmt="o", color=ORANGE, capsize=3)
axes[1, 0].axvline(.5, color="black", lw=.7, ls="--")
axes[1, 0].set_yticks([0], [f"GSE57317 OS\n({stage['deaths']}/{stage['n']} deaths)"])
axes[1, 0].set(xlabel="Harrell C-index (95% bootstrap CI)", xlim=(.3, .7), ylim=(-.6, .6))
axes[1, 0].text(.02, .96, "Previously treated TT6", transform=axes[1, 0].transAxes, va="top", fontsize=7, color=GRAY)
label(axes[1, 0], "C")

hr = stage["cox_hazard_ratio_per_external_score_sd"]; hlo, hhi = stage["cox_hr_robust_ci95"]
axes[1, 1].errorbar(hr, 0, xerr=[[hr-hlo], [hhi-hr]], fmt="o", color=ORANGE, capsize=3)
axes[1, 1].axvline(1, color="black", lw=.7, ls="--")
axes[1, 1].set_yticks([0], [])
axes[1, 1].set(xlabel="GSE57317 OS hazard ratio per SD", xlim=(.4, 1.3), ylim=(-.6, .6))
axes[1, 1].text(.02, .96, "Frozen direction; outcome-blind harmonization", transform=axes[1, 1].transAxes,
                va="top", fontsize=7, color=GRAY)
label(axes[1, 1], "D")
fig.text(.5, .015, "Prognostic transport only. GSE24080 and GSE57317 contain no comparable treatment contrast.",
         ha="center", fontsize=7, color=GRAY)
save(fig, "Figure4_external_prognostic_transport")

print("Created Figure2-Figure4 as vector PDF and 600-dpi PNG files in figures/")
