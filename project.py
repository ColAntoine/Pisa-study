"""
PISA 2022 - What explains students' success in mathematics?

Part 1 (naive analysis): time spent on math
    - time in math class
    - time on math homework
    - personal study time (study sessions before/after school, extra lessons)
    -> is there a link with the math score?

Part 2: psychological factors
    - anxiety, self-efficacy, perseverance, growth mindset, curiosity...
    -> which ones go with better scores, and do they explain more than time?

Run:  .venv/bin/python project.py
Outputs go to results/part1_time and results/part2_psychology.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data/CY08MSP_STU_QQQ.SAS7BDAT"     # PISA 2022 - student questionnaire
FORMAT_PATH = HERE / "data/CY08MSP_STU_QQQ.FORMAT.SAS"  # value labels (country names, ...)
# The SAS file is 4 GB: the first run extracts only our columns into a small CSV,
# then every following run reads that CSV with pd.read_csv (much faster).
CACHE_PATH = HERE / "data/pisa2022_subset.csv"
OUT_PART1 = HERE / "results/part1_time"
OUT_PART2 = HERE / "results/part2_psychology"

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

# PISA gives 10 "plausible values" of each student's math score.
SCORE_COLUMNS = [f"PV{i}MATH" for i in range(1, 11)]

# PISA only gives the NUMBER of math class periods per week, not their length.
# Assumption: one class period = 45 minutes. Change it here if needed.
PERIOD_MINUTES = 45
MAX_PERIODS_PER_WEEK = 15      # above this the answer is unrealistic
SCHOOL_DAYS_PER_WEEK = 5

# ST296Q01JA: math homework time per day -> middle of each range, in hours
HOMEWORK_HOURS_PER_DAY = {1: 0.25, 2: 0.75, 3: 1.5, 4: 2.5, 5: 3.5, 6: 4.5}
HOMEWORK_LABELS = {1: "≤30 min", 2: "30m–1h", 3: "1–2h", 4: "2–3h", 5: "3–4h", 6: ">4h"}

# ST297: kinds of additional math instruction (1 = the student ticked it)
EXTRA_LESSON_COLUMNS = ["ST297Q01JA", "ST297Q03JA", "ST297Q05JA", "ST297Q06JA", "ST297Q07JA"]
NO_EXTRA_LESSON_COLUMN = "ST297Q09JA"   # "I do not participate in additional math instruction"

# Part 1 - time variables (name -> readable label)
TIME_VARIABLES = {
    "class_hours": "Math class (h/week)",
    "homework_hours": "Math homework (h/week)",
    "study_sessions": "Personal study sessions / week",
    "extra_lessons": "Takes extra math lessons",
}

# Part 2 - psychological indices built by PISA (WLE scales, mean 0 / sd 1 in OECD)
PSYCH_VARIABLES = {
    "ANXMAT": "Math anxiety",
    "MATHEFF": "Math self-efficacy",
    "MATHPERS": "Effort & persistence in math",
    "PERSEVAGR": "Perseverance",
    "GROSAGR": "Growth mindset",
    "CURIOAGR": "Curiosity",
    "STRESAGR": "Stress resistance",
    "EMOCOAGR": "Emotional control",
    "BELONG": "Sense of belonging at school",
    "BULLIED": "Being bullied",
    "FEELSAFE": "Feeling safe",
    "FAMSUP": "Family support",
    "LIFESAT": "Life satisfaction",
    "PSYCHSYM": "Psychosomatic symptoms",
}
# A variable missing for more than this share of students is left out of part 2
# (some scales come from optional questionnaires that few countries used).
MAX_MISSING_SHARE = 0.5

# Control variables: socio-economic status and gender
CONTROL_VARIABLES = {"ESCS": "Socio-economic status", "girl": "Is a girl"}

COLUMNS = (["CNT", "W_FSTUWT", "ST004D01T", "ESCS",
            "ST059Q01TA", "ST296Q01JA", "STUDYHMW", NO_EXTRA_LESSON_COLUMN]
           + EXTRA_LESSON_COLUMNS + list(PSYCH_VARIABLES) + SCORE_COLUMNS)

# ---------------------------------------------------------------------------
# Chart style (one palette for every chart)
# ---------------------------------------------------------------------------

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e0"
AXIS = "#c3c2b7"
TREND = "#a3a29b"
BLUE = "#2a78d6"      # main series / positive link
ORANGE = "#eb6834"    # highlighted country
RED = "#e34948"       # negative link
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", [RED, NEUTRAL, BLUE])
HIGHLIGHT = "FRA"


def style_axes(ax):
    """Recessive grid and axes, like in every chart of the project."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def new_figure(rows, cols, figsize):
    fig, axes = plt.subplots(rows, cols, figsize=figsize, dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.flat:
        style_axes(ax)
    return fig, axes


def finish_figure(fig, title, subtitle, path):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.925, subtitle, fontsize=10, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path)
    plt.close(fig)
    print(f"  chart saved: {path.relative_to(HERE)}")


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

def load_data(columns=COLUMNS):
    """Load the PISA columns we need (from the CSV cache when it exists)."""
    columns = list(dict.fromkeys(columns))      # remove duplicates, keep order
    cached_columns = []
    if CACHE_PATH.exists():
        cached_columns = list(pd.read_csv(CACHE_PATH, nrows=0).columns)
        if set(columns) <= set(cached_columns):
            print(f"Reading {CACHE_PATH.name} ...")
            return pd.read_csv(CACHE_PATH, usecols=columns)
    # New columns asked: re-extract everything (old + new) from the SAS file
    to_extract = list(dict.fromkeys(cached_columns + columns))
    print("Reading the 4 GB SAS file (only when new columns are needed, a few minutes) ...")
    df, _ = pyreadstat.read_sas7bdat(DATA_PATH, usecols=to_extract)
    df.to_csv(CACHE_PATH, index=False)
    print(f"Cache saved to {CACHE_PATH.name}")
    return df[columns]


def load_country_names():
    """Read the country code -> country name table from the SAS format file."""
    with open(FORMAT_PATH, encoding="latin-1") as f:
        text = f.read()
    block = re.search(r"value \$ CNTF(.*?);", text, re.S).group(1)
    return dict(re.findall(r"'(\w{3})'\s*=\s*\"([^\"]+)\"", block))


def prepare(df):
    """Build the analysis variables from the raw PISA answers."""
    # One math score per student: mean of the 10 plausible values
    df["math_score"] = df[SCORE_COLUMNS].mean(axis=1)

    # Class time (hours/week)
    periods = df["ST059Q01TA"].where(df["ST059Q01TA"] <= MAX_PERIODS_PER_WEEK)
    df["class_periods"] = periods
    df["class_hours"] = periods * PERIOD_MINUTES / 60

    # Homework time (hours/week)
    df["homework_hours"] = df["ST296Q01JA"].map(HOMEWORK_HOURS_PER_DAY) * SCHOOL_DAYS_PER_WEEK

    # Personal time: study sessions before/after school (0 to 10+ per week)
    df["study_sessions"] = df["STUDYHMW"].where(df["STUDYHMW"] <= 10)

    # Extra math lessons (tutoring, online, group study...): PISA only asks yes/no
    df["extra_lessons"] = 1 - df[NO_EXTRA_LESSON_COLUMN]
    df["nb_extra_lesson_kinds"] = df[EXTRA_LESSON_COLUMNS].sum(axis=1, min_count=1)

    df["total_hours"] = df["class_hours"] + df["homework_hours"]
    df["girl"] = (df["ST004D01T"] == 1).astype(float).where(df["ST004D01T"].isin([1, 2]))

    # Score compared to the student's own country average.
    # This removes the differences BETWEEN countries (wealth, school system...)
    # so we compare students with other students of the same country.
    df["score_vs_country"] = df["math_score"] - df.groupby("CNT")["math_score"].transform("mean")
    return df


def missing_report(df, columns):
    """Share of missing values per column (same idea as in test.py)."""
    missing_values_per_column = []
    for column in columns:
        missing_values_per_column.append((column, df[column].isnull().mean()))
    return pd.DataFrame(missing_values_per_column, columns=["variable", "missing_share"])


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------

def weighted_mean_by_country(df, column):
    """Average of `column` per country, weighted by the PISA student weight."""
    valid = df[df[column].notna()]
    weighted_sum = (valid[column] * valid["W_FSTUWT"]).groupby(valid["CNT"]).sum()
    return weighted_sum / valid.groupby("CNT")["W_FSTUWT"].sum()


def within_country_correlations(df, columns, target="math_score"):
    """Correlation of each column with the score, computed separately in each country.

    Returns one row per country, one column per variable.
    """
    return df.groupby("CNT")[columns + [target]].apply(
        lambda country: country[columns].corrwith(country[target])
    )


def summarize_correlations(per_country, labels):
    """Median correlation across countries + share of countries where it is positive."""
    summary = pd.DataFrame({
        "label": [labels[c] for c in per_country.columns],
        "median_r": per_country.median(),
        "pct_countries_positive": (per_country > 0).mean() * 100,
        "nb_countries": per_country.notna().sum(),
    })
    return summary.sort_values("median_r")


def standardized_within_country(df, columns):
    """Remove each country's mean, then divide by the standard deviation.

    After this, a regression coefficient reads as: "+1 standard deviation of X
    (compared to the student's country) goes with +b standard deviations of score".
    """
    demeaned = df[columns] - df.groupby("CNT")[columns].transform("mean")
    return demeaned / demeaned.std()


def describe_model(name, model, unit):
    """Readable summary of one OLS regression."""
    lines = [f"=== {name} ===", f"Formula : {model.model.formula}",
             f"N       : {int(model.nobs)}",
             f"R²      : {model.rsquared:.3f}  (share of the score differences explained)", ""]
    ci = model.conf_int()
    for var in model.params.index:
        if var == "Intercept":
            continue
        lines.append(f"  {var:<15} {model.params[var]:+8.3f} {unit}"
                     f"   95% CI [{ci.loc[var, 0]:+.3f}, {ci.loc[var, 1]:+.3f}]"
                     f"   p = {model.pvalues[var]:.2g}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# PART 1 - Time spent on math vs math score
# ---------------------------------------------------------------------------

def part1(df, names):
    print("\n" + "=" * 70 + "\nPART 1 - Time spent on math vs math score\n" + "=" * 70)
    OUT_PART1.mkdir(parents=True, exist_ok=True)
    report = []

    # --- 1.a Country level: one row per country --------------------------------
    by_country = pd.DataFrame({
        column: weighted_mean_by_country(df, column)
        for column in ["class_hours", "homework_hours", "total_hours",
                       "study_sessions", "extra_lessons", "math_score"]
    })
    by_country["extra_lessons"] *= 100          # -> % of students
    by_country["nb_students"] = df.groupby("CNT").size()
    by_country.insert(0, "country", by_country.index.map(names))
    by_country = by_country.sort_values("math_score", ascending=False).round(2)
    by_country.to_csv(OUT_PART1 / "time_by_country.csv")

    pd.set_option("display.width", 200)
    print("\nTop 10 and bottom 5 countries in math:\n")
    print(pd.concat([by_country.head(10), by_country.tail(5)]).to_string())

    country_corr = by_country[["class_hours", "homework_hours", "study_sessions",
                               "extra_lessons", "math_score"]].corr()["math_score"].drop("math_score")
    report.append("Correlation with the math score, BETWEEN countries (one point per country):\n"
                  + country_corr.round(2).to_string() + "\n")

    # Country-level regressions (same as the first version of the project)
    data = by_country.dropna(subset=["math_score", "class_hours", "homework_hours"])
    simple = smf.ols("math_score ~ total_hours", data).fit()
    multiple = smf.ols("math_score ~ class_hours + homework_hours", data).fit()
    report.append(describe_model("Country level - score ~ total hours", simple, "points per h/week"))
    report.append(describe_model("Country level - score ~ class + homework", multiple,
                                 "points per h/week"))
    plot_country_scatter(by_country)

    # --- 1.b Student level, inside each country ----------------------------------
    # Country averages mix many things (rich vs poor countries, school systems...).
    # Here we compare each student with the other students of the SAME country.
    time_columns = list(TIME_VARIABLES)
    per_country = within_country_correlations(df, time_columns)
    summary = summarize_correlations(per_country, TIME_VARIABLES)
    report.append("Correlation with the math score, INSIDE each country (students):\n"
                  + summary.round(2).to_string() + "\n")

    plot_score_by_time(df)

    # Student-level regression, within country, standardized coefficients
    model_df = df[["CNT", "score_vs_country"] + time_columns].dropna()
    std = standardized_within_country(model_df, time_columns)
    std["score"] = model_df["score_vs_country"] / model_df["score_vs_country"].std()
    student_model = smf.ols("score ~ " + " + ".join(time_columns), std).fit()
    report.append(describe_model("Student level (within country, standardized)", student_model,
                                 "sd of score per +1 sd"))

    text = "\n".join(report)
    print("\n" + text)
    (OUT_PART1 / "part1_results.txt").write_text(text)
    print(f"  report saved: {(OUT_PART1 / 'part1_results.txt').relative_to(HERE)}")
    return student_model


def plot_country_scatter(by_country):
    """Score vs each kind of time, one dot per country, with a regression line (regplot)."""
    panels = [("class_hours", "Math class (hours/week)"),
              ("homework_hours", "Math homework (hours/week)"),
              ("study_sessions", "Personal study sessions per week")]
    fig, axes = new_figure(1, 3, (16, 5.8))
    for ax, (column, label) in zip(axes[0], panels):
        data = by_country.dropna(subset=[column, "math_score"])
        r = data[column].corr(data["math_score"])
        sns.regplot(x=column, y="math_score", data=data, ax=ax, ci=95,
                    scatter_kws={"s": 40, "color": BLUE, "edgecolor": SURFACE, "linewidths": 1.5},
                    line_kws={"color": TREND, "linewidth": 2, "linestyle": "--"})
        if HIGHLIGHT in data.index:
            ax.scatter(data.loc[HIGHLIGHT, column], data.loc[HIGHLIGHT, "math_score"],
                       s=80, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.annotate(data.loc[HIGHLIGHT, "country"],
                        (data.loc[HIGHLIGHT, column], data.loc[HIGHLIGHT, "math_score"]),
                        xytext=(6, 4), textcoords="offset points", fontsize=9,
                        fontweight="bold", color=TEXT)
        for code in data["math_score"].nlargest(3).index:
            ax.annotate(data.loc[code, "country"], (data.loc[code, column], data.loc[code, "math_score"]),
                        xytext=(6, 2), textcoords="offset points", fontsize=8, color=TEXT_2)
        ax.set_title(f"r = {r:+.2f}", loc="left", fontsize=11, color=TEXT_2)
        ax.set_xlabel(label)
        ax.set_ylabel("Average PISA math score" if ax is axes[0][0] else "")
    finish_figure(fig, "Between countries: does more time on math go with higher scores?",
                  f"PISA 2022 · one dot per country · {HIGHLIGHT} in orange · "
                  "dashed line = linear regression, band = 95% CI",
                  OUT_PART1 / "1_countries_time_vs_score.png")


def plot_score_by_time(df):
    """Average score (vs the country average) for each answer, student level."""
    homework = df["ST296Q01JA"].map(HOMEWORK_LABELS)
    panels = [
        (df["class_periods"], "Math class periods per week", None),
        (homework, "Math homework per day", list(HOMEWORK_LABELS.values())),
        (df["study_sessions"], "Study sessions before/after school per week", None),
        (df["nb_extra_lesson_kinds"], "Kinds of extra math lessons taken", None),
    ]
    fig, axes = new_figure(2, 2, (13, 9))
    for ax, (groups, label, order) in zip(axes.flat, panels):
        table = (df.groupby(groups)["score_vs_country"]
                   .agg(["mean", "count"])
                   .reset_index())
        table.columns = ["answer", "mean", "count"]
        table = table[table["count"] >= 0.005 * table["count"].sum()]   # hide tiny groups
        if order is not None:
            table["answer"] = pd.Categorical(table["answer"], categories=order, ordered=True)
            table = table.sort_values("answer").reset_index(drop=True)
            table["x"] = np.arange(len(table))
            ax.set_xticks(table["x"], table["answer"].astype(str))
        else:
            table = table.reset_index(drop=True)
            table["x"] = table["answer"]
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.plot(table["x"], table["mean"], color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        for i in [table["mean"].idxmax(), table["mean"].idxmin()]:
            ax.annotate(f"{table.loc[i, 'mean']:+.0f}", (table.loc[i, "x"], table.loc[i, "mean"]),
                        xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=9, color=TEXT)
        ax.set_xlabel(label)
        ax.set_ylabel("Score vs country average (points)")
    finish_figure(fig, "Inside each country: score of students according to the time they spend",
                  "PISA 2022 · all students · 0 = average of the student's own country · "
                  "groups under 0.5% of students hidden",
                  OUT_PART1 / "2_students_score_by_time.png")


# ---------------------------------------------------------------------------
# PART 2 - Psychological factors
# ---------------------------------------------------------------------------

def part2(df, time_model):
    print("\n" + "=" * 70 + "\nPART 2 - Psychological factors\n" + "=" * 70)
    OUT_PART2.mkdir(parents=True, exist_ok=True)
    report = []

    # --- 2.a Missing values: keep only scales answered by most students ----------
    missing = missing_report(df, list(PSYCH_VARIABLES))
    missing["label"] = missing["variable"].map(PSYCH_VARIABLES)
    print("\nMissing values per psychological index:\n")
    print(missing.round(3).to_string(index=False))
    kept = missing.loc[missing["missing_share"] <= MAX_MISSING_SHARE, "variable"].tolist()
    dropped = missing.loc[missing["missing_share"] > MAX_MISSING_SHARE, "label"].tolist()
    psych = {v: PSYCH_VARIABLES[v] for v in kept}
    report.append(f"Indices kept: {', '.join(psych.values())}\n"
                  f"Indices dropped (> {MAX_MISSING_SHARE:.0%} missing): "
                  f"{', '.join(dropped) or 'none'}\n")

    # --- 2.b Correlation of each factor with the score, inside each country ------
    per_country = within_country_correlations(df, list(psych))
    summary = summarize_correlations(per_country, psych)
    summary.to_csv(OUT_PART2 / "psych_correlations.csv")
    report.append("Correlation with the math score, INSIDE each country "
                  "(median over countries):\n" + summary.round(2).to_string() + "\n")
    plot_correlation_bars(summary)

    # --- 2.c Score by quartile of the 4 strongest factors (boxplots) ------------
    strongest = summary["median_r"].abs().sort_values(ascending=False).index[:4].tolist()
    quartile_table = plot_quartiles(df, strongest, psych)
    report.append("Average score vs country average, by quartile (Q1 = lowest 25% of the index):\n"
                  + quartile_table.round(1).to_string() + "\n")

    # --- 2.d Are the factors linked to each other? (heatmap) --------------------
    plot_heatmap(df, list(psych), psych)

    # --- 2.e Regression: does psychology explain more than time? ----------------
    time_columns = list(TIME_VARIABLES)
    control_columns = list(CONTROL_VARIABLES)
    all_columns = time_columns + list(psych) + control_columns
    model_df = df[["CNT", "math_score"] + all_columns].dropna()
    std = standardized_within_country(model_df, ["math_score"] + all_columns)
    std = std.rename(columns={"math_score": "score"})

    formulas = {
        "A) time only": time_columns,
        "B) time + psychology": time_columns + list(psych),
        "C) time + psychology + socio-economic status + gender": all_columns,
    }
    models = {name: smf.ols("score ~ " + " + ".join(cols), std).fit()
              for name, cols in formulas.items()}
    r2 = pd.DataFrame({"R² (within country)": {n: m.rsquared for n, m in models.items()}})
    report.append(f"Students with every variable answered: {len(model_df):,}\n"
                  "Share of the score differences between students of the same country "
                  "that each model explains:\n" + r2.round(3).to_string() + "\n")
    full = models["C) time + psychology + socio-economic status + gender"]
    report.append(describe_model("Full model (within country, standardized)", full,
                                 "sd of score per +1 sd"))
    labels = {**TIME_VARIABLES, **psych, **CONTROL_VARIABLES}
    plot_coefficients(full, labels, r2)

    text = "\n".join(report)
    print("\n" + text)
    (OUT_PART2 / "part2_results.txt").write_text(text)
    print(f"  report saved: {(OUT_PART2 / 'part2_results.txt').relative_to(HERE)}")


def plot_correlation_bars(summary):
    """Horizontal bars: median correlation of each factor with the score."""
    fig, axes = new_figure(1, 1, (11, 7))
    ax = axes[0][0]
    colors = [BLUE if r > 0 else RED for r in summary["median_r"]]
    ax.barh(summary["label"], summary["median_r"], color=colors, height=0.6)
    ax.axvline(0, color=AXIS, linewidth=1)
    for y, (r, pct) in enumerate(zip(summary["median_r"], summary["pct_countries_positive"])):
        share = pct if r > 0 else 100 - pct
        ax.annotate(f"{r:+.2f}  ({share:.0f}% of countries)", (r, y),
                    xytext=(6 if r > 0 else -6, 0), textcoords="offset points",
                    ha="left" if r > 0 else "right", va="center", fontsize=9, color=TEXT_2)
    limit = summary["median_r"].abs().max() * 1.7
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Median correlation with the math score (students of the same country)")
    ax.grid(axis="y", visible=False)
    finish_figure(fig, "Which psychological factors go with better math scores?",
                  "PISA 2022 · correlation computed in each country, median shown · "
                  "blue = higher score, red = lower score",
                  OUT_PART2 / "3_psych_correlations.png")


def plot_quartiles(df, columns, labels):
    """Boxplots of the score for each quartile of the strongest factors."""
    # melt -> long table with one row per (student, factor), like the billboard example
    long = pd.melt(df[["CNT", "score_vs_country"] + columns],
                   id_vars=["CNT", "score_vs_country"], var_name="factor", value_name="value")
    long = long.dropna()
    long["quartile"] = long.groupby("factor")["value"].transform(
        lambda v: pd.qcut(v.rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]))

    fig, axes = new_figure(2, 2, (13, 9))
    for ax, column in zip(axes.flat, columns):
        data = long[long["factor"] == column]
        sns.boxplot(x="quartile", y="score_vs_country", data=data, ax=ax,
                    color=BLUE, showfliers=False, width=0.5,
                    boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE},
                    medianprops={"color": TEXT, "linewidth": 2},
                    whiskerprops={"color": BLUE}, capprops={"color": BLUE})
        ax.axhline(0, color=AXIS, linewidth=1, zorder=0)
        means = data.groupby("quartile", observed=True)["score_vs_country"].mean()
        gap = means.iloc[-1] - means.iloc[0]
        ax.set_title(f"{labels[column]} · Q4 − Q1 = {gap:+.0f} points", loc="left",
                     fontsize=11, color=TEXT)
        ax.set_xlabel(f"Quartile of {labels[column].lower()}")
        ax.set_ylabel("Score vs country average (points)")
    finish_figure(fig, "Score of students by level of the 4 strongest psychological factors",
                  "PISA 2022 · quartiles over all students · box = middle 50%, line = median",
                  OUT_PART2 / "4_psych_quartiles.png")

    return long.groupby(["factor", "quartile"], observed=True)["score_vs_country"].mean().unstack()


def plot_heatmap(df, psych_columns, labels):
    """Correlation matrix between time, psychology and the score (inside countries)."""
    columns = ["math_score"] + list(TIME_VARIABLES) + psych_columns + ["ESCS"]
    demeaned = df[columns] - df.groupby("CNT")[columns].transform("mean")
    corr = demeaned.corr()
    names = {"math_score": "MATH SCORE", **TIME_VARIABLES, **labels, "ESCS": "Socio-economic status"}
    corr = corr.rename(index=names, columns=names)

    fig, axes = plt.subplots(figsize=(13, 12.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=DIVERGING, vmin=-0.6, vmax=0.6, center=0,
                annot=True, fmt=".2f", annot_kws={"fontsize": 7.5},
                linewidths=2, linecolor=SURFACE, square=True,
                cbar_kws={"shrink": 0.6, "label": "correlation"}, ax=axes)
    axes.tick_params(colors=TEXT_2, labelsize=9)
    finish_figure(fig, "How the factors are linked to each other",
                  "PISA 2022 · correlations between students of the same country "
                  "(each country's mean removed)",
                  OUT_PART2 / "5_correlation_heatmap.png")


def plot_coefficients(model, labels, r2):
    """Standardized coefficients of the full model, with 95% confidence intervals."""
    params = model.params.drop("Intercept")
    ci = model.conf_int().drop("Intercept")
    order = params.sort_values().index
    fig, axes = new_figure(1, 1, (11, 8))
    ax = axes[0][0]
    y = np.arange(len(order))
    colors = [BLUE if params[v] > 0 else RED for v in order]
    ax.hlines(y, ci.loc[order, 0], ci.loc[order, 1], color=TEXT_2, linewidth=2)
    ax.scatter(params[order], y, s=60, color=colors, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, [labels[v] for v in order])
    ax.set_xlabel("Effect on the score (in standard deviations) for +1 standard deviation "
                  "of the factor, all others fixed")
    ax.grid(axis="y", visible=False)
    r2_values = r2.iloc[:, 0].tolist()
    finish_figure(fig, "All factors together: what still matters once the others are fixed?",
                  f"PISA 2022 · within-country regression · R² time only = {r2_values[0]:.2f}, "
                  f"+ psychology = {r2_values[1]:.2f}, + socio-economic & gender = {r2_values[2]:.2f}",
                  OUT_PART2 / "6_regression_coefficients.png")


# ---------------------------------------------------------------------------

def main():
    df = prepare(load_data())
    df = df.dropna(subset=["math_score"])
    names = load_country_names()
    print(f"{len(df):,} students, {df['CNT'].nunique()} countries/economies")

    print("\nMissing values of the time variables:")
    print(missing_report(df, list(TIME_VARIABLES)).round(3).to_string(index=False))

    time_model = part1(df, names)
    part2(df, time_model)


if __name__ == "__main__":
    main()
