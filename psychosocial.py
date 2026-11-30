"""
PISA 2022 - Part 3: psycho-social factors of success in mathematics

Questions:
    3.a How strong is the link between social background and the math score?
        Can a high self-confidence "compensate" a disadvantaged background?
    3.b "Resilient" students: disadvantaged students who still reach the top 25%
        of their country. What makes them different?
    3.c Girls vs boys: is the score gap explained by anxiety / self-confidence?
    3.d School climate and life outside school (teachers, discipline, bullying,
        paid work, grade repetition, immigrant background...)
    3.e Country by country: does self-confidence matter more than social background?
    3.f Which BLOCK of factors explains the most?

Uses the helpers of project.py (loading, cleaning, chart style).
Run:  .venv/bin/python psychosocial.py
Outputs go to results/part3_psychosocial.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import project as p

OUT_PART3 = p.HERE / "results/part3_psychosocial"

# Extra PISA variables for this part (name -> readable label)
SOCIAL_VARIABLES = {
    "TEACHSUP": "Math teacher support",
    "DISCLIM": "Disciplinary climate (calm class)",
    "RELATST": "Student–teacher relationship",
    "SCHRISK": "School safety risks",
    "PARINVOL": "Parental involvement",
    "SOCCON": "Can talk about worries",
    "CREATFAM": "Creative peers & family",
    "WORKPAY": "Paid work sessions / week",
    "WORKHOME": "Housework / family care sessions / week",
    "EXERPRAC": "Sport sessions / week",
    "REPEAT": "Repeated a grade",
    "SKIPPING": "Skipped classes (last 2 weeks)",
    "immigrant": "Immigrant background",
}
RAW_COLUMNS = [c for c in SOCIAL_VARIABLES if c != "immigrant"] + ["IMMIG"]

# Groups of factors, for the "which block explains the most" question (3.f)
BLOCKS = {
    "Social background": ["ESCS", "immigrant", "girl"],
    "Relationship to math": ["ANXMAT", "MATHEFF", "MATHPERS"],
    # PERSEVAGR and EMOCOAGR are left out: only ~40 countries asked them, keeping
    # them would drop half of the countries from this comparison.
    "Personality": ["CURIOAGR", "GROSAGR"],
    "School climate": ["TEACHSUP", "DISCLIM", "RELATST", "SCHRISK",
                       "BELONG", "BULLIED", "FEELSAFE"],
    "Family": ["FAMSUP", "PARINVOL", "CREATFAM", "SOCCON"],
    "School path": ["REPEAT", "SKIPPING"],
    "Time & life outside school": ["class_hours", "homework_hours", "study_sessions",
                                   "extra_lessons", "WORKPAY", "WORKHOME", "EXERPRAC"],
}

LABELS = {**p.TIME_VARIABLES, **p.PSYCH_VARIABLES, **p.CONTROL_VARIABLES, **SOCIAL_VARIABLES,
          "math_score": "MATH SCORE"}

QUARTILE_LABELS = ["Q1 low", "Q2", "Q3", "Q4 high"]
# Ordered blue ramp (light -> dark) for the 4 social-background quartiles
ESCS_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ESCS_NAMES = ["Most disadvantaged 25%", "Q2", "Q3", "Most advantaged 25%"]


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------

def prepare_social(df):
    for column in ["WORKPAY", "WORKHOME", "EXERPRAC"]:
        df[column] = df[column].where(df[column] <= 10)      # 0 to 10+ times a week
    for column in ["REPEAT", "SKIPPING"]:
        df[column] = df[column].where(df[column].isin([0, 1]))
    # IMMIG: 1 = native, 2 = second generation, 3 = first generation
    df["IMMIG"] = df["IMMIG"].where(df["IMMIG"].isin([1, 2, 3]))
    df["immigrant"] = (df["IMMIG"] > 1).astype(float).where(df["IMMIG"].notna())
    return df


def quantile_within_country(df, column, q):
    """Group number (0 = lowest) of each student inside his own country."""
    def cut(values):
        if values.notna().sum() < q * 20:          # too few answers in this country
            return pd.Series(np.nan, index=values.index)
        return pd.qcut(values.rank(method="first"), q, labels=False)
    return df.groupby("CNT")[column].transform(cut)


def demean(df, columns):
    """Remove each country's mean (compare students of the same country)."""
    return df[columns] - df.groupby("CNT")[columns].transform("mean")


# ---------------------------------------------------------------------------
# 3.a Social background and self-confidence
# ---------------------------------------------------------------------------

def social_gradient(df, psych, report):
    df["escs_decile"] = quantile_within_country(df, "ESCS", 10)
    df["escs_q"] = quantile_within_country(df, "ESCS", 4)
    df["eff_q"] = quantile_within_country(df, "MATHEFF", 4)

    gradient = df.groupby("escs_decile")["score_vs_country"].mean()
    report.append("Score vs country average by social-background decile "
                  "(0 = most disadvantaged 10% of the country):\n"
                  + gradient.round(1).to_string() + "\n")

    # pivot_table (like the weather example of test.py): rows = self-efficacy quartile,
    # columns = social-background quartile
    grid = df.pivot_table(index="eff_q", columns="escs_q", values="score_vs_country",
                          aggfunc="mean")
    grid.index = QUARTILE_LABELS
    grid.columns = ESCS_NAMES
    report.append("Score vs country average, by self-efficacy quartile (rows) "
                  "and social-background quartile (columns):\n"
                  + grid.round(1).to_string() + "\n")
    report.append(
        f"-> A confident disadvantaged student (Q4 self-efficacy, poorest 25%) scores "
        f"{grid.iloc[3, 0]:+.0f} points vs the country average; an unconfident advantaged "
        f"student (Q1 self-efficacy, richest 25%) scores {grid.iloc[0, 3]:+.0f}.\n")

    # Does psychology "carry" part of the social gap? (mediation, in points)
    columns = ["ESCS"] + [c for c in ["ANXMAT", "MATHEFF", "MATHPERS", "CURIOAGR", "GROSAGR"]
                          if c in psych]
    data = df[["CNT", "math_score"] + columns].dropna()
    std = demean(data, ["math_score"] + columns)
    alone = smf.ols("math_score ~ ESCS", std).fit()
    with_psych = smf.ols("math_score ~ " + " + ".join(columns), std).fit()
    drop = 1 - with_psych.params["ESCS"] / alone.params["ESCS"]
    report.append(
        f"Social gap: +1 unit of ESCS = {alone.params['ESCS']:+.1f} points alone, "
        f"{with_psych.params['ESCS']:+.1f} points once {', '.join(columns[1:])} are fixed "
        f"-> {drop:.0%} of the social gap goes with differences in psychology "
        f"(N = {int(alone.nobs):,}).\n")

    # --- chart ---
    fig, axes = p.new_figure(1, 2, (15, 6.2))
    ax = axes[0][0]
    ax.axhline(0, color=p.AXIS, linewidth=1)
    ax.plot(gradient.index + 1, gradient.values, color=p.BLUE, linewidth=2, marker="o",
            markersize=7, markeredgecolor=p.SURFACE, markeredgewidth=1.5)
    for d in [gradient.index[0], gradient.index[-1]]:
        ax.annotate(f"{gradient[d]:+.0f}", (d + 1, gradient[d]), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=p.TEXT)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Social-background decile in the country (1 = most disadvantaged)")
    ax.set_ylabel("Score vs country average (points)")
    ax.set_title(f"Gap between the 10% richest and poorest: "
                 f"{gradient.iloc[-1] - gradient.iloc[0]:.0f} points",
                 loc="left", fontsize=11, color=p.TEXT)

    ax = axes[0][1]
    ax.axhline(0, color=p.AXIS, linewidth=1)
    x = np.arange(4)
    for color, name in zip(ESCS_COLORS, ESCS_NAMES):
        ax.plot(x, grid[name], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=p.SURFACE, markeredgewidth=1.5, label=name)
        ax.annotate(f"{grid[name].iloc[-1]:+.0f}", (3, grid[name].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=p.TEXT_2)
    ax.set_xticks(x, QUARTILE_LABELS)
    ax.set_xlim(-0.3, 3.5)
    ax.set_xlabel("Math self-efficacy quartile in the country")
    ax.set_ylabel("Score vs country average (points)")
    ax.set_title("Self-confidence vs social background", loc="left", fontsize=11, color=p.TEXT)
    ax.legend(title="Social background", frameon=False, fontsize=9, title_fontsize=9,
              loc="upper left")
    p.finish_figure(fig, "Social background matters, but self-confidence matters even inside each social group",
                    "PISA 2022 · students compared with their own country · "
                    "deciles and quartiles computed inside each country",
                    OUT_PART3 / "7_social_background_and_confidence.png")


# ---------------------------------------------------------------------------
# 3.b Resilient students
# ---------------------------------------------------------------------------

def resilient_students(df, compare, report):
    """Disadvantaged (poorest 25% of the country) students in the top 25% of their country."""
    df["score_q"] = quantile_within_country(df, "math_score", 4)
    disadvantaged = df[df["escs_q"] == 0]
    is_resilient = disadvantaged["score_q"] == 3
    report.append(f"Disadvantaged students: {len(disadvantaged):,} · resilient: "
                  f"{is_resilient.sum():,} ({is_resilient.mean():.1%}; 25% if background "
                  "had no link with the score)\n")

    # Pct resilient by country
    by_country = disadvantaged.assign(resilient=is_resilient).groupby("CNT")["resilient"].mean()
    names = p.load_country_names()
    top = by_country.sort_values(ascending=False)
    report.append("Share of resilient students among the disadvantaged, top/bottom 5 countries:\n"
                  + pd.concat([top.head(5), top.tail(5)]).rename(index=names).mul(100)
                    .round(1).to_string() + "\n")
    if p.HIGHLIGHT in by_country.index:
        report.append(f"{names[p.HIGHLIGHT]}: {by_country[p.HIGHLIGHT]:.1%}\n")

    # Standardized difference resilient - other disadvantaged students
    std = p.standardized_within_country(df, compare)
    means = std.loc[disadvantaged.index].groupby(is_resilient).mean()
    gap = (means.loc[True] - means.loc[False]).sort_values().dropna()
    report.append("Resilient minus other disadvantaged students (in standard deviations):\n"
                  + gap.rename(index=LABELS).round(2).to_string() + "\n")

    fig, axes = p.new_figure(1, 1, (11, 10))
    ax = axes[0][0]
    ax.barh([LABELS[c] for c in gap.index], gap.values, height=0.6,
            color=[p.BLUE if v > 0 else p.RED for v in gap.values])
    ax.axvline(0, color=p.AXIS, linewidth=1)
    for y, v in enumerate(gap.values):
        ax.annotate(f"{v:+.2f}", (v, y), xytext=(5 if v > 0 else -5, 0),
                    textcoords="offset points", ha="left" if v > 0 else "right",
                    va="center", fontsize=8.5, color=p.TEXT_2)
    limit = gap.abs().max() * 1.2
    ax.set_xlim(-limit, limit)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in standard deviations (resilient − other disadvantaged students)")
    p.finish_figure(fig, f"What makes the {is_resilient.mean():.0%} of “resilient” disadvantaged students different?",
                    "PISA 2022 · disadvantaged = poorest 25% of their country · resilient = also in "
                    "the top 25% in math of their country · blue = higher among resilient",
                    OUT_PART3 / "8_resilient_students.png")


# ---------------------------------------------------------------------------
# 3.c Girls vs boys
# ---------------------------------------------------------------------------

def gender(df, compare, psych, report):
    columns = ["math_score"] + [c for c in compare if c != "girl"]
    std = p.standardized_within_country(df, columns)
    means = std.groupby(df["girl"]).mean()
    gap = (means.loc[1.0] - means.loc[0.0]).dropna()
    gap = gap[gap.abs() >= 0.05].sort_values()            # keep visible differences only
    report.append("Girls minus boys (in standard deviations, same country), |gap| >= 0.05:\n"
                  + gap.rename(index=LABELS).round(2).to_string() + "\n")

    # Score gap in points, and what remains once anxiety / self-efficacy are fixed
    predictors = ["girl", "ESCS"] + [c for c in ["ANXMAT", "MATHEFF"] if c in psych]
    data = df[["CNT", "math_score"] + predictors].dropna()
    dm = demean(data, ["math_score"] + predictors)
    formulas = {"Raw gap": "girl",
                "+ social background": "girl + ESCS",
                "+ anxiety & self-efficacy": " + ".join(predictors)}
    girl_gap = pd.Series({name: smf.ols(f"math_score ~ {f}", dm).fit().params["girl"]
                          for name, f in formulas.items()})
    report.append(f"Math score gap girls - boys, in points (same country, N = {len(data):,}):\n"
                  + girl_gap.round(1).to_string() + "\n")

    fig, axes = p.new_figure(1, 2, (15, 7))
    ax = axes[0][0]
    ax.barh([LABELS[c] for c in gap.index], gap.values, height=0.6,
            color=[p.BLUE if v > 0 else p.RED for v in gap.values])
    ax.axvline(0, color=p.AXIS, linewidth=1)
    for y, v in enumerate(gap.values):
        ax.annotate(f"{v:+.2f}", (v, y), xytext=(5 if v > 0 else -5, 0),
                    textcoords="offset points", ha="left" if v > 0 else "right",
                    va="center", fontsize=8.5, color=p.TEXT_2)
    limit = gap.abs().max() * 1.25
    ax.set_xlim(-limit, limit)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Girls − boys (standard deviations) · blue = higher for girls")
    ax.set_title("Where girls and boys differ", loc="left", fontsize=11, color=p.TEXT)

    ax = axes[0][1]
    x = np.arange(len(girl_gap))
    ax.bar(x, girl_gap.values, width=0.5, color=p.RED if girl_gap.iloc[0] < 0 else p.BLUE)
    ax.axhline(0, color=p.AXIS, linewidth=1)
    for i, v in enumerate(girl_gap.values):
        ax.annotate(f"{v:+.1f} pts", (i, v), xytext=(0, -14 if v < 0 else 6),
                    textcoords="offset points", ha="center", fontsize=10, color=p.TEXT)
    ax.set_xticks(x, girl_gap.index)
    ax.margins(y=0.12)
    ax.set_ylabel("Math score gap girls − boys (points)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Score gap, before and after fixing other factors", loc="left",
                 fontsize=11, color=p.TEXT)
    p.finish_figure(fig, "Girls vs boys in math: the role of anxiety and self-confidence",
                    "PISA 2022 · students compared with their own country · "
                    "right: regression coefficient of “is a girl”",
                    OUT_PART3 / "9_gender.png")


# ---------------------------------------------------------------------------
# 3.d School climate and life outside school
# ---------------------------------------------------------------------------

def school_and_life(df, kept, report):
    panels = [  # (column, kind, x label)
        ("DISCLIM", "quartile", "Disciplinary climate (Q4 = calmest)"),
        ("TEACHSUP", "quartile", "Math teacher support"),
        ("RELATST", "quartile", "Student–teacher relationship"),
        ("BULLIED", "quartile", "Being bullied (Q4 = most)"),
        ("WORKPAY", "count", "Paid work sessions per week"),
        ("WORKHOME", "count", "Housework / family care sessions per week"),
        ("IMMIG", {1: "Native", 2: "2nd generation", 3: "1st generation"}, "Immigrant background"),
        ("REPEAT", {0: "Never", 1: "Repeated"}, "Grade repetition"),
        ("SKIPPING", {0: "No", 1: "Yes"}, "Skipped classes in the last 2 weeks"),
    ]
    panels = [panel for panel in panels if panel[0] in kept or panel[0] == "IMMIG"]
    rows = int(np.ceil(len(panels) / 3))
    fig, axes = p.new_figure(rows, 3, (16, 4.6 * rows))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    lines = []
    for ax, (column, kind, label) in zip(axes.flat, panels):
        if kind == "quartile":
            groups = quantile_within_country(df, column, 4)
        else:
            groups = df[column]
        table = df.groupby(groups)["score_vs_country"].agg(["mean", "count"])
        table = table[table["count"] >= 0.005 * table["count"].sum()]
        ax.axhline(0, color=p.AXIS, linewidth=1)
        if isinstance(kind, dict):
            names = [kind[int(i)] for i in table.index]
            ax.bar(names, table["mean"], width=0.5,
                   color=[p.BLUE if v > 0 else p.RED for v in table["mean"]])
            for i, v in enumerate(table["mean"]):
                ax.annotate(f"{v:+.0f}", (i, v), xytext=(0, 6 if v >= 0 else -14),
                            textcoords="offset points", ha="center", fontsize=9, color=p.TEXT)
            ax.grid(axis="x", visible=False)
            ax.margins(y=0.15)
            shares = (table["count"] / table["count"].sum() * 100).round(1)
            lines.append(f"{label}: " + ", ".join(
                f"{n} {m:+.0f} pts ({s}% of students)"
                for n, m, s in zip(names, table["mean"], shares)))
        else:
            x = table.index.astype(int)
            ax.plot(x, table["mean"], color=p.BLUE, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=p.SURFACE, markeredgewidth=1.5)
            for i in [x[0], x[-1]]:
                ax.annotate(f"{table.loc[i, 'mean']:+.0f}", (i, table.loc[i, "mean"]),
                            xytext=(0, 8), textcoords="offset points", ha="center",
                            fontsize=9, color=p.TEXT)
            if kind == "quartile":
                ax.set_xticks(range(4), QUARTILE_LABELS)
            lines.append(f"{label}: first group {table['mean'].iloc[0]:+.0f} pts, "
                         f"last group {table['mean'].iloc[-1]:+.0f} pts")
        ax.set_xlabel(label)
        ax.set_ylabel("Score vs country average")
    report.append("School climate and life outside school (score vs country average):\n"
                  + "\n".join(lines) + "\n")
    p.finish_figure(fig, "School climate and life outside school",
                    "PISA 2022 · score compared with the student's own country · "
                    "quartiles computed inside each country · groups under 0.5% hidden",
                    OUT_PART3 / "10_school_and_life.png")


# ---------------------------------------------------------------------------
# 3.e Country by country
# ---------------------------------------------------------------------------

def countries(df, report):
    names = p.load_country_names()
    corr = p.within_country_correlations(df, ["ESCS", "MATHEFF", "ANXMAT"]).dropna()
    corr["country"] = corr.index.map(names)
    corr.round(3).to_csv(OUT_PART3 / "country_correlations.csv")
    above = (corr["MATHEFF"] > corr["ESCS"]).mean()
    report.append(f"Countries where self-efficacy is more linked to the score than social "
                  f"background: {above:.0%} of {len(corr)}\n"
                  + corr.sort_values("ESCS")[["country", "ESCS", "MATHEFF", "ANXMAT"]]
                    .round(2).to_string() + "\n")

    fig, axes = p.new_figure(1, 1, (11, 8.5))
    ax = axes[0][0]
    low = min(corr["ESCS"].min(), corr["MATHEFF"].min()) - 0.03
    high = max(corr["ESCS"].max(), corr["MATHEFF"].max()) + 0.03
    ax.plot([low, high], [low, high], color=p.TREND, linewidth=1.5, linestyle="--", zorder=1)
    ax.annotate("same strength", (high, high), xytext=(-4, -14), textcoords="offset points",
                ha="right", fontsize=9, color=p.TEXT_2)
    others = corr.index != p.HIGHLIGHT
    ax.scatter(corr.loc[others, "ESCS"], corr.loc[others, "MATHEFF"], s=45, color=p.BLUE,
               edgecolor=p.SURFACE, linewidth=1.5, zorder=2)
    to_label = set(corr["ESCS"].nlargest(4).index) | set(corr["ESCS"].nsmallest(4).index)
    to_label |= set(corr["MATHEFF"].nlargest(3).index) | set(corr["MATHEFF"].nsmallest(3).index)
    if p.HIGHLIGHT in corr.index:
        ax.scatter(corr.loc[p.HIGHLIGHT, "ESCS"], corr.loc[p.HIGHLIGHT, "MATHEFF"], s=80,
                   color=p.ORANGE, edgecolor=p.SURFACE, linewidth=1.5, zorder=3)
        to_label.add(p.HIGHLIGHT)
    for code in to_label:
        bold = code == p.HIGHLIGHT
        ax.annotate(corr.loc[code, "country"], (corr.loc[code, "ESCS"], corr.loc[code, "MATHEFF"]),
                    xytext=(6, 3), textcoords="offset points", fontsize=8.5,
                    color=p.TEXT if bold else p.TEXT_2, fontweight="bold" if bold else "normal")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.set_xlabel("Correlation of the score with SOCIAL BACKGROUND (inside the country)")
    ax.set_ylabel("Correlation of the score with SELF-EFFICACY (inside the country)")
    p.finish_figure(fig, f"In {above:.0%} of countries, self-confidence is more linked to the score than social background",
                    f"PISA 2022 · one dot per country · above the dashed line = self-efficacy "
                    f"matters more · {p.HIGHLIGHT} in orange",
                    OUT_PART3 / "11_countries_background_vs_confidence.png")


# ---------------------------------------------------------------------------
# 3.f Which block of factors explains the most?
# ---------------------------------------------------------------------------

def blocks(df, kept, report):
    blocks_kept = {name: [c for c in cols if c in kept] for name, cols in BLOCKS.items()}
    blocks_kept = {name: cols for name, cols in blocks_kept.items() if cols}
    all_columns = [c for cols in blocks_kept.values() for c in cols]
    data = df[["CNT", "math_score"] + all_columns].dropna()
    std = p.standardized_within_country(data, ["math_score"] + all_columns)

    r2 = {}
    for name, cols in blocks_kept.items():
        r2[name] = smf.ols("math_score ~ " + " + ".join(cols), std).fit().rsquared
    r2 = pd.Series(r2).sort_values()
    full = smf.ols("math_score ~ " + " + ".join(all_columns), std).fit()
    report.append(f"Share of the score differences inside countries explained by each block "
                  f"alone (same {len(data):,} students, {data['CNT'].nunique()} countries):\n"
                  + r2.round(3).to_string()
                  + f"\nAll blocks together: {full.rsquared:.3f}\n"
                  + "Blocks: " + "; ".join(f"{n} = {', '.join(c)}" for n, c in blocks_kept.items())
                  + "\n")
    report.append(p.describe_model("All blocks together (within country, standardized)",
                                   full, "sd of score per +1 sd"))

    fig, axes = p.new_figure(1, 1, (11, 6.5))
    ax = axes[0][0]
    names = list(r2.index) + ["All blocks together"]
    values = list(r2.values) + [full.rsquared]
    colors = [p.BLUE] * len(r2) + ["#0d366b"]
    ax.barh(names, values, height=0.6, color=colors)
    for y, v in enumerate(values):
        ax.annotate(f"{v:.0%}", (v, y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=p.TEXT)
    ax.set_xlim(0, max(values) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of the score differences between students of the same country explained (R²)")
    p.finish_figure(fig, "Which group of factors explains math success the most?",
                    f"PISA 2022 · one regression per block, same {len(data):,} students · "
                    "blocks overlap, so they do not add up",
                    OUT_PART3 / "12_blocks_explained.png")


# ---------------------------------------------------------------------------

def main():
    OUT_PART3.mkdir(parents=True, exist_ok=True)
    df = p.load_data(p.COLUMNS + RAW_COLUMNS)
    df = prepare_social(p.prepare(df)).dropna(subset=["math_score"])
    print(f"{len(df):,} students, {df['CNT'].nunique()} countries/economies")

    # Keep only the variables answered by enough students
    candidates = list(p.PSYCH_VARIABLES) + list(SOCIAL_VARIABLES)
    missing = p.missing_report(df, candidates)
    missing["label"] = missing["variable"].map(LABELS)
    print("\nMissing values:\n" + missing.round(3).to_string(index=False))
    kept_vars = missing.loc[missing["missing_share"] <= p.MAX_MISSING_SHARE, "variable"].tolist()
    psych = [c for c in p.PSYCH_VARIABLES if c in kept_vars]
    kept = set(kept_vars) | set(p.TIME_VARIABLES) | {"ESCS", "girl"}

    report = ["Variables dropped (> 50% missing): "
              + ", ".join(missing.loc[~missing["variable"].isin(kept_vars), "label"]) + "\n"]
    compare = [c for c in LABELS if c in kept and c != "math_score"]

    print("\n3.a Social background and self-confidence")
    social_gradient(df, psych, report)
    print("3.b Resilient students")
    resilient_students(df, compare, report)
    print("3.c Girls vs boys")
    gender(df, compare, psych, report)
    print("3.d School climate and life outside school")
    school_and_life(df, kept, report)
    print("3.e Country by country")
    countries(df, report)
    print("3.f Blocks of factors")
    blocks(df, kept, report)

    text = "\n".join(report)
    print("\n" + text)
    (OUT_PART3 / "part3_results.txt").write_text(text)
    print(f"  report saved: {(OUT_PART3 / 'part3_results.txt').relative_to(p.HERE)}")


if __name__ == "__main__":
    main()
