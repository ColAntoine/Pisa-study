import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

import project
from project import LABELS, center, low_high

OUT = "results/part3_psychosocial/"

BLOCKS = {
    "Social background": ["ESCS", "immigrant", "girl"],
    "Relationship to math": ["ANXMAT", "MATHEFF", "MATHPERS"],
    "Personality": ["CURIOAGR", "GROSAGR"],
    "School climate": ["TEACHSUP", "DISCLIM", "RELATST", "SCHRISK", "BELONG", "BULLIED", "FEELSAFE"],
    "Family": ["FAMSUP", "PARINVOL", "CREATFAM", "SOCCON"],
    "School path": ["REPEAT", "SKIPPING"],
    "Time & life outside school": ["class_hours", "homework_hours", "study_sessions", "extra_lessons",
                                   "WORKPAY", "WORKHOME", "EXERPRAC"],
}


def social_background(df):
    print("\n===== 3.a Social background and self-confidence =====\n")
    df["escs_level"] = center(df, ["ESCS"])["ESCS"].round() + 0
    in_range = df[(df["escs_level"] >= -3) & (df["escs_level"] <= 3)]
    print(in_range.groupby("escs_level")["score_vs_country"].mean().round(1))

    low_high(df, "ESCS")
    low_high(df, "MATHEFF")
    table = df.pivot_table(index="MATHEFF_level", columns="ESCS_level", values="score_vs_country")
    table = table[["low", "high"]]
    print("\nScore vs country average (rows = self-efficacy, columns = social background):\n", table.round(1))

    columns = ["math_score", "ESCS", "ANXMAT", "MATHEFF", "MATHPERS", "CURIOAGR", "GROSAGR"]
    data = center(df[["CNT"] + columns].dropna(), columns)
    alone = smf.ols("math_score ~ ESCS", data).fit()
    with_psych = smf.ols("math_score ~ ESCS + ANXMAT + MATHEFF + MATHPERS + CURIOAGR + GROSAGR", data).fit()
    print("\n+1 ESCS alone:", round(alone.params["ESCS"], 1), "points")
    print("+1 ESCS with the same psychology:", round(with_psych.params["ESCS"], 1), "points")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(x="escs_level", y="score_vs_country", data=in_range, errorbar=None, ax=axes[0])
    axes[0].set_xlabel("Social background compared to the country average")
    axes[0].set_ylabel("Score vs country average")
    axes[0].set_title("Social background and math score")
    sns.heatmap(table, annot=True, fmt=".0f", cmap="coolwarm", center=0, ax=axes[1])
    axes[1].set_xlabel("Social background")
    axes[1].set_ylabel("Math self-efficacy")
    axes[1].set_title("Score vs country average")
    fig.suptitle("Social background matters, but self-confidence too")
    fig.tight_layout()
    fig.savefig(OUT + "7_social_background_and_confidence.png")


def resilient(df, indices):
    print("\n===== 3.b Disadvantaged students who succeed =====\n")
    # disadvantaged = social background below the country average
    # resilient = disadvantaged but score above the country average
    disadvantaged = df[df["ESCS_level"] == "low"]
    disadvantaged["resilient"] = 0
    disadvantaged.loc[disadvantaged["score_vs_country"] > 0, "resilient"] = 1
    print("Disadvantaged students:", disadvantaged.shape[0])
    print("Resilient:", round(disadvantaged["resilient"].mean() * 100, 1), "%")

    by_country = disadvantaged.groupby("CNT")["resilient"].mean().sort_values(ascending=False) * 100
    print("\nCountries with the most resilient students:\n", by_country.head(5).round(1))
    print("\nCountries with the least resilient students:\n", by_country.tail(5).round(1))
    print("\nFrance:", round(by_country["FRA"], 1), "%")

    data = center(disadvantaged, indices)
    data["resilient"] = disadvantaged["resilient"]
    means = data.groupby("resilient").mean()
    gap = (means.loc[1] - means.loc[0]).sort_values()
    print("\nResilient minus other disadvantaged students:\n", gap.round(2))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x=gap.values, y=[LABELS[c] for c in gap.index], ax=ax)
    ax.set_xlabel("Difference (resilient - other disadvantaged students)")
    ax.set_title("What makes resilient disadvantaged students different?")
    fig.tight_layout()
    fig.savefig(OUT + "8_resilient_students.png")


def gender(df, indices):
    print("\n===== 3.c Girls vs boys =====\n")
    data = center(df, ["math_score"] + indices)
    data["girl"] = df["girl"]
    means = data.groupby("girl").mean()
    gap = (means.loc[1] - means.loc[0]).drop("math_score").sort_values()
    print("Girls minus boys:\n", gap.round(2))

    columns = ["math_score", "girl", "ESCS", "ANXMAT", "MATHEFF"]
    data = center(df[["CNT"] + columns].dropna(), columns)
    raw = smf.ols("math_score ~ girl", data).fit()
    with_escs = smf.ols("math_score ~ girl + ESCS", data).fit()
    with_psych = smf.ols("math_score ~ girl + ESCS + ANXMAT + MATHEFF", data).fit()
    gaps = [raw.params["girl"], with_escs.params["girl"], with_psych.params["girl"]]
    names = ["Raw gap", "+ social background", "+ anxiety & self-efficacy"]
    print("\nScore gap girls - boys (points):")
    for i in range(3):
        print(names[i], round(gaps[i], 1))

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    sns.barplot(x=gap.values, y=[LABELS[c] for c in gap.index], ax=axes[0])
    axes[0].set_xlabel("Girls - boys")
    axes[0].set_title("Where girls and boys differ")
    sns.barplot(x=names, y=gaps, ax=axes[1])
    axes[1].set_ylabel("Score gap girls - boys (points)")
    axes[1].set_title("Score gap, before and after fixing other factors")
    fig.suptitle("Girls vs boys in math")
    fig.tight_layout()
    fig.savefig(OUT + "9_gender.png")


def school_and_life(df):
    print("\n===== 3.d School climate and life outside school =====\n")
    for column in ["DISCLIM", "TEACHSUP", "RELATST", "BULLIED"]:
        low_high(df, column)
    panels = ["DISCLIM_level", "TEACHSUP_level", "RELATST_level", "BULLIED_level",
              "WORKPAY", "WORKHOME", "IMMIG", "REPEAT", "SKIPPING"]
    names = ["Disciplinary climate", "Math teacher support", "Student-teacher relationship",
             "Being bullied", "Paid work sessions per week", "Housework sessions per week",
             "1 = native, 2 = second gen., 3 = first gen.", "Repeated a grade (0 = no, 1 = yes)",
             "Skipped classes (0 = no, 1 = yes)"]

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    for i in range(9):
        ax = axes.flat[i]
        column = panels[i]
        print(names[i], ":\n", df.groupby(column)["score_vs_country"].mean().round(1), "\n")
        if i < 4:
            sns.barplot(x=column, y="score_vs_country", data=df, order=["low", "high"], errorbar=None, ax=ax)
        else:
            sns.barplot(x=column, y="score_vs_country", data=df, errorbar=None, ax=ax)
        ax.set_xlabel(names[i])
        ax.set_ylabel("Score vs country average")
    fig.suptitle("School climate and life outside school")
    fig.tight_layout()
    fig.savefig(OUT + "10_school_and_life.png")


def countries(df):
    print("\n===== 3.e Country by country =====\n")
    rows = []
    for country in df["CNT"].unique():
        data = df[df["CNT"] == country]
        rows.append([country, data["ESCS"].corr(data["math_score"]), data["MATHEFF"].corr(data["math_score"])])
    corr = pd.DataFrame(rows, columns=["country", "ESCS", "MATHEFF"]).dropna()
    corr = corr.sort_values("ESCS")
    print(corr.round(2).to_string(index=False))

    more = corr[corr["MATHEFF"] > corr["ESCS"]].shape[0]
    print("\nSelf-efficacy more linked to the score than social background in", more, "countries out of", corr.shape[0])

    fig, ax = plt.subplots(figsize=(10, 9))
    sns.scatterplot(x="ESCS", y="MATHEFF", data=corr, ax=ax)
    ax.plot([0, 0.7], [0, 0.7], "--", color="gray")
    france = corr[corr["country"] == "FRA"]
    ax.scatter(france["ESCS"], france["MATHEFF"], color="orange", s=80)
    ax.set_xlabel("Correlation of the score with social background")
    ax.set_ylabel("Correlation of the score with self-efficacy")
    ax.set_title("One dot per country (France in orange), above the line = self-efficacy matters more")
    fig.tight_layout()
    fig.savefig(OUT + "11_countries_background_vs_confidence.png")


def blocks(df, kept):
    print("\n===== 3.f Which block of factors explains the most? =====\n")
    all_columns = []
    for name in BLOCKS:
        for column in BLOCKS[name]:
            if column in kept:
                all_columns.append(column)
    columns = ["math_score"] + all_columns
    data = center(df[["CNT"] + columns].dropna(), columns)
    print("Students with every answer:", data.shape[0])

    names = []
    r2 = []
    for name in BLOCKS:
        block = []
        for column in BLOCKS[name]:
            if column in kept:
                block.append(column)
        model = smf.ols("math_score ~ " + " + ".join(block), data).fit()
        names.append(name)
        r2.append(model.rsquared)
        print(name, ":", round(model.rsquared, 3))

    model = smf.ols("math_score ~ " + " + ".join(all_columns), data).fit()
    names.append("All blocks together")
    r2.append(model.rsquared)
    print("All blocks together:", round(model.rsquared, 3))
    print("\nAll blocks together (points of score):\n", model.params.round(2))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=r2, y=names, ax=ax)
    ax.set_xlabel("Share of the score differences explained (R²)")
    ax.set_title("Which group of factors explains math success the most?")
    fig.tight_layout()
    fig.savefig(OUT + "12_blocks_explained.png")


def main():
    df = project.prepare(project.load_data())

    kept = ["ESCS", "girl"] + list(project.TIME)
    for column in list(project.PSYCH) + list(project.SOCIAL):
        if project.missing_share(df, column) < 0.5:
            kept.append(column)
    print("Kept variables:", kept)

    indices = ["ESCS"]
    for column in list(project.PSYCH) + ["TEACHSUP", "DISCLIM", "RELATST", "SCHRISK", "PARINVOL", "SOCCON", "CREATFAM"]:
        if column in kept:
            indices.append(column)

    social_background(df)
    resilient(df, indices)
    gender(df, indices)
    school_and_life(df)
    countries(df)
    blocks(df, kept)


if __name__ == "__main__":
    main()
