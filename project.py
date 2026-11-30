import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pyreadstat
import statsmodels.formula.api as smf

SAS_FILE = "data/CY08MSP_STU_QQQ.SAS7BDAT"
CSV_FILE = "data/pisa2022_subset.csv"

SCORES = ["PV1MATH", "PV2MATH", "PV3MATH", "PV4MATH", "PV5MATH",
          "PV6MATH", "PV7MATH", "PV8MATH", "PV9MATH", "PV10MATH"]

TIME = {
    "class_hours": "Math class (h/week)",
    "homework_hours": "Math homework (h/week)",
    "study_sessions": "Study sessions / week",
    "extra_lessons": "Extra math lessons",
}

PSYCH = {
    "ANXMAT": "Math anxiety",
    "MATHEFF": "Math self-efficacy",
    "MATHPERS": "Effort & persistence in math",
    "PERSEVAGR": "Perseverance",
    "GROSAGR": "Growth mindset",
    "CURIOAGR": "Curiosity",
    "STRESAGR": "Stress resistance",
    "EMOCOAGR": "Emotional control",
    "BELONG": "Sense of belonging",
    "BULLIED": "Being bullied",
    "FEELSAFE": "Feeling safe",
    "FAMSUP": "Family support",
    "LIFESAT": "Life satisfaction",
    "PSYCHSYM": "Psychosomatic symptoms",
}

SOCIAL = {
    "TEACHSUP": "Math teacher support",
    "DISCLIM": "Disciplinary climate",
    "RELATST": "Student-teacher relationship",
    "SCHRISK": "School safety risks",
    "PARINVOL": "Parental involvement",
    "SOCCON": "Can talk about worries",
    "CREATFAM": "Creative peers & family",
    "WORKPAY": "Paid work / week",
    "WORKHOME": "Housework / week",
    "EXERPRAC": "Sport / week",
    "REPEAT": "Repeated a grade",
    "SKIPPING": "Skipped classes",
    "immigrant": "Immigrant background",
}

OTHERS = ["CNT", "W_FSTUWT", "ST004D01T", "ESCS", "ST059Q01TA", "ST296Q01JA",
          "STUDYHMW", "ST297Q09JA", "IMMIG"]

LABELS = {"ESCS": "Socio-economic status", "girl": "Is a girl"}
LABELS.update(TIME)
LABELS.update(PSYCH)
LABELS.update(SOCIAL)


def load_data():
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
    else:
        columns = OTHERS + SCORES + list(PSYCH) + list(SOCIAL)
        columns.remove("immigrant")
        df, meta = pyreadstat.read_sas7bdat(SAS_FILE, usecols=columns)
        df.to_csv(CSV_FILE, index=False)
    return df


def prepare(df):
    df["math_score"] = df[SCORES].mean(axis=1)
    df["score_vs_country"] = df["math_score"] - df.groupby("CNT")["math_score"].transform("mean")

    # Suppose that the class is 45 minutes (it can be a problem due the difference between the countries)
    df["class_hours"] = df["ST059Q01TA"] * 45 / 60
    df.loc[df["ST059Q01TA"] > 15, "class_hours"] = np.nan

    homework = {1: 0.25, 2: 0.75, 3: 1.5, 4: 2.5, 5: 3.5, 6: 4.5}
    df["homework_hours"] = np.nan
    for answer in homework:
        df.loc[df["ST296Q01JA"] == answer, "homework_hours"] = homework[answer] * 5

    df["total_hours"] = df["class_hours"] + df["homework_hours"]
    df["study_sessions"] = df["STUDYHMW"]
    df["extra_lessons"] = 1 - df["ST297Q09JA"]

    df["girl"] = np.nan
    df.loc[df["ST004D01T"] == 1, "girl"] = 1
    df.loc[df["ST004D01T"] == 2, "girl"] = 0

    df["immigrant"] = np.nan
    df.loc[df["IMMIG"] == 1, "immigrant"] = 0
    df.loc[df["IMMIG"] > 1, "immigrant"] = 1
    return df


def center(df, columns):
    return df[columns] - df.groupby("CNT")[columns].transform("mean")


def missing_share(df, column):
    return df[column].isnull().sum() / df.shape[0]


def print_missing(df, columns):
    for column in columns:
        print(column, round(missing_share(df, column) * 100, 1), "% missing")


def part1(df):
    print("\n===== PART 1: time spent on math =====\n")
    print_missing(df, list(TIME))

    # one row per country, mean weighted by the student weight
    columns = ["math_score", "class_hours", "homework_hours", "total_hours", "study_sessions"]
    countries = pd.DataFrame()
    for column in columns:
        data = df.dropna(subset=[column])
        data["weighted"] = data[column] * data["W_FSTUWT"]
        countries[column] = data.groupby("CNT")["weighted"].sum() / data.groupby("CNT")["W_FSTUWT"].sum()
    countries = countries.sort_values("math_score", ascending=False)
    print("\nBest countries:\n", countries.head(10).round(2))
    print("\nWorst countries:\n", countries.tail(5).round(2))
    print("\nCorrelation with the score between countries:\n", countries.corr()["math_score"].round(2))

    model = smf.ols("math_score ~ total_hours", countries).fit()
    print("\nCountries: score ~ total hours")
    print(model.params.round(2))
    print("R² =", round(model.rsquared, 3))

    model = smf.ols("math_score ~ class_hours + homework_hours", countries).fit()
    print("\nCountries: score ~ class hours + homework hours")
    print(model.params.round(2))
    print("R² =", round(model.rsquared, 3))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.regplot(x="class_hours", y="math_score", data=countries, ax=axes[0])
    sns.regplot(x="homework_hours", y="math_score", data=countries, ax=axes[1])
    sns.regplot(x="study_sessions", y="math_score", data=countries, ax=axes[2])
    axes[0].set_title("Math class")
    axes[1].set_title("Math homework")
    axes[2].set_title("Personal study")
    axes[0].set_xlabel("Math class (hours/week)")
    axes[1].set_xlabel("Math homework (hours/week)")
    axes[2].set_xlabel("Study sessions per week")
    axes[0].set_ylabel("Average math score")
    fig.suptitle("Between countries: time on math vs math score (one dot per country)")
    fig.tight_layout()
    fig.savefig("results/part1_time/1_countries_time_vs_score.png")

    # inside each country
    data = center(df, ["math_score"] + list(TIME))
    print("\nCorrelation with the score inside countries:\n", data.corr()["math_score"].round(2))

    data = center(df[["CNT", "math_score"] + list(TIME)].dropna(), ["math_score"] + list(TIME))
    model = smf.ols("math_score ~ class_hours + homework_hours + study_sessions + extra_lessons", data).fit()
    print("\nStudents (same country): score ~ time")
    print(model.params.round(2))
    print("R² =", round(model.rsquared, 3))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.barplot(x="ST059Q01TA", y="score_vs_country", data=df[df["ST059Q01TA"] <= 15], errorbar=None, ax=axes[0, 0])
    sns.barplot(x="ST296Q01JA", y="score_vs_country", data=df, errorbar=None, ax=axes[0, 1])
    sns.barplot(x="study_sessions", y="score_vs_country", data=df, errorbar=None, ax=axes[1, 0])
    sns.barplot(x="extra_lessons", y="score_vs_country", data=df, errorbar=None, ax=axes[1, 1])
    axes[0, 0].set_xlabel("Math class periods per week")
    axes[0, 1].set_xlabel("Math homework per day (1 = less than 30 min ... 6 = more than 4h)")
    axes[1, 0].set_xlabel("Study sessions per week")
    axes[1, 1].set_xlabel("Extra math lessons (0 = no, 1 = yes)")
    for ax in axes.flat:
        ax.set_ylabel("Score vs country average")
    fig.suptitle("Inside each country: score according to the time spent")
    fig.tight_layout()
    fig.savefig("results/part1_time/2_students_score_by_time.png")


def part2(df):
    print("\n===== PART 2: psychological factors =====\n")
    print_missing(df, list(PSYCH))

    # some indices come from optional questionnaires, we keep the ones answered by at least half
    psych = []
    for column in PSYCH:
        if missing_share(df, column) < 0.5:
            psych.append(column)
    print("\nKept:", psych)

    data = center(df, ["math_score"] + psych)
    corr = data.corr()["math_score"].drop("math_score").sort_values()
    print("\nCorrelation with the score inside countries:\n", corr.round(2))

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=corr.values, y=[PSYCH[c] for c in corr.index], ax=ax)
    ax.set_title("Correlation of each factor with the math score (students of the same country)")
    ax.set_xlabel("Correlation")
    fig.tight_layout()
    fig.savefig("results/part2_psychology/3_psych_correlations.png")

    # students below / above the average of their country for the 4 strongest factors
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    strongest = ["MATHEFF", "ANXMAT", "MATHPERS", "CURIOAGR"]
    for i in range(4):
        column = strongest[i]
        ax = axes.flat[i]
        low_high(df, column)
        sns.boxplot(x=column + "_level", y="score_vs_country", data=df, order=["low", "high"],
                    showfliers=False, ax=ax)
        ax.set_title(PSYCH[column])
        ax.set_xlabel("Compared to the country average")
        ax.set_ylabel("Score vs country average")
        print(PSYCH[column], ":", df.groupby(column + "_level")["score_vs_country"].mean().round(1))
    fig.suptitle("Score of students with a low or high level of the strongest factors")
    fig.tight_layout()
    fig.savefig("results/part2_psychology/4_psych_low_high.png")

    columns = ["math_score"] + list(TIME) + psych + ["ESCS"]
    corr = center(df, columns).corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlations between the factors (students of the same country)")
    fig.tight_layout()
    fig.savefig("results/part2_psychology/5_correlation_heatmap.png")

    # does psychology explain more than time?
    columns = ["math_score", "ESCS", "girl"] + list(TIME) + psych
    data = center(df[["CNT"] + columns].dropna(), columns)
    time_formula = " + ".join(TIME)
    psych_formula = " + ".join(psych)
    model_a = smf.ols("math_score ~ " + time_formula, data).fit()
    model_b = smf.ols("math_score ~ " + time_formula + " + " + psych_formula, data).fit()
    model_c = smf.ols("math_score ~ " + time_formula + " + " + psych_formula + " + ESCS + girl", data).fit()
    print("\nStudents with every answer:", data.shape[0])
    print("R² time only:", round(model_a.rsquared, 3))
    print("R² time + psychology:", round(model_b.rsquared, 3))
    print("R² time + psychology + ESCS + gender:", round(model_c.rsquared, 3))
    print("\nFull model (points of score):\n", model_c.params.round(2))

    params = model_c.params[1:].sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(x=params.values, y=[LABELS[c] for c in params.index], ax=ax)
    ax.set_title("Full model: effect of each factor on the score, all others fixed")
    ax.set_xlabel("Points of math score for +1 unit")
    fig.tight_layout()
    fig.savefig("results/part2_psychology/6_regression_coefficients.png")


def low_high(df, column):
    # "low" = below the average of the student's country, "high" = above
    country_mean = df.groupby("CNT")[column].transform("mean")
    df[column + "_level"] = None
    df.loc[df[column] < country_mean, column + "_level"] = "low"
    df.loc[df[column] >= country_mean, column + "_level"] = "high"


def main():
    df = prepare(load_data())
    print(df.shape[0], "students")
    part1(df)
    part2(df)


if __name__ == "__main__":
    main()
