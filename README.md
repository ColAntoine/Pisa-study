# PISA 2022 – What explains students' success in mathematics?

Analysis of the PISA 2022 student questionnaire (OECD). We study how the math score relates to study time, psychological factors, and social and school background.

## Running the project

Requirements: Python 3 and a virtual environment with the dependencies.

```bash
python -m venv .venv
.venv/bin/pip install pandas numpy matplotlib seaborn statsmodels pyreadstat
```

Then, from the project root:

```bash
.venv/bin/python project.py        # parts 1 and 2
.venv/bin/python psychosocial.py   # part 3
```

Each script prints its results in the terminal and saves its charts in `results/`.

### Data

The data is not versioned (several GB). Put the PISA 2022 student questionnaire files in SAS format, downloaded from the OECD website, into `data/`:

- `CY08MSP_STU_QQQ.SAS7BDAT`: student answers (~4 GB)
- `CY08MSP_STU_QQQ.FORMAT.SAS`: value labels (country names, ...)

On the first run, only the needed columns are extracted into `data/pisa2022_subset.csv`. This step takes a few minutes. Later runs read this CSV directly and are much faster. If a new variable is added to the code, delete this CSV so it is created again.

## Project layout

```
.
├── project.py          # data loading/cleaning, parts 1 and 2
├── psychosocial.py     # part 3 (reuses the helpers of project.py)
├── data/               # PISA data (not versioned)
└── results/
    ├── part1_time/          # charts 1–2
    ├── part2_psychology/    # charts 3–6
    └── part3_psychosocial/  # charts 7–12
```

## Functions

### `project.py`

#### Tools used by every part

- **`load_data()`**: loads the PISA data. If `data/pisa2022_subset.csv` exists, it reads it with `pd.read_csv`. If not, it reads only our columns from the 4 GB SAS file with `pyreadstat` and saves them in this CSV for next time.
- **`prepare(df)`**: builds the columns we use from the raw answers:
  - `math_score`: mean of the 10 plausible values;
  - `score_vs_country`: student score minus the average score of their country;
  - `class_hours`: class periods × 45 min, in hours (more than 15 periods = removed);
  - `homework_hours`: middle of the answered range (e.g. 1–2 h → 1.5 h) × 5 days;
  - `total_hours`: class + homework;
  - `study_sessions` and `extra_lessons` (1 = takes extra math lessons);
  - `girl` (1 = girl, 0 = boy) and `immigrant` (1 = first or second generation).
- **`center(df, columns)`**: removes the mean of the student's country from each column. After this, 0 means "average for their country", +10 means "10 above the average of their country".
- **`missing_share(df, column)`**: share of students with no answer for a column (between 0 and 1).
- **`print_missing(df, columns)`**: prints the percentage of missing answers for each column.
- **`low_high(df, column)`**: adds a column `<column>_level` set to `"low"` when the student is below the average of their country and `"high"` when above.

#### Analysis

- **`part1(df)`**: time spent on math.
  1. Computes one average per country, weighted by `W_FSTUWT`, and prints the best and worst countries.
  2. Prints the correlation of each time variable with the score between countries, and runs two regressions (score ~ total hours, score ~ class + homework).
  3. Chart 1: one dot per country with a regression line (`sns.regplot`).
  4. Centers the data and does the same inside countries: correlations, then a regression with the 4 time variables.
  5. Chart 2: average score vs country average for each answer (`sns.barplot`).
- **`part2(df)`**: psychological factors.
  1. Keeps the indices answered by at least 50% of students.
  2. Correlation of each index with the score inside countries (chart 3).
  3. Boxplots of the score for "low" and "high" students on the 4 strongest factors (chart 4).
  4. Heatmap of the correlations between all factors (chart 5).
  5. Three regressions: time only, + psychology, + socio-economic status and gender. Compares their R² and draws the coefficients of the full model (chart 6).
- **`main()`**: loads and prepares the data, then runs `part1` and `part2`.

### `psychosocial.py`

It reuses `load_data`, `prepare`, `center`, `low_high` and `LABELS` from `project.py`.

- **`social_background(df)`** (3.a): average score for each level of social background (ESCS rounded, from -3 to +3). It builds a 2×2 table with `pivot_table`: self-efficacy low/high × social background low/high. Then it compares the effect of ESCS on the score with and without the psychological factors in the regression (chart 7).
- **`resilient(df, indices)`** (3.b): keeps the disadvantaged students (ESCS below the country average). A student is "resilient" if their score is above the country average. It prints the share of resilient students per country, then the difference between resilient and other disadvantaged students for each index (chart 8).
- **`gender(df, indices)`** (3.c): difference girls − boys for each index. Then three regressions show the score gap raw, with social background, and with anxiety and self-efficacy (chart 9).
- **`school_and_life(df)`** (3.d): average score by group for 9 variables: discipline, teacher support, student–teacher relationship, bullying (low/high), paid work, housework, immigrant background, grade repetition, skipped classes (chart 10).
- **`countries(df)`** (3.e): loops over the countries. In each one, it computes the correlation of the score with social background and with self-efficacy, then counts the countries where self-efficacy matters more (chart 11).
- **`blocks(df, kept)`** (3.f): one regression per block of factors (`BLOCKS`), all on the same students, plus one with all blocks together. It compares their R² (chart 12).
- **`main()`**: loads and prepares the data, picks the variables with less than 50% missing, then runs 3.a to 3.f.

## Topics covered

### Part 1 – Time spent on math (`project.py`)
A "naive" approach: does working more go with a higher score?
- math class hours per week (one class period is assumed to last 45 min);
- math homework time;
- personal study sessions and extra math lessons;
- comparison between countries, then between students of the same country.

### Part 2 – Psychological factors (`project.py`)
Math anxiety, self-efficacy, perseverance, growth mindset, curiosity, stress resistance, sense of belonging, bullying, family support, life satisfaction...
- which factors go with higher scores;
- do they explain more than study time (regression controlling for socio-economic status and gender).

### Part 3 – Psycho-social factors (`psychosocial.py`)
- **3.a** How much does social background weigh on the score? Can self-confidence make up for a disadvantaged background?
- **3.b** "Resilient" students: social background below the average of their country, but a score above it. What sets them apart?
- **3.c** Girls vs boys: is the score gap explained by anxiety and self-confidence?
- **3.d** School climate and life outside school: teacher support, discipline, paid work, grade repetition, immigrant background...
- **3.e** Country by country: does self-confidence matter more than social background?
- **3.f** Which block of factors explains the most of the score variation?

## Method

- The math score is the mean of the 10 *plausible values* (`PV1MATH` to `PV10MATH`).
- Country averages are weighted by the student weight (`W_FSTUWT`).
- To compare students of the same country, each country's mean is removed before computing correlations and regressions. This avoids mixing up differences between countries with differences between students.
- "Low" / "high" groups mean below / above the average of the student's country.
- Variables missing for more than 50% of students are left out, since some scales only come from optional questionnaires.
