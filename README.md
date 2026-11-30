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
