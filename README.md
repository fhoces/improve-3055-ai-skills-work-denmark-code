# Improvement of "The impact of artificial intelligence on skills at work in Denmark" (Holm and Lorenz)

New Technology, Work and Employment 37(1), 79-101, 2022, https://doi.org/10.1111/ntwe.12215.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the chain from the survey answers to the marginal effects of AI use in Tables 5 and 6 (14 binary skill indicators,
principal components with varimax rotation, factor scores, weighted regressions with interactions, marginal effects by occupation group). It is
tested on a made-up file shaped like the survey. The code has never been run on the authors' data. Everything is in `improved/`. It holds none of
the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://doi.org/10.1111/ntwe.12215 (accepted manuscript on the Aalborg University research portal). The authors published no
  code and no data for it. Section 2 of the report lists the places searched.
- **TASK survey 2019, with register variables** (Statistics Denmark, for Aalborg University Business School): not public. The paper's data
  availability statement says the data can be requested from the corresponding author, subject to conditions and approval by Statistics Denmark.

## Running

Python 3 with numpy and pandas; statsmodels for one test. From `improved/`:

    python3 code/make_fake.py inputs      # writes the made-up file inputs/task_fake.csv and its planted effects
    python3 code/run_all.py inputs        # the chain, then the checks (out/checks.txt) and the planted errors (out/planted.txt)

A user with the survey maps its column names and codes in `code/settings.py`, saves it as `inputs/task.csv`, and runs the second command.
