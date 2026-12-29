# Improvement report: AI and skills at work in Denmark

| | |
|---|---|
| Study | The impact of artificial intelligence on skills at work in Denmark |
| Authors | Jacob Rubæk Holm and Edward Lorenz, 2022 |
| Version used | Accepted manuscript (Aalborg University portal) of the article in New Technology, Work and Employment 37(1), 79-101, https://doi.org/10.1111/ntwe.12215 |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code of ours written from the paper for the chain to Tables 5 and 6, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus, under the census project's improvement protocol |
| Cost | 5.33 dollars at API list prices: 2.24 for the searches, the code and its checks and 3.09 for the second check and this repository |

## 1. Summary
The authors published no code, and their survey data (the TASK survey of 2019) can be obtained only on request, with the approval of Statistics Denmark. This repository adds code of ours, written from the paper, for the whole chain from the survey answers to the marginal effects of Tables 5 and 6, with every choice the paper leaves open as a named switch, tested on a made-up file shaped like the survey. The new score means the method can now be run by anyone who obtains the data; the code has never been run on the authors' data, so no number of the paper is reproduced.

## 2. What the authors published
The article and its accepted manuscript. The data availability statement says the data are available from the corresponding author upon reasonable request, subject to conditions and approval by Statistics Denmark. Searched on 29 December 2026: DataCite (title, authors, and the article's DOI as a related identifier), no package; GitHub repository search, two queries, nothing; Crossref record, no related dataset or supplement; OpenAlex, only copies of the paper. The publisher's article page and the authors' university portal refused the script. OSF and Harvard Dataverse were not searched.

## 3. What was improved
`code/pipeline.py` holds the chain. It turns the 14 questions on work activity into binary indicators (1 for "Always" or "Often", as the appendix states), codes daily use of AI for decisions and of AI orders, groups occupations by the first ISCO digit as in Table 1, and builds the education, age and industry controls of Section 4.2. It runs a principal component analysis of the 14 indicators on their correlation matrix, keeps five components, rotates them by varimax, names each factor by its anchor item (Table 3), and computes factor scores. It then estimates, for each factor, the weighted regression with interactions of Table 8 (post-stratification weights, robust standard errors as in Stata's `regress` with sampling weights), and the marginal effects of Tables 5 and 6 with their standard errors.

`code/settings.py` holds every choice, each with its place in the paper. `code/make_fake.py` writes a made-up file of 1,250 respondents shaped like the survey: one row per respondent, the five-point answer scale with blanks and "don't know" answers, four-digit occupation codes in roughly the group sizes of Table 1, register education, age and industry, and a weight. It plants known effects of AI use on the latent traits. Nothing in it comes from the paper's results. `code/run_all.py` runs everything with one command.

## 4. How it was checked
All checks are in `test/`; the results are in `out/checks.txt` and `out/planted.txt`. Run by the builder, then by a second agent who first wrote its own version of the factor step and the marginal effects from the paper; after the fix below the two versions agree on the made-up file to the fourth decimal (30 of 30 cells).
- On values the paper prints: the marginal-effect step applied to the coefficients of Table 8 gives 29 of the 30 point estimates of Tables 5 and 6 to within 0.001. The exception is AI for decisions on HPWP1 in the High group (Table 5 prints 0.340, Table 8 prints 0.400): the printed numbers do not agree. This step runs on printed results, so it checks our formula only and does not count toward the score.
- On values the paper prints: the proportions of Table 9 are the variances divided by 14 (cumulative 0.5405), so the analysis used the correlation matrix. The columns of Table 3 have unit length but are not orthogonal, and Table 3 scaled by the square roots of the Table 9 variances is close to a varimax optimum without Kaiser normalization (much closer than with it). This decided how the rotation is done (section 6). The first reading, written down before any run, was a rotation of unit-length eigenvectors; the printed tables ruled it out.
- On the made-up file: the sample size, the occupation group counts and the weighted shares of the 14 indicators equal those of a separate count written in the test; the weighted regressions and robust standard errors equal those of statsmodels to 1e-8; the rotated loadings keep the first five eigenvalues; the six large planted effects come back with their planted sign.
- Seven planted errors are caught: answers of "Sometimes" coded as yes, unweighted regressions, occupation group 5 put in the middle group, the Low effect built with the wrong interaction, and three added by the second check: weekly use of AI counted as daily, short tertiary education put in the long tertiary group, and occupation codes read without their leading zero. The first two of these passed the builder's tests, so a check of the weighted shares of AI use and of every control, against a separate count, was added.
- Error found and fixed by the second check: occupation codes stored as numbers lose their leading zero (armed forces, first digit 0), and the code read the first remaining digit, so such respondents entered a group instead of being left out. The made-up file has three such codes; two were in the regression sample. After the fix the regression sample is 1,106 instead of 1,108 and, for example, the effect of AI orders on Constraints in the High group moves from 0.875 to 0.999 on the made-up file. These are numbers on made-up data only.
- A run from a clean copy gave identical files.

## 5. What it does not do
It does not reproduce any number of the paper: the survey data are not public, and the code has never run on them. The made-up file only shows that the code runs and computes what it should; its numbers mean nothing about Denmark. The additive noise models of Table 7 and Figure 1 are not coded.

## 6. Choices the paper does not state
The full list is in `out/choices.tsv`. The ones that matter most:
- Rotation: varimax of the eigenvectors scaled by the square root of their eigenvalues, no Kaiser normalization, columns then scaled to unit length for Table 3. Inferred from printed Tables 3 and 9.
- Factor scores: standardized indicators times the rotated loadings of Table 3, as Stata's `predict` after `rotate`. The alternative (scores scaled to unit variance) changes the size of every coefficient but not its sign.
- The principal component analysis is unweighted and uses every respondent who answered all 14 questions. Both are switches.
- Answers of "don't know", refusals and blanks are treated as missing, and the respondent leaves the sample (listwise). The paper prints N = 1,116.
- Occupation codes starting with 0 or 6 are left out, as they do not appear in Table 1. A code stored without its leading zero is padded back to four digits first.
- The answer scale of the two AI questions, and the register codes of education and industry, are not printed. The switches must be set to the real codes.

## 7. How to get the data
The TASK survey 2019 was carried out by Statistics Denmark for Aalborg University Business School, with register variables added. Access: request to the corresponding author, subject to conditions and approval by Statistics Denmark. Nothing was obtained in this improvement. A user with access maps the real column names and codes in `code/settings.py`, saves the file as `task.csv` in an inputs folder, and runs the command below.

## 8. How to run it
From the folder `improved/`. Python 3 with numpy and pandas (tested with Python 3, numpy 1.26.4, pandas 2.2.3); statsmodels 0.14 for one test.
```
python3 code/make_fake.py inputs          # made-up file, only for testing
python3 code/run_all.py inputs            # the chain, then the checks and the planted errors; outputs in out/
```

## 9. Files
- `README.md`: a pointer to this report.
- `code/`: settings, the chain, the made-up file generator, the runner.
- `test/`: the checks (printed values of Tables 3, 5, 6, 8 and 9 live only here) and the planted errors.
- `out/`: outputs on the made-up file, `checks.txt`, `planted.txt`, `choices.tsv`.
- `inputs/SOURCES.tsv`: the made-up files with their hashes; the files themselves are written by `code/make_fake.py` and are not in the repository.
- `log/frozen.txt`: the choices written down before the first run, with a dated addition.
