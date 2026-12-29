"""Every choice of the chain, with its place in the paper (Holm and Lorenz 2022, accepted manuscript pages).

The column names and codes below describe OUR made-up file (code/make_fake.py). The real TASK file of Statistics Denmark has its
own names and codes; a user with access maps them here and changes nothing else.
"""

# ---- Column names of the survey file (ours; the real names are not printed) ----
ID = "resp_id"
WEIGHT = "pstrat_weight"          # post-stratification weight supplied by Statistics Denmark (page 11-12)
ISCO = "isco08"                   # occupation code, ISCO (Table 1, page 21)
EDUC = "educ_isced"               # register education level (page 11)
AGE = "age_years"                 # register age (page 11)
INDUSTRY = "db07_10"              # register industry, Statistics Denmark 10-group grouping (page 11, labels of Table 4)
AI_DECISIONS = "ai_decisions_freq"  # Section 3, page 8
AI_ORDERS = "ai_orders_freq"        # Section 3, page 8

# The 14 questions in the order of the Appendix (page 30), with the name we use (Table 2 and Table 3 labels).
ITEMS = [
    ("q01", "precise_standards"),     # 1. Meeting precise quality standards
    ("q02", "quality_control"),       # 2. Assessing yourself the quality of your own work
    ("q03", "monotony"),              # 3. Monotonous tasks
    ("q04", "complexity"),            # 4. Complex tasks
    ("q05", "learning"),              # 5. Learning new things
    ("q06", "repetitive"),            # 6. Short, routine and repeated tasks of less than 10 minutes
    ("q07", "job_rotation"),          # 7. Rotating tasks between yourself and colleagues
    ("q08", "discretion_methods"),    # 8. Able to choose or change your methods of work
    ("q09", "discretion_pace"),       # 9. Option to change your speed of work
    ("q10", "teamwork"),              # 10. Work in a group or team
    ("q11", "horizontal_constr"),     # 11. Pace depends on the work done by colleagues
    ("q12", "norm_constr"),           # 12. Pace depends on measurable production or performance targets
    ("q13", "automatic_constr"),      # 13. Pace depends on automatic speed of a machine or movement of a product
    ("q14", "hierarchical_constr"),   # 14. Pace depends on direct control of superiors
]

# ---- Switches ----
# Items: binary, 1 for the answers Always and Often (Appendix, page 30). Stated.
ITEM_SCALE = {1: "Always", 2: "Often", 3: "Sometimes", 4: "Rarely", 5: "Never"}
ITEM_YES_CODES = (1, 2)
# Answers outside the five-point scale (don't know, refusal, blank): not stated. False = missing (dropped listwise).
DK_AS_ZERO = False

# AI use: "daily" (Section 3, page 8). The frequency scale is not printed. Made-up scale:
# 1 several times a day, 2 daily, 3 weekly, 4 monthly, 5 less often, 6 never, 8 don't know.
AI_DAILY_CODES = (1, 2)
AI_VALID_CODES = (1, 2, 3, 4, 5, 6)
AI_DK_AS_ZERO = False             # not stated

# Occupation groups from the first ISCO digit (Table 1, page 21). Stated for digits 1-5, 7-9.
OCC_GROUP = {1: "High", 2: "High", 3: "High", 4: "Middling", 7: "Middling", 8: "Middling", 5: "Low", 9: "Low"}
# Codes are four-digit ISCO-08. A code stored as a number loses its leading zero (armed forces, 0110 -> 110): it is padded back
# to ISCO_DIGITS before the first digit is read (second check, 29 December 2026).
ISCO_DIGITS = 4
OCC_OTHER_DIGITS = "drop"         # digits 0 and 6 are not in Table 1: "drop" (default), "Middling" or "Low". Not stated.

# Education (page 11): primary; secondary or <=2 years tertiary; >2 years tertiary. Register coding not printed.
EDUC_MAP = {0: "primary", 1: "primary", 2: "primary", 3: "secondary_short", 4: "secondary_short", 5: "secondary_short",
            6: "tertiary_long", 7: "tertiary_long", 8: "tertiary_long"}
EDUC_REF = "primary"

# Age (page 11, Table 4): 18-39 (reference), 40-59, 60+.
AGE_CUTS = (18, 40, 60)
AGE_MIN = 18

# Industry (page 11, Table 4), agriculture the reference. Statistics Denmark's 10 groups with 6 and 7 merged (our reading).
INDUSTRY_MAP = {1: "agriculture", 2: "industry_mining", 3: "construction", 4: "trade_transport", 5: "ict",
                6: "finance_realestate", 7: "finance_realestate", 8: "business_services", 9: "education_health",
                10: "culture_other"}
INDUSTRY_REF = "agriculture"

# PCA (Section 4.1, page 11; Tables 3 and 9).
N_COMPONENTS = 5
# What varimax rotates. "scaled_loadings" (default): eigenvectors times the square root of their eigenvalues, then each rotated
# column scaled to unit length for Table 3. Chosen from printed Tables 3 and 9 (log/frozen.txt, addendum of 29 December):
# Table 3 columns have unit length but are not orthogonal. "eigenvectors": rotate the unit-length eigenvectors (first frozen reading).
ROTATE_WHAT = "scaled_loadings"
KAISER = False                   # Stata's `rotate, varimax` default: no Kaiser normalization. Not stated.
PCA_WEIGHTED = False              # Stata's pca takes no sampling weights; weights are named for regressions only. Not stated.
PCA_SAMPLE = "items_complete"     # "items_complete" (all 14 items answered) or "regression_sample". Not stated.
# Factor names by anchor item; sign set so the anchor loads positive (Table 3).
ANCHORS = {"Monotony": "monotony", "Constraints": "hierarchical_constr", "HPWP1": "job_rotation",
           "Autonomy": "discretion_pace", "HPWP2": "quality_control"}
FACTOR_ORDER = ["Monotony", "Constraints", "HPWP1", "Autonomy", "HPWP2"]

# Scores: "stata" = standardized items times rotated unit-length loadings (Stata `predict` after `rotate`);
# "unit_variance" = the same divided by its SD. Not stated; sets the scale of every coefficient.
SCORE_METHOD = "stata"

# Regressions (equation 1, page 11; Table 8): OLS with post-stratification weights, robust SE (Stata regress [pw=]).
REG_WEIGHTED = True
