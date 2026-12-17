"""Settings for the ESTML banditry pipeline. Edit the paths here before running."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ESTML_DATA", ROOT / "data"))
OUT = Path(os.environ.get("ESTML_OUT", ROOT / "outputs"))

# ---- input files (see README for where to get each one) ----
NGW_DIR = DATA / "ngw"                            # Nigeria Watch yearly exports (Full, Excel in English)
ACLED_CSV = DATA / "acled_nigeria.csv"            # ACLED export for Nigeria, 2013-01-01 to 2023-12-31
LGA_BOUNDARIES = DATA / "nga_admin2.geojson"      # OCHA COD-AB admin 2 (774 LGAs)
LGA_COVARIATES = DATA / "lga_covariates.csv"      # optional: ADM2_PCODE + numeric columns (e.g. population)
STATE_INDICATORS = DATA / "state_indicators.csv"  # optional: ADM1_EN + numeric columns (e.g. mpi_poverty)
LABEL_CODED = Path(os.environ.get("ESTML_LABELS", ROOT / "additional_files" / "Additional_file_2_Label_validation_coded.csv"))  # two-coder label check (IDs and labels only)

# boundary attribute names in the OCHA file
LGA_ID, LGA_NAME, STATE_NAME = "adm2_pcode", "adm2_name", "adm1_name"

# ---- study period and evaluation design ----
START = "2013-01-01"
END = os.environ.get("ESTML_END", "2026-11-30")   # last month with complete data
LAST_YEAR = int(END[:4])
VALID_YEAR = LAST_YEAR - 2           # tuning and alert-threshold choice
TEST_YEARS = (LAST_YEAR - 1, LAST_YEAR)   # untouched until the final evaluation
CV_YEARS = tuple(range(LAST_YEAR - 5, LAST_YEAR - 1))  # rolling-origin folds for stability
OUTLOOK_HORIZON = 12                 # months in the annual outlook
DRY_MONTHS = (11, 12, 1, 2, 3)
RANDOM_STATE = 2026

NORTH_WEST = ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"]

# ---- banditry label rules (regular expressions, case-insensitive) ----
KEEP_EVENT_TYPES = ["Violence against civilians", "Battles", "Strategic developments"]
KEEP_STRATEGIC_SUBTYPES = ["Looting/property destruction"]
INSURGENT_ACTORS = r"jama'?atu ahli|\bJAS\b|boko haram|islamic state|ISWAP|\bISWA\b|ansaru|lakurawa"
STATE_FORCES = r"military forces of nigeria|police forces of nigeria|navy|air force|civilian joint task force"
BANDIT_ACTORS = r"bandit|cattle rustl|kidnap"
BANDIT_NOTES = r"\bbandit"
UAG_ACTOR = r"unidentified armed group"
UAG_NOTES = r"kidnap|abduct|rustl|ransom|levy|levies"

# risk tiers for the forecast map (shares of LGAs ranked by predicted annual events)
TIERS = {"Critical": 0.05, "High": 0.10, "Monitoring": 0.15}
TOP_K = 50  # hotspot list length for precision@k and PAI
