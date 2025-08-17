import re
import unicodedata

_UNITS = [
    "mg","g","kg","mcg","ug","ml","l","mmhg","bpm","mmol/l","meq/l","iu","units",
    "hr","min","sec","°c","c","percent"  # keep % too; see below
]
_UNITS_RE = r"(?:%|" + "|".join(map(re.escape, _UNITS)) + r")"

TAG_RE = re.compile(r"\s*(?:\[[^\]]*\]|<[^>]*>)\s*")  # [noise], <laugh>, etc.

def normalize_medical(s: str) -> str:
    # 1) Unicode cleanup, lowercase
    s = unicodedata.normalize("NFKC", s).lower().strip()

    # 2) Drop transcript tags like [noise], <unclear>
    s = TAG_RE.sub(" ", s)

    # 3) Keep decimal points only inside numbers: "5.0" ok, other dots -> space
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)

    # 4) Standardize common punctuation/dashes
    s = s.replace("—", "-").replace("–", "-").replace("‑", "-").replace("·", ".")  # mid‑dot to dot

    # 5) Expand a.m./p.m. variants to tokens without dots
    s = re.sub(r"\b([ap])\.?m\.?\b", r"\1m", s)

    # 6) Ensure a space between number and unit (mg, ml, mmhg, %, etc.)
    #    e.g., "5mg"->"5 mg", "98%"->"98 %", "4mmol/L"->"4 mmol/l"
    s = re.sub(r"(\d)\s*([%])", r"\1 \2", s)
    s = s.replace("mmhg", "mmhg").replace("mmol/l", "mmol/l")  # normalize case
    s = re.sub(r"(\d)\s*(mg|mcg|ug|g|kg|ml|l|iu|units|bpm|mmhg)", r"\1 \2", s)
    s = re.sub(r"(\d)\s*(mmol/l|meq/l)", r"\1 \2", s)

    # 7) Normalize oxygen-related tokens
    s = s.replace("spo₂", "spo2").replace("spo2", "spo2").replace("o₂", "o2")

    # 8) Hyphens:
    #    - keep inside alnum tokens like "covid-19" (good for medical terms)
    #    - otherwise turn stray hyphens into spaces
    s = re.sub(r"(?<=\w)-(?!\w)", " ", s)   # letter/digit - nonword  -> space
    s = re.sub(r"(?<!\w)-(?!\w)", " ", s)   # lone hyphen -> space

    # 9) Remove punctuation except: digits/letters, space, slash, percent
    #    Keep slash for ratios like 120/80 and mmol/l; keep % for sats.
    s = re.sub(r"[^a-z0-9\s/%\-]", " ", s)

    # 10) Collapse multiple spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s

def norm_txt(t):
    t = t.casefold()
    t = unicodedata.normalize("NFKC", t)
    # map common medical symbols to ascii-friendly forms
    t = t.replace("μ", "u")  # μg -> ug
    t = t.replace("°", " degrees")
    # strip diacritics
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    # keep only a–z, space, apostrophe
    t = re.sub(r"[^a-z' ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def norm_txt_pre_w2v2(t):
    t = t.upper()
    return t