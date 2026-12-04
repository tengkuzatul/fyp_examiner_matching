"""
FYP Examiner Matching
=====================
SBERT semantic similarity  +  Harmony Search optimisation
(+ optional CP-SAT exact solver as a benchmark).

Workflow (same as the poster):
  1. Input   : student projects + lecturer (panel) expertise
  2. SBERT   : convert text -> embeddings
  3. Cosine  : similarity score S[i, j] between student i and lecturer j
  4. Optimise: assign exactly ONE examiner to every student so that
                 - the examiner is not the student's own supervisor
                 - total workload (supervising + examining, FYP1 + FYP2)
                   of each lecturer  <=  max load (default 20)
                 - total matching score is maximised
                 - workload is balanced  (minimise L_max - L_min)

     Objective (maximise):
        Z = sum_i S[i, a_i]  -  w * (L_max - L_min)  -  P * (capacity overflow)

This file has no UI code, so it can be used from Streamlit, Colab or a script.
"""
from __future__ import annotations

import io
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_MAX_LOAD = 20
OVERFLOW_PENALTY = 1000.0

SBERT_MODELS = [
    "all-MiniLM-L6-v2",          # fast, small (~90 MB) - good default
    "all-mpnet-base-v2",         # more accurate, slower (~420 MB)
    "paraphrase-multilingual-MiniLM-L12-v2",  # handles Malay + English
    "TF-IDF (no SBERT)",         # keyword fallback, no download needed
]

# ----------------------------------------------------------------------------
# 1. INPUT: read + clean data
# ----------------------------------------------------------------------------
STUDENT_ALIASES = {
    "student_id": ["student_id", "student_no", "matric", "matric_no", "matric_number", "id", "no"],
    "name": ["name", "student", "student_name"],
    "student_group": ["student_group", "group", "group_code", "class", "kumpulan"],
    "fyp_level":["fyp_level", "fyp", "level", "course", "course_code"],
    "project_title": ["project_title", "title", "project", "project_name", "proposed_title"],
    "project_description": ["project_description", "description", "abstract", "summary", "objective"],
    "supervisor": ["supervisor", "sv", "supervisor_name"],
    # Examiner already fixed (e.g. FYP2 student keeps the examiner from FYP1). Empty = optimise.
    "examiner": ["examiner", "fyp1_examiner", "examiner_fyp1", "previous_examiner", "fixed_examiner",
                 "pemeriksa", "examiner_name"],
}
# Column headers used in the downloadable template (any alias above is also accepted)
STUDENT_TEMPLATE_COLUMNS = ["Student ID", "Name", "Student Group", "FYP Level", "Project Title", "SV",
                            "Examiner"]

LECTURER_ALIASES = {
    "lecturer": ["lecturer", "name", "lecturer_name", "panel", "panel_member", "examiner"],
    "expertise": ["expertise", "area", "research_area", "research_interest", "specialisation",
                  "specialization", "keywords"],
    "max_load": ["max_load", "capacity", "quota", "max_students"],
    # groups this lecturer TEACHES this semester -> may not examine students of those groups
    "teaching_groups": ["teaching_groups", "teaching_group", "groups_taught", "groups", "group",
                        "kumpulan_diajar", "kumpulan", "kelas", "classes"],
}
LECTURER_TEMPLATE_COLUMNS = ["Lecturer", "Expertise", "Max Load", "Teaching Groups"]


def group_key(g) -> str:
    """'cs 2305-b ' -> 'CS2305B'."""
    return re.sub(r"[\s\-_.]+", "", str(g)).upper()


def parse_groups(s) -> set:
    """'CS2305B, CS2305C' / 'CS2305B;CS2305C' / 'CS2305B CS2305C' -> {'CS2305B', 'CS2305C'}."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return set()
    out = set()
    for part in re.split(r"[,;/|\n]+", str(s)):
        words = part.split()
        # "CS2305B CS2305C" = two codes; "CS 2305B" = one code typed with a space
        looks_like_codes = len(words) > 1 and all(re.search(r"[A-Za-z]", w) and re.search(r"\d", w)
                                                  and len(w) >= 4 for w in words)
        for p in (words if looks_like_codes else [part]):
            k = group_key(p)
            if k not in ("", "NAN", "-"):
                out.add(k)
    return out


def _simple_norm(s) -> str:
    """Lower-case and collapse spaces (kept for reference; lecturer names use norm_name below)."""
    s = re.sub(r"[. ]", " ", str(s))
    return re.sub(r"\s+", " ", s).strip().lower()


# ---- lecturer name matching -------------------------------------------------
# Names are typed differently in different files, e.g.
#   "ASSOC PROF DR. MOHD NASIR BIN AHMAD" / "Prof Madya Ts. Dr Muhammad Nasir Ahmad" / "PM Dr Nasir"
# They are reduced to a key without titles, case, punctuation and bin/binti, with common
# spelling variants unified. Multi-word titles are removed first, then single words.
_TITLE_PHRASES = [
    r"tan sri", r"puan sri", r"dato'? sri", r"dato'? seri", r"datuk seri", r"datin sri", r"datin paduka",
    r"assoc(iate)?\.? prof(essor)?", r"prof(esor)? madya", r"ass?t\.? prof(essor)?", r"assistant prof(essor)?",
    r"senior lecturer", r"pensyarah kanan",
]
_TITLE_WORDS = {
    "prof", "professor", "profesor", "pm", "dr", "doktor", "ts", "ir", "sr", "gs", "ar", "chm", "cr",
    "mr", "mrs", "ms", "miss", "madam", "mdm", "encik", "en", "puan", "pn", "cik", "tuan", "tn",
    "dato", "datuk", "datin", "hj", "haji", "hajah", "hjh", "ustaz", "ustazah", "ust",
    "phd", "assoc", "madya",
}
_CONNECTORS = {"bin", "binti", "bt", "bte", "binte", "bint", "b", "bn"}
_VARIANTS = {
    **{v: "muhammad" for v in ("mohd", "moh", "md", "mhd", "mohamad", "mohammad", "mohamed", "mohammed",
                               "muhamad", "muhammed")},
    **{v: "abdul" for v in ("abd", "abdl")},
    **{v: "nur" for v in ("noor", "nor")},
    "sheikh": "syeikh", "shaikh": "syeikh", "shaik": "syeikh",
}


def name_tokens(s) -> list:
    s = str(s).lower().replace("’", "'").replace(" ", " ")
    s = re.sub(r"\(.*?\)", " ", s)                       # drop "(FSKM)" etc.
    s = re.sub(r"\b(a/l|a/p|s/o|d/o)\b", " ", s)         # Indian name connectors
    for p in _TITLE_PHRASES:
        s = re.sub(rf"\b{p}\b\.?", " ", s)
    s = re.sub(r"[^a-z0-9' ]+", " ", s).replace("'", "")
    toks = []
    for t in s.split():
        if t in _TITLE_WORDS or t in _CONNECTORS:
            continue
        toks.append(_VARIANTS.get(t, t))
    return toks


def norm_name(s) -> str:
    """Matching key: 'Assoc Prof Dr. MOHD Nasir bin Ahmad' -> 'muhammad nasir ahmad'."""
    return " ".join(name_tokens(s))


class NameResolver:
    """Find which lecturer a typed name refers to. Every match that is not written exactly
    like the lecturer list is recorded in `self.report` so the user can check it."""

    def __init__(self, lecturer_names):
        self.names = list(lecturer_names)
        self.keys = [norm_name(n) for n in self.names]
        self.toksets = [set(k.split()) for k in self.keys]
        self.exact = {}
        for j, k in enumerate(self.keys):
            self.exact.setdefault(k, j)
        self.report = {}   # typed name -> (lecturer or None, method)

    def resolve(self, typed) -> int:
        typed_s = str(typed).strip()
        if not typed_s:
            return -1
        key = norm_name(typed_s)
        if key in self.exact:
            j = self.exact[key]
            if typed_s != self.names[j]:
                self.report.setdefault(typed_s, (self.names[j], "same name (title / case / spelling ignored)"))
            return j
        toks = set(key.split())
        if not toks:
            self.report.setdefault(typed_s, (None, "not found"))
            return -1
        same = [j for j, t in enumerate(self.toksets) if t == toks]
        if len(same) == 1:
            self.report.setdefault(typed_s, (self.names[same[0]], "same words, different order"))
            return same[0]
        # short form, e.g. "Dr Nasir" -> "Muhammad Nasir bin Ahmad" (only if exactly one lecturer fits)
        sub = [j for j, t in enumerate(self.toksets) if toks <= t or (len(t) >= 2 and t <= toks)]
        if len(sub) == 1:
            self.report.setdefault(typed_s, (self.names[sub[0]], "short / partial name - please check"))
            return sub[0]
        import difflib
        scores = sorted(((difflib.SequenceMatcher(None, key, k).ratio(), j) for j, k in enumerate(self.keys)),
                        reverse=True)
        if scores and scores[0][0] >= 0.85 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.05):
            j = scores[0][1]
            self.report.setdefault(typed_s, (self.names[j], f"similar spelling ({scores[0][0]:.0%}) - please check"))
            return j
        why = "ambiguous - fits several lecturers" if len(sub) > 1 else "not found"
        self.report.setdefault(typed_s, (None, why))
        return -1

    def report_table(self) -> pd.DataFrame:
        rows = [{"name_in_file": k, "matched_lecturer": v[0] or "- NOT MATCHED -", "how": v[1]}
                for k, v in self.report.items()]
        df = pd.DataFrame(rows, columns=["name_in_file", "matched_lecturer", "how"])
        prio = df["how"].map(lambda h: 0 if v_bad(h) else (1 if "check" in h else 2))
        return df.assign(_p=prio).sort_values(["_p", "name_in_file"]).drop(columns="_p").reset_index(drop=True)


def v_bad(how: str) -> bool:
    return how.startswith(("not found", "ambiguous"))


def _rename(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in df.columns]
    mapping = {}
    for std, alts in aliases.items():
        for a in alts:
            if a in df.columns and a not in mapping:
                mapping[a] = std
                break
    return df.rename(columns=mapping)


def read_table(file) -> pd.DataFrame:
    """Read CSV or Excel from a path or an uploaded file object."""
    name = getattr(file, "name", str(file)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    # CSV saved from Excel on Windows is often not UTF-8 (ANSI / cp1252, or UTF-16 "Unicode Text"),
    # and may use ';' or tab instead of ','. Try the common encodings and detect the delimiter.
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]
    last_err = None
    for enc in encodings:
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
        first = text.splitlines()[0] if text else ""
        sep = max([",", ";", "\t"], key=first.count)
        return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                           na_values=[""], skip_blank_lines=True)
    raise ValueError(f"Could not read {name}: unknown text encoding ({last_err}). "
                     f"Save it as 'CSV UTF-8' or as an Excel .xlsx file.")


def _fyp_level(v) -> str:
    s = str(v).upper()
    if s in ("", "NAN", "NONE"):
        return "FYP1"
    if "2" in s:
        return "FYP2"
    if "1" in s:
        return "FYP1"
    return str(v).strip()


def clean_students(df: pd.DataFrame) -> pd.DataFrame:
    df = _rename(df, STUDENT_ALIASES)
    friendly = {"name": "Name", "project_title": "Project Title", "supervisor": "SV"}
    missing = [friendly[c] for c in friendly if c not in df.columns]
    if missing:
        raise ValueError(f"Student file is missing column(s): {missing}. "
                         f"Template columns: {', '.join(STUDENT_TEMPLATE_COLUMNS)} "
                         f"(Name, Project Title and SV are required).")
    df = df[df["name"].notna() & df["project_title"].notna()].copy()
    if "student_id" not in df.columns:
        df["student_id"] = [f"S{i + 1:03d}" for i in range(len(df))]
    if "student_group" not in df.columns:
        df["student_group"] = ""
    if "fyp_level" not in df.columns:
        df["fyp_level"] = "FYP1"
    if "project_description" not in df.columns:
        df["project_description"] = ""
    if "examiner" not in df.columns:
        df["examiner"] = ""
    df["fyp_level"] = df["fyp_level"].map(_fyp_level)
    for c in ("student_id", "name", "student_group", "project_title", "project_description", "supervisor",
              "examiner"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    df["student_id"] = df["student_id"].str.replace(r"\.0$", "", regex=True)  # Excel number -> text
    return df[list(STUDENT_ALIASES)].reset_index(drop=True)


def apply_previous_examiners(students: pd.DataFrame, prev_raw: pd.DataFrame):
    """
    Merge last semester's FYP1 examiner list (columns: Student ID, Examiner) into the
    student table by Student ID. An Examiner already typed in the student file wins.
    Returns (students, info) where info is a dict of counts for reporting.
    """
    prev = _rename(prev_raw, {"student_id": STUDENT_ALIASES["student_id"],
                              "examiner": STUDENT_ALIASES["examiner"] + ["lecturer", "panel"]})
    if "student_id" not in prev.columns or "examiner" not in prev.columns:
        raise ValueError("FYP1 examiner list needs the columns: Student ID, Examiner.")
    prev = prev[prev["examiner"].notna()].copy()
    prev["student_id"] = prev["student_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    prev["examiner"] = prev["examiner"].astype(str).str.strip()
    lookup = dict(zip(prev["student_id"], prev["examiner"]))
    students = students.copy()
    empty = students["examiner"] == ""
    found = students["student_id"].map(lookup)
    fill = empty & found.notna()
    students.loc[fill, "examiner"] = found[fill]
    info = {"in_list": len(lookup), "applied": int(fill.sum()),
            "not_in_students": len(set(lookup) - set(students["student_id"]))}
    return students, info


def clean_lecturers(df: pd.DataFrame, default_max_load: int = DEFAULT_MAX_LOAD) -> pd.DataFrame:
    df = _rename(df, LECTURER_ALIASES)
    missing = [c for c in ("lecturer", "expertise") if c not in df.columns]
    if missing:
        raise ValueError(f"Lecturer file is missing column(s): {missing}. "
                         f"Required: lecturer, expertise.")
    df = df[df["lecturer"].notna()].copy()
    if "max_load" not in df.columns:
        df["max_load"] = default_max_load
    df["max_load"] = pd.to_numeric(df["max_load"], errors="coerce").fillna(default_max_load).astype(int)
    df["lecturer"] = df["lecturer"].astype(str).str.strip()
    df["expertise"] = df["expertise"].fillna("").astype(str).str.strip()
    if "teaching_groups" not in df.columns:
        df["teaching_groups"] = ""
    df["teaching_groups"] = df["teaching_groups"].map(lambda s: ", ".join(sorted(parse_groups(s))))
    # same person typed twice -> keep one row, merge the groups they teach
    df["_key"] = df["lecturer"].map(norm_name)
    groups = df.groupby("_key")["teaching_groups"].agg(
        lambda c: ", ".join(sorted(set().union(*(parse_groups(x) for x in c)))))
    df = df.drop_duplicates("_key", keep="first").copy()
    df["teaching_groups"] = df["_key"].map(groups)
    return df[list(LECTURER_ALIASES)].reset_index(drop=True)


def apply_teaching_list(lecturers: pd.DataFrame, teach_raw: pd.DataFrame):
    """
    Merge a separate teaching list (one row per lecturer + group, or several groups in one cell)
    into lecturers['teaching_groups']. Lecturer names are matched with NameResolver.
    Returns (lecturers, info).
    """
    t = _rename(teach_raw, {"lecturer": LECTURER_ALIASES["lecturer"] + ["pensyarah"],
                            "group": ["group", "student_group", "groups", "teaching_groups", "teaching_group",
                                      "kumpulan", "kelas", "class", "group_code"]})
    if "lecturer" not in t.columns or "group" not in t.columns:
        raise ValueError("Teaching list needs the columns: Lecturer, Group.")
    res = NameResolver(lecturers["lecturer"])
    add = [set() for _ in range(len(lecturers))]
    unmatched = set()
    rows = 0
    for name, grp in zip(t["lecturer"], t["group"]):
        if not str(name).strip() or str(name).lower() == "nan":
            continue
        j = res.resolve(name)
        if j < 0:
            unmatched.add(str(name).strip())
            continue
        add[j] |= parse_groups(grp)
        rows += 1
    lecturers = lecturers.copy()
    lecturers["teaching_groups"] = [", ".join(sorted(parse_groups(old) | a))
                                    for old, a in zip(lecturers["teaching_groups"], add)]
    return lecturers, {"rows_used": rows, "unmatched": sorted(unmatched), "name_check": res.report_table()}


def student_text(row) -> str:
    t = row["project_title"]
    d = row.get("project_description", "")
    return f"{t}. {d}".strip() if d else t


# ----------------------------------------------------------------------------
# 2 + 3. SBERT embeddings + cosine similarity
# ----------------------------------------------------------------------------
_MODEL_CACHE: dict = {}


def load_sbert(model_name: str):
    from sentence_transformers import SentenceTransformer  # imported lazily
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def _tfidf_similarity(a_texts, b_texts) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(list(a_texts) + list(b_texts))
    A, B = X[: len(a_texts)], X[len(a_texts):]
    return (A @ B.T).toarray()  # rows are L2-normalised -> dot = cosine


def compute_similarity(student_texts, lecturer_texts, model_name=SBERT_MODELS[0]):
    """Return (S, method). S[i, j] = cosine(student_i, lecturer_j)."""
    if not model_name.upper().startswith("TF-IDF"):
        try:
            model = load_sbert(model_name)
            A = model.encode(list(student_texts), normalize_embeddings=True, show_progress_bar=False)
            B = model.encode(list(lecturer_texts), normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(A @ B.T, dtype=float), f"SBERT ({model_name})"
        except ImportError:
            warnings.warn("sentence-transformers not installed - falling back to TF-IDF.")
    return _tfidf_similarity(student_texts, lecturer_texts), "TF-IDF cosine"


def cosine(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ----------------------------------------------------------------------------
# 4. Optimisation problem
# ----------------------------------------------------------------------------
@dataclass
class Problem:
    S: np.ndarray            # n x m similarity
    sup_idx: np.ndarray      # n, index of supervisor in lecturer list (-1 = not a panel member)
    sup_load: np.ndarray     # m, number of students each lecturer supervises
    max_load: np.ndarray     # m, max total workload
    capacity: np.ndarray     # m, max number of students each lecturer may examine
    lower: np.ndarray        # m, min number of students each lecturer must examine (load band)
    fairness_weight: float
    domain: list = field(default_factory=list)   # allowed examiners per student, best first
    D: np.ndarray = None     # padded domain matrix  n x m
    dlen: np.ndarray = None  # domain sizes
    rank: np.ndarray = None  # n x m, rank of lecturer j for student i (-1 = not allowed)
    warnings: list = field(default_factory=list)
    band: tuple | None = None  # (L_low, L_high) workload band actually used, None = no band
    fixed: np.ndarray = None   # n, locked examiner index (-1 = free to optimise)
    name_check: pd.DataFrame = None  # how SV / Examiner names were matched to the lecturer list
    forbid: np.ndarray = None        # n x m, lecturer j teaches student i's group
    rule_check: pd.DataFrame = None  # teaching-rule conflicts found in the input

    @property
    def n(self):
        return self.S.shape[0]

    @property
    def m(self):
        return self.S.shape[1]


def build_problem(students: pd.DataFrame, lecturers: pd.DataFrame, S: np.ndarray,
                  fairness_weight: float = 0.5, spread: int | None = 1,
                  teaching_rule: str = "reassign") -> Problem:
    """
    teaching_rule : what to do when a kept FYP1 examiner now TEACHES the student's group.
             "reassign" (default) = follow the teaching rule and choose a new examiner;
             "keep" = keep the FYP1 examiner anyway.
             New examiners are never chosen from lecturers who teach the student's group.
    spread : workload band around the fair share.
             fair share T = (total supervision + number of students) / number of lecturers
             every lecturer must end with  floor(T) - spread <= L_j <= ceil(T) + spread
             (never above their max_load). None = no band, only max_load.
             If the band is impossible it is widened automatically (with a warning).
    """
    n, m = S.shape
    resolver = NameResolver(lecturers["lecturer"])
    sup_idx = np.array([resolver.resolve(s) for s in students["supervisor"]], dtype=int)
    warns = []
    unknown = sorted({s for s, k in zip(students["supervisor"], sup_idx) if k < 0 and str(s).strip()})
    if unknown:
        warns.append(f"Supervisor name(s) not matched to the lecturer list (their supervision load is not "
                     f"counted): {', '.join(unknown)}. See the name-matching check.")
    sup_load = np.bincount(sup_idx[sup_idx >= 0], minlength=m)
    max_load = lecturers["max_load"].to_numpy(dtype=int)
    capacity = np.maximum(max_load - sup_load, 0)
    for j in np.where(sup_load > max_load)[0]:
        warns.append(f"{lecturers['lecturer'][j]} already supervises {sup_load[j]} students "
                     f"(> max load {max_load[j]}); they will not be given any examining.")

    # --- examiners that are already fixed (FYP2 keeps the FYP1 examiner)
    ex_col = students["examiner"] if "examiner" in students.columns else pd.Series([""] * n)
    fixed = np.array([resolver.resolve(e) for e in ex_col], dtype=int)
    unknown_ex = sorted({e for e, k in zip(ex_col, fixed) if str(e).strip() and k < 0})
    if unknown_ex:
        warns.append(f"Examiner name(s) not matched to the lecturer list, so these students get a new "
                     f"examiner: {', '.join(unknown_ex)}. See the name-matching check.")
    n_check = sum(1 for v in resolver.report.values() if v[0] and "check" in v[1])
    if n_check:
        warns.append(f"{n_check} lecturer name(s) were matched by short form or similar spelling. "
                     f"Please confirm them in the name-matching check.")
    clash = int(((fixed >= 0) & (fixed == sup_idx)).sum())
    if clash:
        warns.append(f"{clash} student(s) have the same person as SV and fixed examiner; kept as given.")
    # --- teaching rule: a lecturer who TEACHES a group may not examine students of that group
    names = lecturers["lecturer"].tolist()
    teach = ([parse_groups(g) for g in lecturers["teaching_groups"]] if "teaching_groups" in lecturers.columns
             else [set() for _ in range(m)])
    grp = (students["student_group"].map(group_key).to_numpy() if "student_group" in students.columns
           else np.array([""] * n))
    forbid = np.zeros((n, m), dtype=bool)
    for j, gs in enumerate(teach):
        if gs:
            forbid[:, j] = np.isin(grp, list(gs)) & (grp != "")
    rule_rows = []
    had_examiner = fixed >= 0
    for i in range(n):
        sid, sname = students["student_id"].iat[i], students["name"].iat[i]
        g = students["student_group"].iat[i] if "student_group" in students.columns else ""
        if sup_idx[i] >= 0 and forbid[i, sup_idx[i]]:
            rule_rows.append({"student_id": sid, "name": sname, "student_group": g, "lecturer": names[sup_idx[i]],
                              "issue": "SV teaches this group", "action": "Cannot change SV - please review"})
        if fixed[i] >= 0 and forbid[i, fixed[i]]:
            if teaching_rule == "keep":
                act = "Kept FYP1 examiner (rule overridden)"
            else:
                act = "FYP1 examiner replaced by a new examiner"
            rule_rows.append({"student_id": sid, "name": sname, "student_group": g, "lecturer": names[fixed[i]],
                              "issue": "Kept FYP1 examiner teaches this group", "action": act})
            if teaching_rule != "keep":
                fixed[i] = -1
    n_sv = sum(r["issue"].startswith("SV") for r in rule_rows)
    n_ex = len(rule_rows) - n_sv
    if n_sv:
        warns.append(f"{n_sv} student(s) have an SV who teaches their group. The SV cannot be changed by "
                     f"this system; see the teaching-rule check.")
    if n_ex:
        warns.append(f"{n_ex} FYP2 student(s) had an FYP1 examiner who teaches their group now: "
                     + ("kept as FYP1 examiner." if teaching_rule == "keep" else "a new examiner was chosen."))

    if "fyp_level" in students.columns:
        free_fyp2 = int(((students["fyp_level"].to_numpy() == "FYP2") & ~had_examiner).sum())
        if free_fyp2:
            warns.append(f"{free_fyp2} FYP2 student(s) have no FYP1 examiner on record; "
                         f"they will be given a new examiner.")
    fixed_count = np.bincount(fixed[fixed >= 0], minlength=m)
    for j in np.where(fixed_count > capacity)[0]:
        warns.append(f"{lecturers['lecturer'][j]}: supervising {sup_load[j]} + {fixed_count[j]} fixed FYP2 "
                     f"examinations = {sup_load[j] + fixed_count[j]} > max load {max_load[j]}. "
                     f"Kept, but no new students will be added.")
    capacity = np.maximum(capacity, fixed_count)

    if capacity.sum() < n:
        warns.append(f"Not enough examiner capacity: {n} students need an examiner but only "
                     f"{capacity.sum()} slots remain. Increase max load or add lecturers.")

    lower, band = np.zeros(m, dtype=int), None
    if spread is not None and capacity.sum() >= n:
        T = (sup_load.sum() + n) / m
        s = int(spread)
        while True:
            lo_L, hi_L = int(np.floor(T)) - s, int(np.ceil(T)) + s
            hi = np.maximum(np.minimum(capacity, np.maximum(hi_L - sup_load, 0)), fixed_count)
            lo = np.minimum(np.maximum(lo_L - sup_load, 0), hi)
            if np.maximum(lo, fixed_count).sum() <= n <= hi.sum():
                break
            s += 1
        if s != int(spread):
            warns.append(f"Workload band ±{spread} is not possible with this data; widened to ±{s}.")
        capacity, lower, band = hi, lo, (lo_L, hi_L)

    domain, D, rank = [], np.zeros((n, m), dtype=int), -np.ones((n, m), dtype=int)
    dlen = np.zeros(n, dtype=int)
    for i in range(n):
        if fixed[i] >= 0:
            order = [int(fixed[i])]          # locked: only one possible examiner
        else:
            # not the supervisor, and not someone who teaches the student's group
            order = [j for j in np.argsort(-S[i]) if j != sup_idx[i] and not forbid[i, j]]
            if not order:
                order = [j for j in np.argsort(-S[i]) if j != sup_idx[i]]
                warns.append(f"{students['name'].iat[i]}: every lecturer teaches group {grp[i]}; "
                             f"teaching rule ignored for this student.")
        domain.append(np.array(order, dtype=int))
        dlen[i] = len(order)
        D[i, : len(order)] = order
        rank[i, order] = np.arange(len(order))
    rule_check = pd.DataFrame(rule_rows, columns=["student_id", "name", "student_group", "lecturer",
                                                  "issue", "action"])
    return Problem(S, sup_idx, sup_load, max_load, capacity, lower, float(fairness_weight),
                   domain, D, dlen, rank, warns, band, fixed, resolver.report_table(), forbid, rule_check)


def evaluate(prob: Problem, a: np.ndarray):
    """Return dict with fitness (maximise), total similarity, load gap, violations."""
    sim = float(prob.S[np.arange(prob.n), a].sum())
    exam = np.bincount(a, minlength=prob.m)
    load = prob.sup_load + exam
    overflow = int(np.maximum(exam - prob.capacity, 0).sum() + np.maximum(prob.lower - exam, 0).sum())
    gap = int(load.max() - load.min())
    fitness = sim - prob.fairness_weight * gap - OVERFLOW_PENALTY * overflow
    return {"fitness": fitness, "similarity": sim, "gap": gap, "overflow": overflow,
            "L_max": int(load.max()), "L_min": int(load.min())}


def repair(prob: Problem, a: np.ndarray) -> np.ndarray:
    """
    Make a harmony feasible with the smallest loss of matching score:
      1. examiners above their maximum give away students to the best free alternative
      2. examiners below their minimum (workload band) take students from others
    """
    a = a.copy()
    S, allowed = prob.S, prob.rank >= 0
    exam = np.bincount(a, minlength=prob.m)
    # 1. overflow
    for j in np.where(exam > prob.capacity)[0]:
        while exam[j] > prob.capacity[j]:
            idx = np.where(a == j)[0]
            free = exam < prob.capacity
            free[j] = False
            cand = np.where(allowed[idx] & free, S[idx], -np.inf)
            k_best = cand.argmax(axis=1)
            gain = cand[np.arange(len(idx)), k_best]
            if not np.isfinite(gain).any():
                break  # cannot repair (not enough capacity)
            r = int(gain.argmax())  # smallest loss = largest new score - same old score
            i, k = idx[r], k_best[r]
            a[i] = k
            exam[j] -= 1
            exam[k] += 1
    # 2. underflow
    rows = np.arange(prob.n)
    for k in np.where(exam < prob.lower)[0]:
        while exam[k] < prob.lower[k]:
            donor_ok = (exam[a] > prob.lower[a]) & (a != k) & allowed[:, k]
            if not donor_ok.any():
                break
            loss = np.where(donor_ok, S[rows, a] - S[:, k], np.inf)
            i = int(loss.argmin())
            exam[a[i]] -= 1
            a[i] = k
            exam[k] += 1
    return a


def local_search(prob: Problem, a: np.ndarray, max_rounds: int | None = None) -> np.ndarray:
    """
    Hill-climbing polish used inside Harmony Search (hybrid HS).
      swap     : exchange the examiners of two students (workloads unchanged)
      relocate : give a student to another examiner with free room
    Only moves that respect all constraints and increase Z are accepted.
    """
    a = a.copy()
    n, rows = prob.n, np.arange(prob.n)
    S, allowed = prob.S, prob.rank >= 0
    best_f = evaluate(prob, a)["fitness"]
    for _ in range(max_rounds or 2 * n):
        improved = False
        cur = S[rows, a]
        # --- best swap
        X = S[:, a]                                   # X[i, i2] = S[i, a[i2]]
        ok = allowed[:, a]
        G = np.where(ok & ok.T, X + X.T - cur[:, None] - cur[None, :], -np.inf)
        i, i2 = np.unravel_index(int(G.argmax()), G.shape)
        if G[i, i2] > 1e-12:
            a[i], a[i2] = a[i2], a[i]
            best_f += G[i, i2]
            improved = True
        # --- best relocate (checked with the full objective because it changes workloads)
        exam = np.bincount(a, minlength=prob.m)
        R = np.where(allowed & (exam < prob.capacity)[None, :] & (exam[a] > prob.lower[a])[:, None],
                     S - S[rows, a][:, None], -np.inf)
        R[rows, a] = -np.inf
        i, k = np.unravel_index(int(R.argmax()), R.shape)
        if np.isfinite(R[i, k]):
            old = a[i]
            a[i] = k
            f = evaluate(prob, a)["fitness"]
            if f > best_f + 1e-12:
                best_f, improved = f, True
            else:
                a[i] = old
        # --- leveling chain (only when nothing else helps)
        if not improved and prob.fairness_weight > 0:
            b, f = _leveling_chain(prob, a)
            if f > best_f + 1e-12:
                a, best_f, improved = b, f, True
        if not improved:
            break
    return a


def _leveling_chain(prob: Problem, a: np.ndarray, max_moves: int = 50):
    """Repeatedly move the cheapest student from a busiest to a least-busy lecturer;
    return the best prefix of that chain. Needed because L_max - L_min only drops
    after several single moves."""
    b = a.copy()
    rows = np.arange(prob.n)
    allowed = prob.rank >= 0
    best_b, best_f = a.copy(), evaluate(prob, a)["fitness"]
    for _ in range(max_moves):
        exam = np.bincount(b, minlength=prob.m)
        load = prob.sup_load + exam
        if load.max() - load.min() < 2:
            break
        src = (load == load.max()) & (exam > prob.lower)
        dst = (load == load.min()) & (exam < prob.capacity)
        if not src.any() or not dst.any():
            break
        L = np.where(allowed & dst[None, :] & src[b][:, None], prob.S[rows, b][:, None] - prob.S, np.inf)
        i, k = np.unravel_index(int(L.argmin()), L.shape)
        if not np.isfinite(L[i, k]):
            break
        b[i] = k
        f = evaluate(prob, b)["fitness"]
        if f > best_f + 1e-12:
            best_b, best_f = b.copy(), f
    return best_b, best_f


def greedy_assignment(prob: Problem) -> np.ndarray:
    """Everyone gets their best non-supervisor match, then repair capacity."""
    return repair(prob, prob.D[:, 0].copy())


# ----------------------------------------------------------------------------
# 5. Harmony Search
# ----------------------------------------------------------------------------
@dataclass
class HSResult:
    assignment: np.ndarray
    metrics: dict
    history: list
    runtime: float
    method: str = "Harmony Search"


def harmony_search(prob: Problem, hms: int = 20, hmcr: float = 0.90, par: float = 0.30,
                   bandwidth: int = 2, max_iter: int = 2000, seed: int = 42,
                   seed_greedy: bool = True, ls_rate: float = 0.1, ls_rounds: int | None = None,
                   progress=None) -> HSResult:
    """
    Harmony   : integer vector a, a[i] = examiner index for student i
    HMCR      : prob. of taking a value from Harmony Memory (else random)
    PAR       : prob. of pitch-adjusting a memory value
                (move to a neighbouring candidate in the student's ranked list,
                 within +/- bandwidth ranks)
    Every new harmony is built so that capacity is never exceeded (and repaired
    for the minimum of the workload band), then replaces the worst harmony in
    memory if it is better.
    ls_rate   : fraction of new harmonies polished by local_search (hybrid HS);
                0 = classic HS. The final best harmony is always polished fully.
    ls_rounds : max improving moves per local search inside the loop (None = until no
                improving move is left).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = prob.n
    rows = np.arange(n)
    dom = [d.tolist() for d in prob.domain]
    cap = prob.capacity.tolist()
    need_lower_fix = bool(prob.lower.any())

    def build(ranks):
        """Turn chosen candidate ranks into a harmony that never exceeds capacity.
        Students are placed in random order; if the chosen examiner is already full,
        the student gets their best examiner that still has room."""
        ranks = ranks.tolist()
        exam = [0] * prob.m
        out = [0] * n
        broken = False
        for i in rng.permutation(n).tolist():
            k = dom[i][ranks[i]]
            if exam[k] >= cap[k]:
                for k2 in dom[i]:
                    if exam[k2] < cap[k2]:
                        k = k2
                        break
                else:
                    broken = True
            exam[k] += 1
            out[i] = k
        a = np.array(out)
        if broken or need_lower_fix:
            a = repair(prob, a)
        return a

    # --- initialise harmony memory: (optional) greedy + random harmonies
    HM = []
    if seed_greedy:
        HM.append(greedy_assignment(prob))
    while len(HM) < hms:
        HM.append(build(np.floor(rng.random(n) * prob.dlen).astype(int)))
    HM = np.array(HM)
    fit = np.array([evaluate(prob, h)["fitness"] for h in HM])
    history = [float(fit.max())]
    seen = {h.tobytes() for h in HM}

    step = max(1, max_iter // 100)
    for it in range(max_iter):
        # --- improvise: choose a candidate rank for every student
        use_mem = rng.random(n) < hmcr
        r = prob.rank[rows, HM[rng.integers(hms, size=n), rows]]       # memory consideration
        adj = use_mem & (rng.random(n) < par)                          # pitch adjustment
        r[adj] += rng.integers(-bandwidth, bandwidth + 1, size=int(adj.sum()))
        rnd = ~use_mem                                                 # random selection
        r[rnd] = np.floor(rng.random(int(rnd.sum())) * prob.dlen[rnd]).astype(int)
        r = np.clip(r, 0, prob.dlen - 1)

        new = build(r)
        if ls_rate > 0 and rng.random() < ls_rate:
            new = local_search(prob, new, max_rounds=ls_rounds)
        key = new.tobytes()
        if key not in seen:
            f = evaluate(prob, new)["fitness"]
            worst = int(fit.argmin())
            if f > fit[worst]:
                seen.discard(HM[worst].tobytes())
                HM[worst], fit[worst] = new, f
                seen.add(key)
        history.append(float(fit.max()))
        if progress and it % step == 0:
            progress(it / max_iter)

    best = local_search(prob, HM[int(fit.argmax())])
    history.append(max(history[-1], evaluate(prob, best)["fitness"]))
    if progress:
        progress(1.0)
    return HSResult(best, evaluate(prob, best), history, time.time() - t0)


# ----------------------------------------------------------------------------
# 6. Optional: CP-SAT exact solver (benchmark, needs `ortools`)
# ----------------------------------------------------------------------------
def solve_cpsat(prob: Problem, time_limit: float = 30.0, scale: int = 1000) -> HSResult | None:
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    t0 = time.time()
    mdl = cp_model.CpModel()
    x = {(i, j): mdl.NewBoolVar(f"x_{i}_{j}") for i in range(prob.n) for j in prob.domain[i]}
    for i in range(prob.n):
        mdl.AddExactlyOne(x[i, j] for j in prob.domain[i])
    L = []
    for j in range(prob.m):
        exam = sum(x[i, j] for i in range(prob.n) if (i, j) in x)
        mdl.Add(exam <= int(prob.capacity[j]))
        mdl.Add(exam >= int(prob.lower[j]))
        Lj = mdl.NewIntVar(0, 10_000, f"L_{j}")
        mdl.Add(Lj == int(prob.sup_load[j]) + exam)
        L.append(Lj)
    Lmax, Lmin = mdl.NewIntVar(0, 10_000, "Lmax"), mdl.NewIntVar(0, 10_000, "Lmin")
    mdl.AddMaxEquality(Lmax, L)
    mdl.AddMinEquality(Lmin, L)
    mdl.Maximize(sum(int(round(prob.S[i, j] * scale)) * v for (i, j), v in x.items())
                 - int(round(prob.fairness_weight * scale)) * (Lmax - Lmin))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = 8
    status = solver.Solve(mdl)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    a = np.array([next(j for j in prob.domain[i] if solver.Value(x[i, j])) for i in range(prob.n)])
    label = "CP-SAT (optimal)" if status == cp_model.OPTIMAL else "CP-SAT (time limit, feasible)"
    return HSResult(a, evaluate(prob, a), [], time.time() - t0, label)


# ----------------------------------------------------------------------------
# 7. Output tables + Excel export
# ----------------------------------------------------------------------------
def display_name(s) -> str:
    """Standard way a lecturer name is written in output files: single spaces, ALL CAPITALS."""
    return re.sub(r"\s+", " ", str(s).replace(" ", " ")).strip().upper()


def official_names(lecturers) -> np.ndarray:
    return np.array([display_name(x) for x in lecturers["lecturer"]], dtype=object)


def sv_display(students, lecturers, prob: Problem) -> np.ndarray:
    """SV written exactly as in the lecturer list (upper case); unmatched SV kept as typed, upper case."""
    names = official_names(lecturers)
    return np.array([names[k] if k >= 0 else display_name(s)
                     for s, k in zip(students["supervisor"], prob.sup_idx)], dtype=object)


def assignment_table(students, lecturers, prob: Problem, a) -> pd.DataFrame:
    names = official_names(lecturers)
    rows = np.arange(prob.n)
    S_free = prob.S.copy()                       # best match ignoring locks (only SV excluded)
    has_sv = prob.sup_idx >= 0
    S_free[rows[has_sv], prob.sup_idx[has_sv]] = -np.inf
    if prob.forbid is not None:
        S_free[prob.forbid] = -np.inf               # teaches the student's group
    S_free[~np.isfinite(S_free).any(axis=1)] = prob.S[~np.isfinite(S_free).any(axis=1)]
    best = S_free.argmax(axis=1)
    locked = prob.fixed >= 0 if prob.fixed is not None else np.zeros(prob.n, bool)
    df = students[["student_id", "name", "student_group", "fyp_level", "project_title"]].copy()
    df["supervisor"] = sv_display(students, lecturers, prob)
    df["examiner"] = names[a]
    df["examiner_status"] = np.where(locked, "Kept from FYP1", "Assigned by optimiser")
    df["matching_score"] = prob.S[rows, a].round(4)
    # 1 = best possible examiner for this project (supervisor excluded)
    df["examiner_rank"] = (S_free > prob.S[rows, a][:, None]).sum(axis=1) + 1
    df["best_possible_examiner"] = names[best]
    df["best_possible_score"] = prob.S[rows, best].round(4)
    return df


def workload_table(students, lecturers, prob: Problem, a) -> pd.DataFrame:
    m = prob.m
    lv = students["fyp_level"].to_numpy()
    out = pd.DataFrame({"lecturer": official_names(lecturers)})
    for lvl in sorted(set(lv)):
        k = prob.sup_idx[(lv == lvl) & (prob.sup_idx >= 0)]
        out[f"supervise_{lvl}"] = np.bincount(k, minlength=m)
    for lvl in sorted(set(lv)):
        out[f"examine_{lvl}"] = np.bincount(a[lv == lvl], minlength=m)
    out["total_supervise"] = prob.sup_load
    out["total_examine"] = np.bincount(a, minlength=m)
    out["total_workload"] = out["total_supervise"] + out["total_examine"]
    out["max_load"] = prob.max_load
    out["remaining"] = out["max_load"] - out["total_workload"]
    out["avg_matching_score"] = [round(float(prob.S[a == j, j].mean()), 4) if (a == j).any() else None
                                 for j in range(m)]
    return out


def similarity_table(students, lecturers, S) -> pd.DataFrame:
    df = pd.DataFrame(S.round(4), columns=lecturers["lecturer"])
    df.insert(0, "project_title", students["project_title"].values)
    df.insert(0, "name", students["name"].values)
    df.insert(0, "student_id", students["student_id"].values)
    return df


def summary_table(results: dict, method: str, n_students: int, n_lect: int,
                  band: tuple | None = None) -> pd.DataFrame:
    rows = [("Students", n_students), ("Lecturers", n_lect), ("Similarity method", method),
            ("Workload band (L_low - L_high)", f"{band[0]} - {band[1]}" if band else "none (max load only)")]
    for name, r in results.items():
        m = r.metrics
        rows += [(f"[{name}] objective Z", round(m["fitness"], 4)),
                 (f"[{name}] total matching score", round(m["similarity"], 4)),
                 (f"[{name}] average matching score", round(m["similarity"] / n_students, 4)),
                 (f"[{name}] workload L_max / L_min", f"{m['L_max']} / {m['L_min']}"),
                 (f"[{name}] fairness gap L_max - L_min", m["gap"]),
                 (f"[{name}] capacity violations", m["overflow"]),
                 (f"[{name}] runtime (s)", round(r.runtime, 2))]
    return pd.DataFrame(rows, columns=["item", "value"])


def export_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            ws.freeze_panes = "A2"
    return buf.getvalue()


def _safe_sheet(name: str, used: set) -> str:
    s = re.sub(r"[\[\]:*?/\\']", "_", name).strip()[:31] or "SHEET"
    base, k = s, 2
    while s.upper() in used:
        suf = f"_{k}"
        s, k = base[:31 - len(suf)] + suf, k + 1
    used.add(s.upper())
    return s


def export_official_workbook(students, lecturers, prob: Problem, a,
                             course_codes: dict | None = None) -> bytes:
    """
    Faculty-style workbook (same layout as the CSP600/CSP650 student list):
      SUPERVISOR          official lecturer names in CAPITALS (the dropdown list) + live workload formulas
      <COURSE>_<GROUP>    one sheet per group: No | Student ID | Student Name | Supervisor Name |
                          Examiner Name | Proposed Title | Check | ...   (SV & Examiner are dropdowns)
      ALL                 every student, linked to the group sheets (edit in the group sheets)
    Change an SV/Examiner with the dropdown and the SUPERVISOR counts update by themselves.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.formatting.rule import FormulaRule

    course_codes = {"FYP1": "CSP600", "FYP2": "CSP650", **(course_codes or {})}
    names = official_names(lecturers)
    sv = sv_display(students, lecturers, prob)
    ex = names[a]
    locked = prob.fixed >= 0 if prob.fixed is not None else np.zeros(prob.n, bool)
    score = prob.S[np.arange(prob.n), a]

    # dropdown list = lecturer list + any SV typed that is not in the lecturer list
    extra = sorted({s for s, k in zip(sv, prob.sup_idx) if k < 0 and s})
    list_names = list(names) + extra

    FONT = "Arial Narrow"
    head_font = Font(name=FONT, bold=True, size=11)
    body_font = Font(name=FONT, size=11)
    head_fill = PatternFill("solid", fgColor="EFEFEF")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    red_fill = PatternFill("solid", fgColor="F8CBAD")

    wb = Workbook()
    ws_sv = wb.active
    ws_sv.title = "SUPERVISOR"
    used = {"SUPERVISOR", "ALL"}
    last = len(list_names) + 1
    list_ref = f"SUPERVISOR!$A$2:$A${last}"

    def style_header(ws, widths):
        for c in ws[1]:
            c.font, c.fill, c.border = head_font, head_fill, border
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "A2"

    def dropdown(ws, rng):
        dv = DataValidation(type="list", formula1=list_ref, allow_blank=True, showDropDown=False)
        dv.error, dv.errorTitle = "Choose a name from the SUPERVISOR list.", "Not in lecturer list"
        dv.prompt, dv.promptTitle = "Pick from the list", "Lecturer"
        dv.showErrorMessage, dv.showInputMessage = True, False
        ws.add_data_validation(dv)
        dv.add(rng)

    # ---- one sheet per course + group
    lv = students["fyp_level"].to_numpy()
    grp = students["student_group"].replace("", "NO_GROUP").to_numpy()
    sheets_by_level = {}
    group_rows = {}            # student index -> (sheet name, row)
    order = sorted(set(zip(lv, grp)), key=lambda t: (t[0], t[1]))
    for level, g in order:
        code = course_codes.get(level, level)
        sname = _safe_sheet(f"{code}_{g}", used)
        sheets_by_level.setdefault(level, []).append(sname)
        ws = wb.create_sheet(sname)
        ws.append(["No", "Student ID", "Student Name", "Supervisor Name", "Examiner Name", "Proposed Title",
                   "Check", "Examiner Status", "Matching Score"])
        idx = [i for i in range(prob.n) if lv[i] == level and grp[i] == g]
        for r, i in enumerate(idx, start=2):
            ws.append([r - 1, students["student_id"].iat[i], students["name"].iat[i], sv[i], ex[i],
                       students["project_title"].iat[i],
                       f'=IF(D{r}="","",IF(D{r}=E{r},"SAME PERSON","OK"))',
                       "Kept from FYP1" if locked[i] else "Assigned by system", round(float(score[i]), 4)])
            group_rows[i] = (sname, r)
        n_last = max(len(idx) + 1, 2)
        for row in ws.iter_rows(min_row=2, max_row=n_last, max_col=9):
            for c in row:
                c.font, c.border = body_font, border
                c.alignment = Alignment(vertical="top", wrap_text=c.column in (3, 4, 5, 6))
        ws.cell(row=1, column=2).number_format = "@"
        for r in range(2, n_last + 1):
            ws.cell(row=r, column=2).number_format = "@"
        style_header(ws, {"A": 6, "B": 14, "C": 42, "D": 48, "E": 48, "F": 70, "G": 13, "H": 18, "I": 10})
        dropdown(ws, f"D2:E{max(n_last, 200)}")          # room for students added later
        ws.conditional_formatting.add(f"G2:G{max(n_last, 200)}",
                                      FormulaRule(formula=[f'G2="SAME PERSON"'], fill=red_fill))

    # ---- SUPERVISOR sheet with live counts
    def countif(level, col, r):
        parts = [f"COUNTIF('{s}'!${col}:${col},$A{r})" for s in sheets_by_level.get(level, [])]
        return f"=SUM({','.join(parts)})" if parts else 0

    c1, c2 = course_codes["FYP1"], course_codes["FYP2"]
    ws_sv.append(["SV NAME", "Quota", f"SV Current Assigned ({c1})", f"Examiner Current Assigned ({c1})",
                  f"SV Current Assigned ({c2})", f"Examiner Current Assigned ({c2})", "Total Workload",
                  "Availability Count", "Availability", "Teaching Groups", "In Lecturer File"])
    quota = list(prob.max_load) + [""] * len(extra)
    teach = list(lecturers["teaching_groups"]) if "teaching_groups" in lecturers.columns else [""] * len(names)
    teach += [""] * len(extra)
    for k, nm in enumerate(list_names):
        r = k + 2
        ws_sv.append([nm, quota[k], countif("FYP1", "D", r), countif("FYP1", "E", r), countif("FYP2", "D", r),
                      countif("FYP2", "E", r), f"=SUM(C{r}:F{r})", f'=IF(B{r}="","",B{r}-G{r})',
                      f'=IF(B{r}="","",IF(G{r}>=B{r},"Full","Available"))', teach[k],
                      "YES" if k < len(names) else "NO - add to lecturer file"])
    for row in ws_sv.iter_rows(min_row=2, max_row=last, max_col=11):
        for c in row:
            c.font, c.border = body_font, border
    style_header(ws_sv, {"A": 50, "B": 8, "C": 16, "D": 18, "E": 16, "F": 18, "G": 12, "H": 12, "I": 12,
                         "J": 24, "K": 22})
    ws_sv.conditional_formatting.add(f"I2:I{last}", FormulaRule(formula=['I2="Full"'], fill=red_fill))

    # ---- ALL sheet, linked to the group sheets
    ws_all = wb.create_sheet("ALL", 1)
    ws_all.append(["No", "Student ID", "Student Name", "Supervisor Name", "Examiner Name", "Proposed Title",
                   "Group", "FYP Level", "Check"])
    r = 2
    for level, g in order:
        for i in [i for i in range(prob.n) if lv[i] == level and grp[i] == g]:
            sname, gr = group_rows[i]
            ref = lambda col: f"=IF('{sname}'!{col}{gr}=\"\",\"\",'{sname}'!{col}{gr})"
            ws_all.append([r - 1, ref("B"), ref("C"), ref("D"), ref("E"), ref("F"), g, level, ref("G")])
            r += 1
    for row in ws_all.iter_rows(min_row=2, max_row=max(r - 1, 2), max_col=9):
        for c in row:
            c.font, c.border = body_font, border
    style_header(ws_all, {"A": 6, "B": 14, "C": 42, "D": 48, "E": 48, "F": 70, "G": 13, "H": 10, "I": 13})
    ws_all.conditional_formatting.add(f"I2:I{max(r, 3)}", FormulaRule(formula=['I2="SAME PERSON"'], fill=red_fill))
    ws_all["K1"] = "Edit names in the group sheets; this sheet updates automatically."
    ws_all["K1"].font = Font(name=FONT, italic=True, color="808080")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# 8. Presentation scheduling: room + time slot for every student (morning only)
# ----------------------------------------------------------------------------
#   Hard : the examiner hears the presentation -> every examiner sits in ONE room for a
#          continuous run of their students, so an examiner is never in two places at once.
#   Soft : the SV also attends. An SV cannot attend while examining in another room
#          (examiner duty comes first) or while another of their students presents.
#          Simulated annealing reorders students and examiner runs and moves runs between rooms
#          to maximise the number of presentations the SV can attend.
MORNING_LATEST_END = 13 * 60          # sessions are morning only: must end by 1.00 pm


def _to_min(t) -> int:
    """'8:30', '8.30', '08:30', '12.15', '1.00pm', datetime.time -> minutes after midnight."""
    if hasattr(t, "hour"):
        return int(t.hour) * 60 + int(t.minute)
    s = str(t).strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d{1,2})(?:[:.h](\d{2}))?(am|pm)?", s)
    if not m:
        raise ValueError(f"Cannot read the time '{t}'. Use e.g. 8:30 or 12:15.")
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3) == "pm" and h < 12:
        h += 12
    return h * 60 + mi


def _fmt_time(mins: int) -> str:
    """510 -> '8.30' (same style as the faculty room list)."""
    h, m = divmod(int(mins), 60)
    return f"{h if h <= 12 else h - 12}.{m:02d}"


def parse_rooms(text) -> list:
    """'BK1-BK14', 'BK1-14', 'BK1, BK2, Lab 3', or a number '10' -> list of room names (CAPITALS)."""
    s = str(text).strip()
    if re.fullmatch(r"\d+", s):
        return [f"ROOM {i}" for i in range(1, int(s) + 1)]
    rooms = []
    for part in re.split(r"[,;\n]+", s):
        p = part.strip()
        if not p:
            continue
        m = re.fullmatch(r"(\D*?)(\d+)\s*-\s*(\D*?)(\d+)", p)
        if m and (not m.group(3).strip() or m.group(3).strip().upper() == m.group(1).strip().upper()):
            a, b = int(m.group(2)), int(m.group(4))
            if a <= b and b - a < 200:
                rooms += [f"{m.group(1)}{i}" for i in range(a, b + 1)]
                continue
        rooms.append(p)
    out, seen = [], set()
    for r in rooms:
        r = re.sub(r"\s+", " ", r).strip().upper()
        if r and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def read_assigned_list(file, course_codes: dict | None = None) -> pd.DataFrame:
    """
    Read a student list that already has SV and Examiner (e.g. the faculty-format workbook made by
    this app, after editing it in Excel, or a CSV/Excel with the student template columns).
    In a workbook, every sheet with Student Name + Examiner Name columns is used; the group and
    FYP level are taken from sheet names like CSP600_CDCS2305A when there is no column for them.
    """
    codes = {"FYP1": "CSP600", "FYP2": "CSP650", **(course_codes or {})}
    inv = {str(v).upper(): k for k, v in codes.items()}
    name = getattr(file, "name", str(file)).lower()
    frames = []
    if name.endswith((".xlsx", ".xls")):
        book = pd.read_excel(file, sheet_name=None, dtype=str)
        for pass_all in (False, True):            # group sheets first; the ALL sheet as fallback
            for sname, d in book.items():
                u = sname.strip().upper()
                if u == "SUPERVISOR" or (u == "ALL") != pass_all:
                    continue
                d = _rename(d, STUDENT_ALIASES)
                if not {"name", "examiner"} <= set(d.columns):
                    continue
                parts = re.split(r"[_ ]", u, maxsplit=1)
                course = inv.get(parts[0]) if len(parts) == 2 else None    # e.g. CSP600_CDCS2305A
                if "student_group" not in d.columns:
                    d["student_group"] = parts[1] if course else ""
                if "fyp_level" not in d.columns:
                    d["fyp_level"] = course or "FYP1"
                frames.append(d)
            if frames:
                break
    else:
        frames = [_rename(read_table(file), STUDENT_ALIASES)]
    if not frames:
        raise ValueError("No sheet with student names and an Examiner column was found.")
    df = pd.concat(frames, ignore_index=True)
    for c in ("name", "supervisor", "examiner"):
        if c not in df.columns:
            raise ValueError("The list needs columns for Student Name, SV / Supervisor Name and "
                             "Examiner / Examiner Name.")
    for c in ("student_id", "student_group", "fyp_level", "project_title"):
        if c not in df.columns:
            df[c] = ""
    for c in ("student_id", "name", "student_group", "fyp_level", "project_title", "supervisor", "examiner"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    df["student_id"] = df["student_id"].str.replace(r"\.0$", "", regex=True)
    df["fyp_level"] = df["fyp_level"].map(_fyp_level)
    df = df[(df["name"] != "") & (df["name"].str.lower() != "nan")]
    return df[["student_id", "name", "student_group", "fyp_level", "project_title", "supervisor",
               "examiner"]].reset_index(drop=True)


@dataclass
class RoomSchedule:
    table: pd.DataFrame            # one row per student: Day, Room, Time, ..., SV Attends, Note
    lecturer_table: pd.DataFrame   # lecturer x time: where each lecturer is
    summary: pd.DataFrame
    rooms: list                    # [(day, room, [(cell, row in table order source)], break_cell)]
    settings: dict
    metrics: dict
    history: list


def schedule_presentations(df: pd.DataFrame, rooms, start="8:30", end="12:15", slot_minutes: int = 15,
                           break_start="10:00", break_minutes: int = 30, break_flex: int = 45,
                           days: int | None = None, time_limit: float = 5.0, seed: int = 42,
                           progress=None) -> RoomSchedule:
    """
    df needs: student_id, name, student_group, project_title, supervisor, examiner
    (e.g. assignment_table(...) or read_assigned_list(...)).
    rooms: list of room names, or text such as 'BK1-BK14'.
    The break is put where one examiner's run ends, as close as possible to break_start
    (within +- break_flex minutes), like the faculty room list.
    """
    import math
    import random
    from functools import lru_cache
    from itertools import accumulate

    t0 = time.time()
    rooms = parse_rooms(rooms) if isinstance(rooms, str) else [str(r).strip().upper() for r in rooms]
    if not rooms:
        raise ValueError("Give at least one room.")
    s0, e0, b0 = _to_min(start), _to_min(end), _to_min(break_start)
    if e0 > MORNING_LATEST_END:
        raise ValueError("Presentations are morning sessions only: the end time must be 1.00 pm or earlier.")
    slot = int(slot_minutes)
    if e0 - s0 < slot:
        raise ValueError("The end time must be after the start time.")
    G = (e0 - s0) // slot                                    # time cells in a morning
    bcells = int(math.ceil(break_minutes / slot)) if break_minutes else 0
    cap = G - bcells                                         # presentations per room per morning
    if cap < 1:
        raise ValueError("The session is too short for one presentation plus the break.")
    df = df.reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError("No students to schedule.")
    ex = [display_name(x) for x in df["examiner"]]
    sv = [display_name(x) for x in df["supervisor"]]
    no_ex = sum(1 for e in ex if not e)
    if no_ex:
        raise ValueError(f"{no_ex} student(s) have no examiner. Fill in every examiner first.")
    R = len(rooms)

    # ---- examiner runs ("blocks"); a run longer than one morning is split
    by_ex = {}
    order = sorted(range(n), key=lambda i: (df["student_group"].iat[i], df["student_id"].iat[i]))
    for i in order:
        by_ex.setdefault(ex[i], []).append(i)
    blocks = []
    for e, idx in by_ex.items():
        for chunk in np.array_split(np.array(idx), int(math.ceil(len(idx) / cap))):
            blocks.append((e, tuple(int(x) for x in chunk)))

    def pack(nbins, worst_fit):
        loads, bins = [0] * nbins, [[] for _ in range(nbins)]
        for b in sorted(blocks, key=lambda b: -len(b[1])):
            cand = [k for k in range(nbins) if loads[k] + len(b[1]) <= cap]
            if not cand:
                return None
            k = min(cand, key=lambda k: loads[k]) if worst_fit else cand[0]
            bins[k].append(b)
            loads[k] += len(b[1])
        return bins

    d = int(days) if days else max(1, int(math.ceil(n / (R * cap))))
    while True:
        bins = pack(d * R, True) or pack(d * R, False)
        if bins is not None:
            break
        if days:
            raise ValueError(f"{n} students do not fit in {days} morning(s) with {R} rooms "
                             f"({cap} presentations per room per morning). Add rooms or mornings.")
        d += 1
    n_days = d
    nb = n_days * R
    target = (b0 - s0) // slot
    flex = break_flex // slot

    @lru_cache(maxsize=50000)
    def layout(bin_blocks):
        """-> (tuple of (student, cell), break cell or -1)"""
        seq = [i for _, st in bin_blocks for i in st]
        m = len(seq)
        brk = -1
        if bcells and m:
            bounds = list(accumulate(len(st) for _, st in bin_blocks))[:-1]
            ok = [k for k in bounds if abs(k - target) <= flex]
            k = min(ok, key=lambda k: (abs(k - target), k)) if ok else min(max(target, 0), m)
            if 0 < k < m:
                brk = k
        cells = tuple((i, p if brk < 0 or p < brk else p + bcells) for p, i in enumerate(seq))
        return cells, brk

    def where(state):
        pos, busy, hard = {}, {}, 0
        for k, bb in enumerate(state):
            if not bb:
                continue
            day = k // R
            for i, c in layout(bb)[0]:
                pos[i] = (day, c, k)
                key = (ex[i], day, c)
                if key in busy:
                    hard += 1
                else:
                    busy[key] = k
        return pos, busy, hard

    def cost(state):
        pos, busy, hard = where(state)
        missed, taken = [], set()
        for i in range(n):
            s = sv[i]
            if not s:
                continue
            day, c, _ = pos[i]
            key = (s, day, c)
            if key in busy or key in taken:
                missed.append(i)
            else:
                taken.add(key)
        return hard * 1000 + len(missed), missed

    rng = random.Random(seed)
    loads = lambda bb: sum(len(st) for _, st in bb)

    def propose(state, missed):
        new = list(state)
        r = rng.random()
        used = [k for k in range(nb) if state[k]]
        if missed and rng.random() < 0.35:                  # targeted: move a student whose SV is busy
            i = rng.choice(missed)
            for k in used:
                for j, (e, st) in enumerate(state[k]):
                    if i in st:
                        bb = list(state[k])
                        if len(st) > 1:
                            st = list(st)
                            a, b = st.index(i), rng.randrange(len(st))
                            if a == b:
                                return None
                            st[a], st[b] = st[b], st[a]
                            bb[j] = (e, tuple(st))
                        elif len(bb) > 1:
                            j2 = rng.randrange(len(bb))
                            bb[j], bb[j2] = bb[j2], bb[j]
                        else:
                            return None
                        new[k] = tuple(bb)
                        return new
            return None
        if r < 0.40:                                         # reorder students inside a run
            k = rng.choice(used)
            bb = list(state[k])
            j = rng.randrange(len(bb))
            e, st = bb[j]
            if len(st) < 2:
                return None
            st = list(st)
            a, b = rng.sample(range(len(st)), 2)
            st[a], st[b] = st[b], st[a]
            bb[j] = (e, tuple(st))
            new[k] = tuple(bb)
        elif r < 0.60:                                       # reorder runs inside a room
            k = rng.choice(used)
            bb = list(state[k])
            if len(bb) < 2:
                return None
            a, b = rng.sample(range(len(bb)), 2)
            bb[a], bb[b] = bb[b], bb[a]
            new[k] = tuple(bb)
        elif r < 0.80:                                       # move a run to another room / morning
            k = rng.choice(used)
            k2 = rng.randrange(nb)
            if k2 == k:
                return None
            bb = list(state[k])
            j = rng.randrange(len(bb))
            blk = bb.pop(j)
            if loads(state[k2]) + len(blk[1]) > cap:
                return None
            b2 = list(state[k2])
            b2.insert(rng.randrange(len(b2) + 1), blk)
            new[k], new[k2] = tuple(bb), tuple(b2)
        else:                                                # swap two runs between rooms
            k, k2 = rng.choice(used), rng.choice(used)
            if k == k2:
                return None
            bb, b2 = list(state[k]), list(state[k2])
            j, j2 = rng.randrange(len(bb)), rng.randrange(len(b2))
            if (loads(bb) - len(bb[j][1]) + len(b2[j2][1]) > cap or
                    loads(b2) - len(b2[j2][1]) + len(bb[j][1]) > cap):
                return None
            bb[j], b2[j2] = b2[j2], bb[j]
            new[k], new[k2] = tuple(bb), tuple(b2)
        return new

    cur = [tuple(b) for b in bins]
    cur_cost, cur_missed = cost(cur)
    best, best_cost = list(cur), cur_cost
    history = [best_cost]
    it = 0
    T0 = 1.0
    restarted = False
    while best_cost > 0:
        el = time.time() - t0
        if el >= time_limit:
            break
        it += 1
        frac = el / time_limit
        if frac > 0.8 and not restarted:                    # finish by polishing the best plan found
            cur, cur_cost, cur_missed = list(best), *cost(best)
            restarted = True
        T = T0 * (1 - frac) ** 2 + 0.02
        new = propose(cur, cur_missed)
        if new is None:
            continue
        c, missed = cost(new)
        if c <= cur_cost or rng.random() < math.exp((cur_cost - c) / T):
            cur, cur_cost, cur_missed = new, c, missed
            if c < best_cost:
                best, best_cost = list(new), c
        if it % 250 == 0:
            history.append(best_cost)
            if progress:
                progress(min(el / time_limit, 1.0), best_cost)
    history.append(best_cost)

    # ---- build outputs from the best plan
    pos, busy, hard = where(best)
    room_of = lambda k: rooms[k % R]
    attend, note, taken = [""] * n, [""] * n, {}
    for i in sorted(range(n), key=lambda i: (pos[i][0], pos[i][1], pos[i][2])):
        s = sv[i]
        if not s:
            attend[i], note[i] = "-", "No SV given"
            continue
        day, c, k = pos[i]
        key = (s, day, c)
        if key in busy:
            attend[i], note[i] = "NO", f"SV is examining in {room_of(busy[key])} at this time (examiner duty first)"
        elif key in taken:
            attend[i], note[i] = "NO", f"SV is at another of their students' presentation in {room_of(taken[key])}"
        else:
            attend[i] = "YES"
            taken[key] = k
    label = lambda c: f"{_fmt_time(s0 + c * slot)}-{_fmt_time(s0 + (c + 1) * slot)}"
    rows, room_list = [], []
    for k, bb in enumerate(best):
        if not bb:
            continue
        cells, brk = layout(bb)
        room_list.append((k // R + 1, room_of(k), list(cells), brk))
        for i, c in cells:
            rows.append({"Day": k // R + 1, "Room": room_of(k), "Time": label(c), "_cell": c, "_bin": k,
                         "Group": df["student_group"].iat[i], "Student ID": df["student_id"].iat[i],
                         "Student": df["name"].iat[i], "Supervisor": sv[i], "Examiner": ex[i],
                         "Project Title": df["project_title"].iat[i],
                         "FYP Level": df["fyp_level"].iat[i] if "fyp_level" in df.columns else "",
                         "SV Attends": attend[i], "Note": note[i], "_i": i})
    table = pd.DataFrame(rows).sort_values(["Day", "_bin", "_cell"]).reset_index(drop=True)

    # ---- lecturer timetable
    people = sorted({e for e in ex} | {s for s in sv if s})
    cols = [(day, c) for day in range(n_days) for c in range(G)]
    colname = (lambda day, c: label(c)) if n_days == 1 else (lambda day, c: f"D{day + 1} {label(c)}")
    grid = {p: {} for p in people}
    for (p, day, c), k in busy.items():
        grid[p][(day, c)] = f"EXAMINER {room_of(k)}"
    for (p, day, c), k in taken.items():
        grid[p][(day, c)] = f"SV {room_of(k)}"
    for i in range(n):
        if attend[i] == "NO" and note[i].startswith("SV is examining"):
            day, c, k = pos[i]
            grid[sv[i]][(day, c)] += f" (misses own student in {room_of(k)})"
    lt = []
    for p in people:
        row = {"Lecturer": p,
               "Examining": sum(1 for e in ex if e == p),
               "SV presentations": sum(1 for s in sv if s == p),
               "SV attended": sum(1 for i in range(n) if sv[i] == p and attend[i] == "YES")}
        row["SV missed"] = row["SV presentations"] - row["SV attended"]
        for day, c in cols:
            row[colname(day, c)] = grid[p].get((day, c), "")
        lt.append(row)
    lecturer_table = pd.DataFrame(lt)

    with_sv = sum(1 for s in sv if s)
    yes = attend.count("YES")
    miss_ex = sum(1 for t in note if t.startswith("SV is examining"))
    miss_own = sum(1 for t in note if t.startswith("SV is at another"))
    metrics = {"students": n, "rooms": R, "rooms_used": len(room_list), "mornings": n_days,
               "per_room": cap, "sv_attend": yes, "sv_total": with_sv,
               "sv_rate": yes / with_sv if with_sv else 1.0, "miss_examining": miss_ex,
               "miss_own_clash": miss_own, "examiner_clash": hard, "iterations": it,
               "runtime": time.time() - t0}
    last_end = max(s0 + (c + 1) * slot for _, _, cells, _ in room_list for _, c in cells)
    summary = pd.DataFrame([
        ("Students presenting", n),
        ("Rooms available", R),
        ("Room sessions used (room x morning)", len(room_list)),
        ("Mornings needed", n_days),
        ("Session", f"{_fmt_time(s0)} - {_fmt_time(e0)} (morning only), {slot} min per student"),
        ("Break", f"{break_minutes} min, around {_fmt_time(b0)}" if bcells else "none"),
        ("Last presentation ends", _fmt_time(last_end)),
        ("Presentations per room per morning (max)", cap),
        ("Examiner present (hard rule)", f"{n - hard} / {n}"),
        ("Examiner double-booked", hard),
        ("SV can attend", f"{yes} / {with_sv} ({metrics['sv_rate']:.1%})"),
        ("SV misses: examining elsewhere (examiner duty first)", miss_ex),
        ("SV misses: two of their students at the same time", miss_own),
        ("Search iterations / runtime (s)", f"{it} / {metrics['runtime']:.1f}"),
    ], columns=["item", "value"])
    settings = dict(start=_fmt_time(s0), end=_fmt_time(e0), slot=slot, break_minutes=break_minutes,
                    break_start=_fmt_time(b0), bcells=bcells, G=G, s0=s0, days=n_days, rooms=rooms)
    return RoomSchedule(table, lecturer_table, summary, room_list, settings, metrics, history)


def export_room_workbook(sched: RoomSchedule) -> bytes:
    """
    Room list in the faculty layout: one sheet per room (BK1, BK2, ...; D1_BK1 ... when more than one
    morning) with Time | Group | Student No | Student | Supervisor | Examiner | Project Title,
    plus SV Attends / Note, a BREAK row, and ALL, LECTURER TIMETABLE and SUMMARY sheets.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    st = sched.settings
    slot, s0, bcells = st["slot"], st["s0"], st["bcells"]
    label = lambda c: f"{_fmt_time(s0 + c * slot)}-{_fmt_time(s0 + (c + 1) * slot)}"
    FONT = "Arial Narrow"
    head_font, body_font = Font(name=FONT, bold=True, size=11), Font(name=FONT, size=11)
    head_fill = PatternFill("solid", fgColor="EFEFEF")
    break_fill = PatternFill("solid", fgColor="D9E1F2")
    miss_fill = PatternFill("solid", fgColor="FCE4D6")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    tbl = sched.table.set_index("_i")

    wb = Workbook()
    wb.remove(wb.active)
    used = set()
    headers = ["Time", "Group", "Student No", "Student", "Supervisor", "Examiner", "Project Title",
               "SV Attends", "Note"]
    widths = {"A": 12, "B": 12, "C": 13, "D": 40, "E": 44, "F": 44, "G": 55, "H": 10, "I": 48}

    def finish(ws, ncols, w):
        for c in ws[1]:
            c.font, c.fill, c.border = head_font, head_fill, border
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=ncols):
            for c in row:
                c.border = border
                if c.value == "BREAK" or type(c).__name__ == "MergedCell":
                    continue
                c.font = body_font
                c.alignment = Alignment(vertical="top", wrap_text=c.column_letter in ("D", "E", "F", "G", "I"))
        for col, wd in w.items():
            ws.column_dimensions[col].width = wd
        ws.freeze_panes = "A2"

    many = sched.settings["days"] > 1
    for day, room, cells, brk in sched.rooms:
        ws = wb.create_sheet(_safe_sheet(f"D{day}_{room}" if many else room, used))
        ws.append(headers)
        by_cell = {c: i for i, c in cells}
        last = max(by_cell)
        for c in range(last + 1):
            if brk >= 0 and brk <= c < brk + bcells:
                ws.append([label(c), "BREAK" if c == brk else None])
                if c == brk:
                    r = ws.max_row
                    ws.merge_cells(start_row=r, start_column=2, end_row=r + bcells - 1, end_column=6)
                    cell = ws.cell(row=r, column=2)
                    cell.font = Font(name=FONT, bold=True)
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.fill = break_fill
                continue
            if c not in by_cell:
                ws.append([label(c)])
                continue
            t = tbl.loc[by_cell[c]]
            ws.append([label(c), t["Group"], t["Student ID"], t["Student"], t["Supervisor"], t["Examiner"],
                       t["Project Title"], t["SV Attends"], t["Note"]])
            if t["SV Attends"] == "NO":
                for col in range(1, 10):
                    ws.cell(row=ws.max_row, column=col).fill = miss_fill
            ws.cell(row=ws.max_row, column=3).number_format = "@"
        finish(ws, 9, widths)

    ws = wb.create_sheet("ALL", 0)
    cols = ["Day", "Room", "Time", "Group", "Student ID", "Student", "Supervisor", "Examiner", "Project Title",
            "FYP Level", "SV Attends", "Note"]
    ws.append(cols)
    for _, t in sched.table.sort_values(["Day", "_cell", "_bin"]).iterrows():
        ws.append([t[c] for c in cols])
        if t["SV Attends"] == "NO":
            for col in range(1, len(cols) + 1):
                ws.cell(row=ws.max_row, column=col).fill = miss_fill
    finish(ws, len(cols), {"A": 6, "B": 9, "C": 12, "D": 12, "E": 13, "F": 40, "G": 44, "H": 44, "I": 55,
                           "J": 9, "K": 10, "L": 48})

    ws = wb.create_sheet("LECTURER TIMETABLE", 1)
    lt = sched.lecturer_table
    ws.append(list(lt.columns))
    for row in lt.itertuples(index=False):
        ws.append(list(row))
    from openpyxl.utils import get_column_letter
    w = {"A": 44, "B": 10, "C": 10, "D": 10, "E": 10}
    for j in range(6, len(lt.columns) + 1):
        w[get_column_letter(j)] = 16
    finish(ws, len(lt.columns), w)
    for row in ws.iter_rows(min_row=2, min_col=6, max_col=len(lt.columns)):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if c.value and "misses" in str(c.value):
                c.fill = miss_fill
    ws.freeze_panes = "B2"

    ws = wb.create_sheet("SUMMARY", 2)
    ws.append(["Item", "Value"])
    for row in sched.summary.itertuples(index=False):
        ws.append([row[0], str(row[1])])
    ws.append([])
    ws.append(["Rule", "Examiner must hear the presentation (hard). SV attends when possible; if the SV is "
                       "examining in another room at that time, examining comes first."])
    finish(ws, 2, {"A": 50, "B": 70})

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# 9. One-call pipeline (handy for Colab / scripts)
# ----------------------------------------------------------------------------
def run_pipeline(students_raw: pd.DataFrame, lecturers_raw: pd.DataFrame,
                 model_name: str = SBERT_MODELS[0], max_load: int = DEFAULT_MAX_LOAD,
                 fairness_weight: float = 0.5, spread: int | None = 1, hs_params: dict | None = None,
                 run_cpsat: bool = False, cpsat_time: float = 30.0,
                 previous_examiners: pd.DataFrame | None = None,
                 teaching_list: pd.DataFrame | None = None, teaching_rule: str = "reassign"):
    students = clean_students(students_raw)
    if previous_examiners is not None:
        students, _ = apply_previous_examiners(students, previous_examiners)
    lecturers = clean_lecturers(lecturers_raw, max_load)
    if teaching_list is not None:
        lecturers, _ = apply_teaching_list(lecturers, teaching_list)
    S, method = compute_similarity([student_text(r) for _, r in students.iterrows()],
                                   lecturers["expertise"].tolist(), model_name)
    prob = build_problem(students, lecturers, S, fairness_weight, spread, teaching_rule)
    results = {"Harmony Search": harmony_search(prob, **(hs_params or {}))}
    if run_cpsat:
        cp = solve_cpsat(prob, cpsat_time)
        if cp is not None:
            results["CP-SAT"] = cp
    hs = results["Harmony Search"]
    out = {
        "Assignment": assignment_table(students, lecturers, prob, hs.assignment),
        "Workload": workload_table(students, lecturers, prob, hs.assignment),
        "Similarity Matrix": similarity_table(students, lecturers, S),
        "Summary": summary_table(results, method, len(students), len(lecturers), prob.band),
    }
    if prob.name_check is not None and len(prob.name_check):
        out["Name Matching"] = prob.name_check
    if prob.rule_check is not None and len(prob.rule_check):
        out["Teaching Rule Check"] = prob.rule_check
    return {"students": students, "lecturers": lecturers, "S": S, "method": method,
            "problem": prob, "results": results, "tables": out}


# ----------------------------------------------------------------------------
# 10. Sample data (fictional) so the system can be tried immediately
# ----------------------------------------------------------------------------
_SAMPLE_LECTURERS = [
    ("Dr Chen", "Cybersecurity, digital forensics, network security, phishing detection and threat analysis."),
    ("Dr Devi", "Web application development, database systems, software engineering and user interface design."),
    ("Dr Eva", "Artificial intelligence, data analytics, machine learning and information systems."),
    ("Dr Aminah", "Mobile application development, Android, iOS, cross-platform apps and usability."),
    ("Dr Faizal", "Internet of Things, embedded systems, sensors, Arduino and smart home automation."),
    ("Dr Lim", "Computer vision, image processing, deep learning and object detection."),
    ("Dr Kumar", "Natural language processing, text mining, sentiment analysis and chatbots."),
    ("Dr Siti", "E-learning, educational technology, gamification and multimedia learning."),
    ("Dr Hafiz", "Cloud computing, distributed systems, DevOps and blockchain applications."),
    ("Dr Wong", "Operations research, optimisation, scheduling, metaheuristics and decision support systems."),
    ("Dr Nurul", "Health informatics, medical decision support and healthcare information systems."),
    ("Dr Rahman", "Geographic information systems, spatial analysis, location-based services and mapping."),
]
_SAMPLE_TOPICS = {
    "Dr Chen": ["Intelligent Web-Based Forensic System for Detecting Phishing Threats",
                "Network Intrusion Detection Dashboard", "Malware Classification Tool",
                "Password Strength and Breach Checker", "Secure File Sharing System with Encryption"],
    "Dr Devi": ["Online Booking System with Database Management", "Inventory Management Web Portal",
                "Student Club Management System", "E-Commerce Website with Admin Panel",
                "Responsive Web Interface for Event Registration"],
    "Dr Eva": ["Machine Learning Model to Predict Student Dropout", "Sales Forecasting Analytics Dashboard",
               "Customer Churn Prediction Using Data Mining", "Crop Yield Prediction with Regression",
               "Credit Risk Classification with Random Forest"],
    "Dr Aminah": ["Android Mobile App for Campus Navigation", "Cross-Platform Flutter App for Food Ordering",
                  "Mobile Expense Tracker App", "iOS Fitness Tracking Application",
                  "Mobile App for Mosque Event Notification"],
    "Dr Faizal": ["IoT Smart Home Monitoring with Arduino", "Sensor-Based Flood Early Warning System",
                  "Smart Parking System Using IoT", "IoT Plant Watering Automation",
                  "Embedded Air Quality Monitoring Device"],
    "Dr Lim": ["Deep Learning Detection of Plant Leaf Disease from Images", "Face Recognition Attendance System",
               "Vehicle Plate Recognition Using Image Processing", "Object Detection for Retail Shelf Monitoring",
               "Fruit Ripeness Classification with CNN"],
    "Dr Kumar": ["Sentiment Analysis of Malaysian Product Reviews", "Chatbot for University Student Enquiries",
                 "Fake News Detection Using Text Mining", "Automatic Essay Scoring with NLP",
                 "Malay Text Summarisation Tool"],
    "Dr Siti": ["Gamified E-Learning Platform for Primary Mathematics", "Interactive Multimedia Courseware for Science",
                "Augmented Reality Learning App for Children", "Online Quiz System with Gamification",
                "Educational Game for Learning Jawi"],
    "Dr Hafiz": ["Blockchain-Based Certificate Verification System", "Cloud-Based Document Management Service",
                 "Serverless Microservices for Online Voting", "DevOps Pipeline for Web Deployment",
                 "Distributed Cloud Storage Monitoring Tool"],
    "Dr Wong": ["Exam Timetable Scheduling Using Harmony Search", "Vehicle Routing Optimisation for Delivery",
                "Genetic Algorithm for Nurse Rostering", "Decision Support System for Supplier Selection",
                "Course Timetabling with Metaheuristics"],
    "Dr Nurul": ["Clinic Appointment and Patient Record System", "Diabetes Risk Decision Support System",
                 "Telemedicine Platform for Rural Patients", "Hospital Bed Management Information System",
                 "Mental Health Self-Assessment App"],
    "Dr Rahman": ["GIS Mapping of Dengue Hotspots", "Location-Based Tourist Guide System",
                  "Spatial Analysis of Flood-Prone Areas", "Web GIS for Halal Restaurant Finder",
                  "Bus Tracking System with Real-Time Map"],
}
_CONTEXTS = ["for Malaysian SMEs", "for UiTM Students", "in Selangor", "for Local Communities",
             "for Small Businesses", "for Public Universities", "in Rural Areas", "for Government Agencies"]


def make_sample_data(n_students: int = 90, seed: int = 7, supervisor_same_area: float = 0.7):
    rng = np.random.default_rng(seed)
    lect = pd.DataFrame(_SAMPLE_LECTURERS, columns=["Lecturer", "Expertise"])
    lect["Max Load"] = DEFAULT_MAX_LOAD
    teaching = {"Dr Chen": "CS2405A", "Dr Devi": "CS2405B", "Dr Wong": "CS2406A, CS2406B"}  # fictional
    lect["Teaching Groups"] = lect["Lecturer"].map(teaching).fillna("")
    names = lect["Lecturer"].tolist()
    rng_ex = np.random.default_rng(seed + 1)
    rows = []
    for k in range(n_students):
        area = names[k % len(names)]
        topic = _SAMPLE_TOPICS[area][rng.integers(len(_SAMPLE_TOPICS[area]))]
        title = f"{topic} {_CONTEXTS[rng.integers(len(_CONTEXTS))]}"
        sv = area if rng.random() < supervisor_same_area else names[rng.integers(len(names))]
        level = "FYP1" if k % 2 == 0 else "FYP2"
        examiner = ""  # FYP2 students already had an examiner in FYP1 (last semester)
        if level == "FYP2":
            others = [x for x in names if x != sv]
            examiner = area if (area != sv and rng_ex.random() < 0.6) else others[rng_ex.integers(len(others))]
        rows.append({
            "Student ID": f"2024{100000 + k:06d}",
            "Name": f"Student {k + 1:03d}",
            "Student Group": f"CS240{5 if level == 'FYP1' else 6}{'AB'[(k // 2) % 2]}",
            "FYP Level": level,
            "Project Title": title,
            "SV": sv,
            "Examiner": examiner,
        })
    return pd.DataFrame(rows, columns=STUDENT_TEMPLATE_COLUMNS), lect
