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
    "project_title": ["project_title", "title", "project", "project_name"],
    "project_description": ["project_description", "description", "abstract", "summary", "objective"],
    "supervisor": ["supervisor", "sv", "supervisor_name"],
    # Examiner already fixed (e.g. FYP2 student keeps the examiner from FYP1). Empty = optimise.
    "examiner": ["examiner", "fyp1_examiner", "examiner_fyp1", "previous_examiner", "fixed_examiner",
                 "pemeriksa"],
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
def assignment_table(students, lecturers, prob: Problem, a) -> pd.DataFrame:
    names = lecturers["lecturer"].to_numpy()
    rows = np.arange(prob.n)
    S_free = prob.S.copy()                       # best match ignoring locks (only SV excluded)
    has_sv = prob.sup_idx >= 0
    S_free[rows[has_sv], prob.sup_idx[has_sv]] = -np.inf
    if prob.forbid is not None:
        S_free[prob.forbid] = -np.inf               # teaches the student's group
    S_free[~np.isfinite(S_free).any(axis=1)] = prob.S[~np.isfinite(S_free).any(axis=1)]
    best = S_free.argmax(axis=1)
    locked = prob.fixed >= 0 if prob.fixed is not None else np.zeros(prob.n, bool)
    df = students[["student_id", "name", "student_group", "fyp_level", "project_title", "supervisor"]].copy()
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
    out = pd.DataFrame({"lecturer": lecturers["lecturer"]})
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


# ----------------------------------------------------------------------------
# 8. One-call pipeline (handy for Colab / scripts)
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
# 9. Sample data (fictional) so the system can be tried immediately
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
