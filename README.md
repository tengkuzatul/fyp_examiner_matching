# FYP Examiner Matching (SBERT + Harmony Search)

Matches each final-year project to the examiner whose expertise is closest in meaning, then uses
**Harmony Search** to give every student one examiner while keeping each lecturer's workload fair.

## Rules the system enforces

| Rule | How |
|---|---|
| One examiner per student | each position in the harmony holds one lecturer |
| Examiner ≠ supervisor | the supervisor is removed from that student's candidate list |
| Lecturer does not examine a group they teach | lecturers teaching the student's group are removed from that student's candidate list |
| FYP2 keeps the FYP1 examiner | a student with an `Examiner` already filled in is locked to that examiner; only the rest are optimised, and locked students still count toward workload |
| Workload ≤ 20 per lecturer (supervise + examine, FYP1 + FYP2) | repair step moves students off full lecturers |
| Best match | maximise the total SBERT cosine score |
| Equal workload band (optional, on by default) | every lecturer within fair share ± spread |
| Fair workload | penalty `w × (L_max − L_min)` |

Objective: `Z = Σ s_ij·x_ij − w·(L_max − L_min)`

The 20-student limit is a **maximum**. Per-lecturer limits can be set with a `max_load` column.

## Files

| File | Purpose |
|---|---|
| `matcher.py` | engine: data cleaning, SBERT similarity, Harmony Search, CP-SAT benchmark, presentation room scheduling, Excel export |
| `app.py` | Streamlit web app |
| `FYP_Examiner_Matching_Colab.ipynb` | Google Colab notebook (self-contained) |
| `sample_data/students.csv`, `sample_data/lecturers.csv` | fictional sample input / templates |
| `requirements.txt` | Python packages |

## Input format (CSV or Excel)

**students**: `Student ID, Name, Student Group, FYP Level, Project Title, SV, Examiner`
- `FYP Level` = FYP1 or FYP2; `SV` = supervisor name.
- `Examiner`: fill **only** for FYP2 students who keep their FYP1 examiner. Leave it empty and the system chooses.
- An optional extra column `Project Description` improves matching.

**lecturers**: `Lecturer, Expertise, Max Load, Teaching Groups`
- `Max Load` is optional (default 20).
- `Teaching Groups` is optional: the groups this lecturer teaches this semester, e.g. `CS2305B, CS2305C`.
  A lecturer **never examines** students of a group they teach.

**Teaching list** (optional, separate file): `Lecturer, Group`, one row per lecturer and group. Use it instead of
the `Teaching Groups` column, e.g. when exported from the timetable. Names are matched the same flexible way as SV names.

If an SV teaches their student's group, or a kept FYP1 examiner now teaches the student's FYP2 group, it is listed
in the **Teaching-rule check**. An SV is never changed. For the FYP1 examiner, the sidebar option decides:
*choose a new examiner* (default) or *keep the FYP1 examiner*.

**FYP1 examiner list** (optional, separate file): `Student ID, Examiner`. Use it if last semester's examiners
are in their own file instead of in the `Examiner` column. Students are matched by Student ID, and an
examiner typed in the student file takes priority.

**Lecturer names do not have to be typed identically.** SV and Examiner names are matched to the lecturer list ignoring:
- titles: Prof, Prof Madya, PM, Assoc Prof, Dr, Ts, Ir, Encik, Puan, Dato', Hj…
- UPPER/lower case, dots and commas
- bin / binti / bt / b., and a/l, a/p
- spelling variants: Mohd / Mohamad / Muhammad, Abd / Abdul, Noor / Nor / Nur

A short form (`Dr Nasir`) or a small typo (`Yusoff` vs `Yusof`) is matched only if exactly one lecturer fits, and is
flagged *please check*. Names that fit several lecturers or none are listed as *NOT MATCHED*. The app shows this
in the **Lecturer name-matching check** panel and adds a `Name Matching` sheet to the Excel results.

**Tip:** SBERT works best with real sentences. A 2–3 sentence project abstract and a short list of each
lecturer's research areas give clearer separation than bare titles. The fictional sample data uses
titles only, so its scores are low (about 0.1–0.4).

## Output files

**1. Student list, faculty format** (`FYP_StudentList_Examiner.xlsx`), in the same layout as the faculty CSP600/CSP650 list:
- `SUPERVISOR`: every lecturer's official name in CAPITALS, plus Quota and live counts: SV and Examiner assigned
  per course, Total Workload, Availability Count, Availability (Full / Available), Teaching Groups.
- One sheet per course + group, e.g. `CSP600_CDCS2305A`, with No | Student ID | Student Name | Supervisor Name |
  Examiner Name | Proposed Title | Check | Examiner Status | Matching Score.
- `ALL`: every student, linked to the group sheets.

All SV and Examiner names are written exactly as in the lecturer list, in **CAPITALS**. The Supervisor Name and
Examiner Name cells are **dropdowns** from the SUPERVISOR list. If you change one by hand, the SUPERVISOR counts and
the ALL sheet update by themselves, and `Check` shows *SAME PERSON* (in red) if SV = Examiner. An SV typed in the
student file but missing from the lecturer list is added to the dropdown list and marked *NO - add to lecturer file*.
The course codes (default CSP600 / CSP650) can be changed in the app sidebar.

**2. Full analysis results** (`FYP_Examiner_Assignment.xlsx`): assignment with matching scores, workload, similarity
matrix, summary, name-matching and teaching-rule checks. Names are in CAPITALS here too.

**3. Presentation room list** (`FYP_Presentation_Rooms.xlsx`), from tab **7 · Presentation rooms**, in the same layout
as the faculty room list:
- One sheet per room (`BK1`, `BK2`, …; `D1_BK1`, `D2_BK1`, … when more than one morning) with
  Time | Group | Student No | Student | Supervisor | Examiner | Project Title | SV Attends | Note, and a BREAK row.
- `ALL`: every presentation by time. `LECTURER TIMETABLE`: where each lecturer is at each time slot.
  `SUMMARY`: settings and results.
- Rows where the SV cannot attend are shaded orange, and the Note says why.

## Presentation room scheduling (morning only)

| Rule | How |
|---|---|
| Morning only | default 8.30–12.15, 15 min per student; the end time must be 1.00 pm or earlier |
| Break | 30 min, placed where one examiner's run ends, as close to 10.00 as possible (within 45 min) |
| Examiner hears the presentation (**hard**) | each examiner sits in one room for a continuous run of their students, so no examiner is ever in two rooms at once |
| SV attends (**soft**) | maximised. The SV cannot attend if they are examining in another room at that time (**examiner duty comes first**), or if two of their students present at the same time |
| Not enough room | more mornings are added automatically (or set *Mornings* yourself) |

Simulated annealing reorders students inside a run, reorders runs inside a room, and moves or swaps runs between
rooms to maximise the number of presentations the SV can attend. The search spends about a third of its moves on
students whose SV is currently busy.

You can schedule from the app's assignment or upload a list that already has SV and Examiner, such as the
faculty-format Excel after editing it. With no student or lecturer files, open the *Schedule presentation rooms
only* panel on the start page.

**Rooms vs mornings:** when everyone presents in one morning, many examiners sit at the same time, so some SVs
must miss a presentation. On fictional data with 180 students, 43 lecturers (about 4 supervised and 4 examined
each) and 14 rooms, one morning gave 97–98% SV attendance. The 90-student sample has only 12 lecturers examining
about 7.5 students each, so it gives about 55% in one morning, 98% in two and 100% in three.

## Option A: Google Colab (free, easiest)
1. Go to https://colab.research.google.com → *File ▸ Upload notebook* → choose `FYP_Examiner_Matching_Colab.ipynb`.
2. *Runtime ▸ Run all*. It runs on sample data first.
3. To use your own data, set `USE_SAMPLE = False` in step 3, then run again and upload your files.
   If last semester's FYP1 examiners are in a separate file, also set `HAS_FYP1_LIST = True`.
4. Step 6 downloads `FYP_StudentList_Examiner.xlsx` and `FYP_Examiner_Assignment.xlsx`. Step 7 schedules the
   presentation rooms (set `ROOMS`, `PRESENT_LEVELS`, `MORNINGS`) and downloads `FYP_Presentation_Rooms.xlsx`.

## Option B: Web app on Streamlit Community Cloud (free, shareable link)
1. Create a GitHub repository and upload `app.py`, `matcher.py`, `requirements.txt` (and `sample_data/`).
2. Go to https://share.streamlit.io → *New app* → pick the repo, branch, and `app.py` → *Deploy*.
3. The first build takes a few minutes because of PyTorch and the SBERT model.

## Run locally
```powershell
pip install -r requirements.txt
```
```powershell
streamlit run app.py
```

## Harmony Search parameters
| Parameter | Default | Meaning |
|---|---|---|
| HMS | 20 | solutions kept in harmony memory |
| HMCR | 0.90 | chance of copying a student's examiner from memory |
| PAR | 0.30 | chance of pitch-adjusting that examiner to a neighbouring candidate in the student's ranked list |
| Bandwidth | 2 | how many ranks a pitch adjustment may move |
| Iterations | 2000 | new harmonies improvised |
| Local-search rate | 0.1 | share of new harmonies polished by swap / relocate / leveling moves (0 = classic HS) |
| Spread | ±1 | equal-workload band around the fair share (total supervision + students) / lecturers |

How a new harmony is made:
1. **Improvise**: memory consideration (HMCR), pitch adjustment (PAR), or a random pick.
2. **Build capacity-safe**: students are placed in random order. If the chosen examiner is full, the student gets their best examiner who still has room.
3. **Repair** the band minimum, then apply **local search** (hybrid HS) to a share of harmonies set by the local-search rate.
4. **Update memory**: replace the worst harmony if the new one is better.

Memory starts with one greedy solution and HMS−1 random ones. The final best harmony is always polished.

**Benchmark** (90 fictional students all free to assign, 12 lecturers, SBERT MiniLM): hybrid HS reached the CP-SAT optimum
(Z = 20.0536, every lecturer at 15) in 6 out of 6 seeds, in about 6 s. Classic HS (`ls_rate = 0`) reached about 99.6–99.8%.
Turn on **CP-SAT** in the app to repeat this comparison on your own data, which is useful for the FYP report.
CP-SAT rounds scores to 3 decimals, so HS can occasionally show a tiny bit above 100%.

## Similarity models
* `all-MiniLM-L6-v2`: fast default
* `all-mpnet-base-v2`: more accurate, slower
* `paraphrase-multilingual-MiniLM-L12-v2`: use when titles are in Malay
* `TF-IDF`: keyword fallback, needs no download
