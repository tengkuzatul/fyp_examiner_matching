"""
Streamlit web app: FYP Examiner Matching (SBERT + Harmony Search)
Run locally :  streamlit run app.py
Deploy free :  Streamlit Community Cloud (see README.md)
"""
from datetime import time as dtime

import numpy as np
import pandas as pd
import streamlit as st

import matcher as M

st.set_page_config(page_title="FYP Examiner Matching", page_icon="🎓", layout="wide")

if not hasattr(M, "schedule_presentations"):
    st.error("`matcher.py` is an older version than `app.py`. Upload the latest **matcher.py** "
             "(and app.py) to the same repository folder, then reboot the app.")
    st.stop()


@st.cache_resource(show_spinner="Loading SBERT model (first time only)...")
def get_model(name):
    return M.load_sbert(name)


@st.cache_data(show_spinner="Computing embeddings and cosine similarity...")
def get_similarity(student_texts, lecturer_texts, model_name):
    if not model_name.upper().startswith("TF-IDF"):
        try:
            get_model(model_name)  # warm cache
        except ImportError:
            pass
    return M.compute_similarity(list(student_texts), list(lecturer_texts), model_name)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
source = st.sidebar.radio("Data source", ["Use sample data", "Upload my files"])

students_raw = lecturers_raw = prev_raw = teach_raw = None
if source == "Use sample data":
    n_sample = st.sidebar.slider("Number of sample students", 20, 110, 90, 5)
    students_raw, lecturers_raw = M.make_sample_data(n_sample)
else:
    fs = st.sidebar.file_uploader("Students (CSV / Excel)", type=["csv", "xlsx", "xls"])
    fl = st.sidebar.file_uploader("Lecturers (CSV / Excel)", type=["csv", "xlsx", "xls"])
    fp = st.sidebar.file_uploader("FYP1 examiner list from last semester (optional)", type=["csv", "xlsx", "xls"],
                                  help="Columns: Student ID, Examiner. FYP2 students listed here keep the same "
                                       "examiner; only the others are optimised.")
    ft = st.sidebar.file_uploader("Teaching list: who teaches which group (optional)",
                                  type=["csv", "xlsx", "xls"],
                                  help="Columns: Lecturer, Group (one row per lecturer and group, or several "
                                       "groups in one cell). A lecturer never examines students of a group "
                                       "they teach. You can also use a 'Teaching Groups' column in the "
                                       "lecturer file instead.")
    try:
        if fs is not None:
            students_raw = M.read_table(fs)
        if fl is not None:
            lecturers_raw = M.read_table(fl)
        if fp is not None:
            prev_raw = M.read_table(fp)
        if ft is not None:
            teach_raw = M.read_table(ft)
    except Exception as e:
        st.error(f"Could not read an uploaded file: {e}")
        st.stop()
    s_tpl, l_tpl = M.make_sample_data(6)
    p_tpl = s_tpl[s_tpl["Examiner"] != ""][["Student ID", "Name", "Examiner"]]
    t_tpl = pd.DataFrame({"Lecturer": ["Dr Tengku", "Dr Tengku", "Dr Chen"],
                            "Group": ["CS2305B", "CS2305C", "CS2406A"]})
    st.sidebar.download_button("⬇️ Student template (Excel)", M.export_excel({"Students": s_tpl}),
                               "students_template.xlsx")
    st.sidebar.download_button("⬇️ Student template (CSV)", s_tpl.to_csv(index=False), "students_template.csv")
    st.sidebar.download_button("⬇️ Lecturer template (Excel)", M.export_excel({"Lecturers": l_tpl}),
                               "lecturers_template.xlsx")
    st.sidebar.download_button("⬇️ FYP1 examiner list template", M.export_excel({"FYP1 Examiners": p_tpl}),
                               "fyp1_examiners_template.xlsx")
    st.sidebar.download_button("⬇️ Teaching list template", M.export_excel({"Teaching": t_tpl}),
                               "teaching_list_template.xlsx")

st.sidebar.subheader("Matching")
model_name = st.sidebar.selectbox("Similarity model", M.SBERT_MODELS, index=0)
max_load = st.sidebar.number_input("Max workload per lecturer (supervise + examine, FYP1 + FYP2)",
                                   1, 100, M.DEFAULT_MAX_LOAD,
                                   help="Used when the lecturer file has no max_load column.")
use_band = st.sidebar.checkbox("Enforce equal-workload band", value=True,
                               help="Every lecturer's total must stay within ± spread of the fair share "
                                    "(total supervision + students) / lecturers.")
spread = st.sidebar.slider("Allowed spread around fair share (±)", 0, 10, 1) if use_band else None
fairness = st.sidebar.slider("Fairness weight  w  (penalty per unit of L_max − L_min)", 0.0, 3.0, 0.5, 0.05)
rule_choice = st.sidebar.radio(
    "If an FYP2 student's FYP1 examiner now teaches their group:",
    ["Choose a new examiner (teaching rule wins)", "Keep the FYP1 examiner"], index=0)
teaching_rule = "reassign" if rule_choice.startswith("Choose") else "keep"

st.sidebar.subheader("Harmony Search")
hms = st.sidebar.slider("HMS (harmony memory size)", 5, 100, 20)
hmcr = st.sidebar.slider("HMCR (memory consideration rate)", 0.50, 0.99, 0.90, 0.01)
par = st.sidebar.slider("PAR (pitch adjustment rate)", 0.05, 0.90, 0.30, 0.05)
bw = st.sidebar.slider("Bandwidth (± ranks)", 1, 5, 2)
iters = st.sidebar.number_input("Max iterations", 100, 100_000, 2000, 500)
ls_rate = st.sidebar.slider("Local-search rate (hybrid HS, 0 = classic HS)", 0.0, 1.0, 0.1, 0.05)
seed = st.sidebar.number_input("Random seed", 0, 10_000, 42)

st.sidebar.subheader("Faculty Excel format")
code_fyp1 = st.sidebar.text_input("Course code for FYP1", "CSP600")
code_fyp2 = st.sidebar.text_input("Course code for FYP2", "CSP650")

st.sidebar.subheader("Benchmark")
use_cp = st.sidebar.checkbox("Also solve with CP-SAT (exact) for comparison", value=False)
cp_time = st.sidebar.slider("CP-SAT time limit (s)", 5, 120, 20) if use_cp else 20

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def room_ui(assigned, key="rooms"):
    """Presentation room + time-slot scheduling (morning only)."""
    st.subheader("🗓️ Presentation rooms and time slots (morning only)")
    st.caption("Each examiner sits in one room and hears a continuous run of their students, so the examiner "
               "is always present (hard rule). The SV joins their student's presentation when free. If the SV "
               "is examining in another room at that time, examining comes first and the row is marked.")
    opts = (["Use the examiner assignment from this app"] if assigned is not None else []) + \
           ["Upload a list that already has SV and Examiner"]
    src = st.radio("Students to schedule", opts, key=f"{key}_src{len(opts)}", horizontal=True)
    if src.startswith("Upload"):
        f = st.file_uploader("Student list with SV and Examiner: the faculty-format Excel from this app (after "
                             "editing is fine), or CSV/Excel with Student ID, Name, Student Group, FYP Level, "
                             "Project Title, SV, Examiner", type=["csv", "xlsx", "xls"], key=f"{key}_file")
        if f is None:
            if assigned is None:
                st.info("Run Harmony Search first to use its assignment, or upload a finished list here.")
            return
        try:
            base = M.read_assigned_list(f, {"FYP1": code_fyp1.strip() or "FYP1", "FYP2": code_fyp2.strip() or "FYP2"})
        except Exception as e:
            st.error(f"Could not read the list: {e}")
            return
    else:
        base = assigned
    levels = sorted(base["fyp_level"].unique())
    c = st.columns(4)
    lv = c[0].multiselect("FYP level presenting", levels, default=levels, key=f"{key}_lv")
    rooms_txt = c[1].text_input("Rooms", "BK1-BK14", key=f"{key}_rooms",
                                help="A range like BK1-BK14, a list like BK1, BK2, Lab 3, or just a number.")
    t_start = c[2].time_input("Start", dtime(8, 30), step=900, key=f"{key}_start")
    t_end = c[3].time_input("End (morning only, by 1.00 pm)", dtime(12, 15), step=900, key=f"{key}_end")
    c = st.columns(5)
    slot = c[0].number_input("Minutes per student", 5, 60, 15, 5, key=f"{key}_slot")
    b_start = c[1].time_input("Break around", dtime(10, 0), step=900, key=f"{key}_bstart",
                              help="The break is placed where one examiner's run ends, as close to this "
                                   "time as possible (within 45 minutes).")
    b_len = c[2].number_input("Break length (min)", 0, 60, 30, 15, key=f"{key}_blen")
    n_days = c[3].number_input("Mornings (0 = fewest possible)", 0, 10, 0, 1, key=f"{key}_days",
                               help="More mornings mean fewer examiners at the same time, so more SVs can "
                                    "attend their students' presentations.")
    tl = c[4].slider("Search time (s)", 1, 30, 5, key=f"{key}_tl")
    df = base[base["fyp_level"].isin(lv)].reset_index(drop=True)
    rooms = M.parse_rooms(rooms_txt)
    st.caption(f"{len(df)} students · {len(rooms)} rooms: {', '.join(rooms[:20])}{' …' if len(rooms) > 20 else ''}"
               f" · with Mornings = 0, more mornings are added only if the students do not fit in one.")
    k = (int(pd.util.hash_pandas_object(df, index=False).sum()) if len(df) else 0, tuple(rooms), t_start, t_end,
         int(slot), b_start, int(b_len), int(n_days), int(tl), int(seed))
    if st.button("🗓️ Schedule presentations", type="primary", key=f"{key}_go"):
        bar = st.progress(0.0, text="Scheduling...")
        try:
            sched = M.schedule_presentations(
                df, rooms, start=t_start, end=t_end, slot_minutes=int(slot), break_start=b_start,
                break_minutes=int(b_len), days=int(n_days) or None, time_limit=float(tl), seed=int(seed),
                progress=lambda p, c: bar.progress(p, text=f"Scheduling {p:.0%} · SV clashes left: {c}"))
        except ValueError as e:
            bar.empty()
            st.error(str(e))
            return
        bar.empty()
        st.session_state[key] = {"k": k, "s": sched}
    res = st.session_state.get(key)
    if not res or res["k"] != k:
        st.info("Press **🗓️ Schedule presentations**.")
        return
    sched = res["s"]
    m = sched.metrics
    c = st.columns(5)
    c[0].metric("Students", m["students"])
    c[1].metric("Mornings", m["mornings"])
    c[2].metric("Room sessions used", m["rooms_used"])
    c[3].metric("SV can attend", f"{m['sv_attend']} / {m['sv_total']}", f"{m['sv_rate']:.0%}", delta_color="off")
    c[4].metric("Examiner double-booked", m["examiner_clash"])
    if m["examiner_clash"] == 0:
        st.success("Every examiner hears all of their students; no lecturer is in two rooms at once.")
    miss = m["miss_examining"] + m["miss_own_clash"]
    if miss:
        st.warning(f"{miss} presentation(s) where the SV cannot attend: {m['miss_examining']} because the SV is "
                   f"examining in another room at that time (examiner duty kept), {m['miss_own_clash']} because "
                   f"two of the SV's students present at the same time. They are shaded orange in the Excel file."
                   + (" To reduce this, set **Mornings** to one more than now: fewer examiners then sit at the "
                      "same time." if m["sv_attend"] < 0.9 * m["sv_total"] else ""))
    else:
        st.success("Every SV can also attend their students' presentations.")
    view = sched.table.drop(columns=["_cell", "_bin", "_i"])
    labels = [f"Day {d} · {r}" if m["mornings"] > 1 else r for d, r, _, _ in sched.rooms]
    pick = st.selectbox("Show room", ["All rooms"] + labels, key=f"{key}_pick")
    if pick != "All rooms":
        d, r, _, _ = sched.rooms[labels.index(pick)]
        view = view[(view["Day"] == d) & (view["Room"] == r)]
    st.dataframe(view.style.apply(lambda row: ["background-color: #FCE4D6" if row["SV Attends"] == "NO" else ""]
                                  * len(row), axis=1), width="stretch", hide_index=True, height=480)
    with st.expander("Lecturer timetable (where each lecturer is at each time)"):
        st.dataframe(sched.lecturer_table, width="stretch", hide_index=True)
    with st.expander("Summary"):
        st.dataframe(sched.summary.astype(str), width="stretch", hide_index=True)
    st.download_button("⬇️ Room assignment (Excel, one sheet per room)", M.export_room_workbook(sched),
                       "FYP_Presentation_Rooms.xlsx", XLSX_MIME, type="primary", key=f"{key}_dl")


# ---------------------------------------------------------------- header
st.title("🎓 FYP Examiner Matching System")
st.caption("SBERT semantic similarity  →  cosine matching score  →  Harmony Search optimisation "
           "with workload balancing")

if students_raw is None or lecturers_raw is None:
    st.info("Upload both the **students** and **lecturers** files in the sidebar "
            "(or switch to *Use sample data*).\n\n"
            "**Students** columns: `Student ID`, `Name`, `Student Group`, `FYP Level` (FYP1/FYP2), "
            "`Project Title`, `SV`, `Examiner` (fill only for FYP2 students who keep their FYP1 examiner; "
            "leave empty to let the system choose). Optional extra column: `Project Description`.\n\n"
            "**Lecturers** columns: `Lecturer`, `Expertise`, `Max Load` (optional, default 20), "
            "`Teaching Groups` (optional, e.g. `CS2305B, CS2305C`)\n\n"
            "**FYP1 examiner list** (optional): `Student ID`, `Examiner`. Use this instead of the "
            "`Examiner` column if you have last semester's list as a separate file.\n\n"
            "**Teaching list** (optional): `Lecturer`, `Group`. A lecturer never examines students of a "
            "group they teach.")
    with st.expander("🗓️ Already have SV and Examiner for every student? Schedule presentation rooms only"):
        room_ui(None, key="rooms_only")
    st.stop()

try:
    students = M.clean_students(students_raw)
    lecturers = M.clean_lecturers(lecturers_raw, int(max_load))
    if teach_raw is not None:
        lecturers, tinfo = M.apply_teaching_list(lecturers, teach_raw)
        st.info(f"Teaching list: {tinfo['rows_used']} row(s) applied.")
        if tinfo["unmatched"]:
            st.warning("Teaching list names not matched to the lecturer list (ignored): "
                       + ", ".join(tinfo["unmatched"]))
    if prev_raw is not None:
        students, info = M.apply_previous_examiners(students, prev_raw)
        st.info(f"FYP1 examiner list: {info['applied']} of {info['in_list']} students matched by Student ID "
                f"and will keep the same examiner."
                + (f" {info['not_in_students']} ID(s) in the list are not in the student file."
                   if info["not_in_students"] else ""))
except ValueError as e:
    st.error(str(e))
    st.stop()

tab_data, tab_sim, tab_res, tab_load, tab_conv, tab_room, tab_how = st.tabs(
    ["1 · Input", "2-3 · Similarity", "4 · Assignment", "5 · Workload", "6 · Convergence",
     "7 · Presentation rooms", "ℹ️ How it works"])

with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    n_locked = int((students["examiner"] != "").sum())
    c1.metric("Students", len(students))
    c2.metric("Examiner kept from FYP1", n_locked)
    c3.metric("Lecturers", len(lecturers))
    c4.metric("Total capacity", int(lecturers["max_load"].sum()))
    st.caption(f"Each student uses 2 workload slots (1 supervisor + 1 examiner) → "
               f"{2 * len(students)} slots needed.")
    st.subheader("Students")
    st.dataframe(students, width="stretch", hide_index=True)
    st.subheader("Lecturers / panel expertise")
    st.dataframe(lecturers, width="stretch", hide_index=True)

s_texts = tuple(M.student_text(r) for _, r in students.iterrows())
l_texts = tuple(lecturers["expertise"])
S, method = get_similarity(s_texts, l_texts, model_name)
if method.startswith("TF-IDF") and not model_name.upper().startswith("TF-IDF"):
    st.warning("`sentence-transformers` is not installed, so keyword TF-IDF similarity was used instead of SBERT. "
               "Run `pip install sentence-transformers` for semantic matching.")
prob = M.build_problem(students, lecturers, S, fairness, spread, teaching_rule)
for w in prob.warnings:
    st.warning(w)
rc = prob.rule_check
n_teach = int((lecturers["teaching_groups"] != "").sum())
if n_teach:
    st.caption(f"Teaching rule active: {n_teach} lecturer(s) have teaching groups and will not examine "
               f"students of those groups.")
if rc is not None and len(rc):
    with st.expander(f"📚 Teaching-rule check: {len(rc)} conflict(s) in the input", expanded=True):
        st.caption("New examiners are never chosen from lecturers who teach the student's group. "
                   "These rows come from the input files (SV or kept FYP1 examiner) and may need your review.")
        st.dataframe(rc, width="stretch", hide_index=True)
nc = prob.name_check
if nc is not None and len(nc):
    bad = nc["matched_lecturer"].str.startswith("- NOT")
    check = nc["how"].str.contains("check")
    with st.expander(f"🔎 Lecturer name-matching check: {len(nc)} name(s) written differently "
                     f"({int(bad.sum())} not matched, {int(check.sum())} to confirm)",
                     expanded=bool(bad.any() or check.any())):
        st.caption("SV / Examiner names are matched to the lecturer list ignoring titles (Prof Madya, "
                   "Assoc Prof, Dr, Ts…), upper/lower case, bin/binti and Mohd/Muhammad spellings. "
                   "Rows marked *please check* were matched by short form or similar spelling. "
                   "Fix *NOT MATCHED* rows in your file, or add the lecturer to the lecturer list.")
        st.dataframe(nc, width="stretch", hide_index=True)
if prob.band:
    st.sidebar.caption(f"Workload band in use: every lecturer gets **{prob.band[0]}–{prob.band[1]}** students "
                       f"in total (max load still applies).")

with tab_sim:
    st.subheader(f"Matching scores — {method}")
    st.caption("Cosine(A, B) = A·B / (‖A‖ × ‖B‖). Higher = project is closer to the lecturer's expertise. "
               "The student's own supervisor is never chosen as examiner.")
    sim_df = M.similarity_table(students, lecturers, S)
    num_cols = list(lecturers["lecturer"])
    st.dataframe(sim_df.style.background_gradient(cmap="Greens", subset=num_cols, axis=None)
                 .format("{:.4f}", subset=num_cols),
                 width="stretch", hide_index=True, height=480)

# ---------------------------------------------------------------- run
run = st.button("🚀 Run Harmony Search", type="primary")
params_key = (s_texts, l_texts, model_name, int(max_load), spread, fairness, hms, hmcr, par, bw, int(iters),
              ls_rate, int(seed), use_cp, cp_time, tuple(students["supervisor"]), tuple(students["examiner"]),
              tuple(students["student_group"]), tuple(lecturers["teaching_groups"]), teaching_rule)
if run:
    bar = st.progress(0.0, text="Harmony Search running...")
    hs = M.harmony_search(prob, hms=hms, hmcr=hmcr, par=par, bandwidth=bw, max_iter=int(iters),
                          seed=int(seed), ls_rate=ls_rate,
                          progress=lambda p: bar.progress(p, text=f"Harmony Search {p:.0%}"))
    bar.empty()
    results = {"Harmony Search": hs}
    if use_cp:
        with st.spinner("Solving with CP-SAT..."):
            cp = M.solve_cpsat(prob, cp_time)
        if cp is None:
            st.warning("CP-SAT unavailable (install `ortools`) or no feasible solution found.")
        else:
            results["CP-SAT"] = cp
    greedy = M.greedy_assignment(prob)
    st.session_state["out"] = {"key": params_key, "results": results,
                               "greedy": M.evaluate(prob, greedy)}

out = st.session_state.get("out")
if not out or out["key"] != params_key:
    for t in (tab_res, tab_load, tab_conv):
        with t:
            st.info("Press **🚀 Run Harmony Search** to optimise the assignment.")
    with tab_room:
        room_ui(None)
else:
    results = out["results"]
    hs = results["Harmony Search"]
    a = hs.assignment
    assign_df = M.assignment_table(students, lecturers, prob, a)
    load_df = M.workload_table(students, lecturers, prob, a)
    summary_df = M.summary_table(results, method, len(students), len(lecturers), prob.band)

    with tab_res:
        m = hs.metrics
        c = st.columns(5)
        c[0].metric("Objective Z", f"{m['fitness']:.3f}")
        c[1].metric("Avg matching score", f"{m['similarity'] / len(students):.4f}")
        c[2].metric("Workload L_max / L_min", f"{m['L_max']} / {m['L_min']}")
        c[3].metric("Capacity violations", m["overflow"])
        c[4].metric("Got best possible examiner", f"{(assign_df['examiner_rank'] == 1).mean():.0%}")
        if m["overflow"] == 0:
            st.success("All hard constraints satisfied: one examiner per student, FYP2 students keep their "
                       "FYP1 examiner, new examiner ≠ supervisor and does not teach the student's group, "
                       "no lecturer above max load.")
        else:
            st.error("Some lecturers exceed their max load — add lecturers or raise the max load.")

        comp = [{"method": "Greedy (best match, then repair)", "objective Z": out["greedy"]["fitness"],
                 "total score": out["greedy"]["similarity"], "L_max − L_min": out["greedy"]["gap"],
                 "violations": out["greedy"]["overflow"], "runtime (s)": None}]
        for name, r in results.items():
            comp.append({"method": r.method, "objective Z": r.metrics["fitness"],
                         "total score": r.metrics["similarity"], "L_max − L_min": r.metrics["gap"],
                         "violations": r.metrics["overflow"], "runtime (s)": round(r.runtime, 2)})
        st.dataframe(pd.DataFrame(comp).round(4), hide_index=True, width="stretch")

        f_lvl = st.multiselect("Filter FYP level", sorted(assign_df["fyp_level"].unique()),
                               default=sorted(assign_df["fyp_level"].unique()))
        view = assign_df[assign_df["fyp_level"].isin(f_lvl)]
        st.dataframe(view.style.background_gradient(cmap="RdYlGn", subset=["matching_score"]),
                     width="stretch", hide_index=True, height=520)

    with tab_load:
        st.subheader("Workload per lecturer (supervise + examine, FYP1 + FYP2)")
        chart = load_df.set_index("lecturer")[["total_supervise", "total_examine"]]
        chart.columns = ["Supervising", "Examining"]
        st.bar_chart(chart, stack=True, color=["#4C78A8", "#F58518"])
        st.dataframe(load_df, width="stretch", hide_index=True)
        st.caption(f"L_j = supervising_j + examining_j.  Fairness gap = L_max − L_min = {hs.metrics['gap']}.")

    with tab_conv:
        st.subheader("Harmony Search convergence (best objective in memory)")
        st.line_chart(pd.DataFrame({"best objective Z": hs.history}))
        st.caption(f"{len(hs.history) - 1} iterations in {hs.runtime:.2f} s.")

    sheets = {"Assignment": assign_df, "Workload": load_df,
              "Similarity Matrix": M.similarity_table(students, lecturers, S), "Summary": summary_df}
    if prob.name_check is not None and len(prob.name_check):
        sheets["Name Matching"] = prob.name_check
    if rc is not None and len(rc):
        sheets["Teaching Rule Check"] = rc
    if "CP-SAT" in results:
        sheets["Assignment (CP-SAT)"] = M.assignment_table(students, lecturers, prob, results["CP-SAT"].assignment)
    xlsx_mime = XLSX_MIME
    with tab_room:
        room_ui(assign_df)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Student list, faculty format (dropdown, CAPITALS)",
                       M.export_official_workbook(students, lecturers, prob, a,
                                                  {"FYP1": code_fyp1.strip() or "FYP1",
                                                   "FYP2": code_fyp2.strip() or "FYP2"}),
                       "FYP_StudentList_Examiner.xlsx", xlsx_mime, type="primary")
    d2.download_button("⬇️ Full analysis results (Excel)", M.export_excel(sheets),
                       "FYP_Examiner_Assignment.xlsx", xlsx_mime)
    st.caption("Faculty format: SUPERVISOR sheet (official names + live workload counts), one sheet per "
               "group, and an ALL sheet. Supervisor and Examiner cells are dropdowns, so you can still "
               "change an assignment by hand and the counts update.")

with tab_how:
    st.markdown(r"""
### Workflow
1. **Input** – student project title (+ optional description) and each lecturer's expertise.
2. **SBERT** – each text becomes a numeric vector (embedding) that captures its meaning.
3. **Cosine similarity** – $\text{cos}(A,B)=\dfrac{A\cdot B}{\lVert A\rVert\,\lVert B\rVert}$ gives a matching score $s_{ij}$.
4. **Harmony Search** chooses one examiner per student.

### Model
Decision: $x_{ij}=1$ if lecturer $j$ examines student $i$.

**Hard constraints**
- each student has exactly one examiner: $\sum_j x_{ij}=1$
- examiner ≠ supervisor
- **teaching rule:** a lecturer who teaches a group never examines students of that group
  ($x_{ij}=0$ if lecturer $j$ teaches student $i$'s group)
- **FYP2 continuity:** a student who already has an examiner (from FYP1) keeps them: $x_{i,e_i}=1$.
  Only students without an examiner are optimised, but locked students still count toward workload.
- workload $L_j = \text{supervising}_j + \sum_i x_{ij} \le$ max load (default **20**, FYP1 + FYP2)
- optional equal-workload band: $\lfloor T\rfloor - s \le L_j \le \lceil T\rceil + s$, where
  $T = (\text{total supervision} + \text{students}) / \text{lecturers}$

**Objective** (maximise)
$$Z=\sum_i\sum_j s_{ij}x_{ij}\;-\;w\,(L_{max}-L_{min})$$

### Harmony Search
| Parameter | Meaning |
|---|---|
| HMS | number of solutions kept in memory |
| HMCR | chance a student's examiner is copied from memory (else random) |
| PAR | chance the copied examiner is "pitch-adjusted" to a neighbour in that student's ranked candidate list (± bandwidth) |
| Iterations | number of new harmonies improvised |

| Local-search rate | share of new harmonies polished by swap / relocate / leveling moves (hybrid HS) |

Each new harmony is built **capacity-safe**: students are placed in random order, and if the chosen examiner is
full the student gets their best examiner who still has room. It is then repaired for the band minimum,
optionally polished by local search, and replaces the **worst** harmony in memory if it scores better.
Tick *CP-SAT* in the sidebar to compare against an exact solver.

### Presentation rooms (tab 7)
- Sessions are **morning only** (default 8.30–12.15, 15 min per student, 30 min break around 10.00).
- **Hard:** the examiner hears every one of their students. Each examiner sits in one room for a continuous
  run of students, so no examiner is ever in two rooms at once.
- **Soft:** the SV also attends. The SV cannot attend if they are examining in another room at that time
  (**examiner duty comes first**), or if two of their students present at the same time.
- Simulated annealing reorders students inside a run, reorders runs inside a room, and moves or swaps runs
  between rooms to maximise the number of presentations the SV can attend. More mornings are added only if the
  students do not fit.
""")
    st.markdown("#### Worked example from the poster (3-dimensional toy embeddings)")
    A = [0.8, 0.6, 0.2]
    toy = {"Dr Chen": [0.9, 0.5, 0.3], "Dr Devi": [0.3, 0.8, 0.7], "Dr Eva": [0.6, 0.4, 0.8]}
    st.dataframe(pd.DataFrame([{"Panel member": k, "embedding": str(v), "cosine with Student A": round(M.cosine(A, v), 4)}
                               for k, v in toy.items()]), hide_index=True)
