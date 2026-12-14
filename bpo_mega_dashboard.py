import io
import math
import random
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from openpyxl.styles import Alignment, Font, PatternFill
from ortools.sat.python import cp_model

st.set_page_config(page_title="BPO WFM Command Center", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #101010; color: #F5F5F5; }
[data-testid="stSidebar"] { background-color: #181818; border-right: 1px solid #2A2A2A; }
div[data-testid="stMetric"] {
    background-color: #202020; border: 1px solid #303030;
    border-left: 4px solid #C6FF00; padding: 14px 18px; border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

DAYS_ORDER = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

def calculate_erlang_c(calls_per_hour, aht_sec, target_sl=0.80, target_asa_sec=20, shrinkage=0.25):
    if calls_per_hour <= 0 or aht_sec <= 0:
        return 1, 100.0, 0.0
    u = (calls_per_hour * aht_sec) / 3600.0
    agents = max(1, math.ceil(u))
    while agents < 500:
        rho = u / agents
        if rho < 1.0:
            sum_terms = sum((u ** k) / math.factorial(k) for k in range(agents))
            top_term = ((u ** agents) / math.factorial(agents)) * (1.0 / (1.0 - rho))
            pw = top_term / (sum_terms + top_term)
            sl = 1.0 - pw * math.exp(-(agents - u) * (target_asa_sec / aht_sec))
            asa = (pw * aht_sec) / (agents * (1.0 - rho))
            if sl >= target_sl:
                return math.ceil(agents / max(0.05, 1.0 - shrinkage)), round(sl * 100, 1), round(asa, 1)
        agents += 1
    return agents, 0.0, 0.0

def load_from_excel(file_obj):
    st.session_state.df_slots = pd.read_excel(file_obj, sheet_name="Client_Shift_Slots")
    st.session_state.df_agents = pd.read_excel(file_obj, sheet_name="Agent_Rules")
    st.session_state.df_prefs = pd.read_excel(file_obj, sheet_name="Agent_Preferences")

def init_state():
    if "df_slots" not in st.session_state:
        if os.path.exists("BPO_Dummy_Input_Data.xlsx"):
            load_from_excel("BPO_Dummy_Input_Data.xlsx")
        else:
            configs = [("08:00 - 17:00", "English_Voice", 4), ("15:00 - 00:00", "English_Voice", 4),
                       ("10:00 - 19:00", "Arabic_Chat", 3), ("12:00 - 21:00", "Tier2_Escalations", 2)]
            rows = []
            for d in DAYS_ORDER:
                for st_time, skill, base_req in configs:
                    req = max(1, base_req - 1) if d in ["Friday", "Saturday"] else base_req
                    rows.append({"Day": d, "Shift_Time": st_time, "Required_Skill": skill, "Required_Headcount": req, "Max_Headcount": req + 1})
            st.session_state.df_slots = pd.DataFrame(rows)

            agent_rows = []
            for i in range(1, 21):
                skills = "English_Voice, Tier2_Escalations" if i % 5 == 0 else ("Arabic_Chat, English_Voice" if i % 3 == 0 else ("Arabic_Chat" if i % 4 == 0 else "English_Voice"))
                agent_rows.append({"Agent_Name": f"Agent_{i:02d}", "Team_Lead": f"TL_{(i % 3) + 1}", "Skills": skills,
                                   "KPI_Score": round(82.0 + (i * 0.85) % 17.5, 1), "KPI_Weight": round(1.0 + (i % 4) * 0.2, 2), "Min_Shifts": 5, "Max_Shifts": 5})
            st.session_state.df_agents = pd.DataFrame(agent_rows)

            random.seed(2026)
            shift_times = st.session_state.df_slots["Shift_Time"].unique().tolist()
            pref_rows = []
            for _, ag in st.session_state.df_agents.iterrows():
                row = {"Agent_Name": ag["Agent_Name"]}
                off_start = random.randint(0, 5)
                off_days = [DAYS_ORDER[off_start], DAYS_ORDER[off_start + 1]]
                pref_shift = random.choice(shift_times)
                for d in DAYS_ORDER:
                    for st_time in shift_times:
                        col = f"{d}_{st_time}"
                        row[col] = -10 if d in off_days else (3 if st_time == pref_shift else 1)
                pref_rows.append(row)
            st.session_state.df_prefs = pd.DataFrame(pref_rows)

import os
init_state()

def run_wfm_solver(df_slots, df_agents, df_prefs, enforce_consec_off=True, enforce_no_clopen=True, sla_weight=10000):
    model = cp_model.CpModel()
    agents = df_agents["Agent_Name"].tolist()
    agent_skills = {r["Agent_Name"]: [s.strip() for s in str(r["Skills"]).split(",")] for _, r in df_agents.iterrows()}
    agent_weights = dict(zip(df_agents["Agent_Name"], df_agents["KPI_Weight"]))
    agent_limits = {r["Agent_Name"]: {"min": int(r["Min_Shifts"]), "max": int(r["Max_Shifts"])} for _, r in df_agents.iterrows()}

    slots, req_hc = [], {}
    for _, r in df_slots.iterrows():
        key = (r["Day"], r["Shift_Time"], r["Required_Skill"])
        slots.append(key)
        req_hc[key] = {"min": int(r["Required_Headcount"]), "max": int(r["Max_Headcount"])}

    df_prefs_idx = df_prefs.set_index("Agent_Name")
    preferences = {}
    for a in agents:
        for (d, st_time, sk) in slots:
            col = f"{d}_{st_time}"
            preferences[(a, d, st_time, sk)] = int(df_prefs_idx.loc[a, col]) if col in df_prefs_idx.columns else 1

    work = {}
    for a in agents:
        for key in slots:
            d, st_time, sk = key
            var = model.new_bool_var(f"w_{a}_{d}_{st_time}_{sk}")
            work[(a, *key)] = var
            if sk not in agent_skills[a] or preferences[(a, *key)] <= -99:
                model.add(var == 0)

    shortfall = {key: model.new_int_var(0, req_hc[key]["min"], f"gap_{key}") for key in slots}

    for key in slots:
        assigned = sum(work[(a, *key)] for a in agents)
        model.add(assigned + shortfall[key] >= req_hc[key]["min"])
        model.add(assigned <= req_hc[key]["max"])

    works_day = {}
    for a in agents:
        for d in DAYS_ORDER:
            day_vars = [work[(a, day, st_t, sk)] for (day, st_t, sk) in slots if day == d]
            wd = model.new_bool_var(f"wd_{a}_{d}")
            works_day[(a, d)] = wd
            model.add(sum(day_vars) == wd)

    for a in agents:
        model.add_linear_constraint(sum(works_day[(a, d)] for d in DAYS_ORDER), agent_limits[a]["min"], agent_limits[a]["max"])

    if enforce_consec_off:
        for a in agents:
            off_starts = []
            for i in range(len(DAYS_ORDER)):
                today, yesterday = DAYS_ORDER[i], DAYS_ORDER[(i - 1) % len(DAYS_ORDER)]
                so = model.new_bool_var(f"so_{a}_{today}")
                model.add(works_day[(a, yesterday)] - works_day[(a, today)] <= so)
                off_starts.append(so)
            model.add(sum(off_starts) <= 1)

    if enforce_no_clopen:
        for a in agents:
            for i in range(len(DAYS_ORDER) - 1):
                today, tomorrow = DAYS_ORDER[i], DAYS_ORDER[i + 1]
                t_shifts = sorted(list(set(st_t for (d, st_t, _) in slots if d == today)))
                tm_shifts = sorted(list(set(st_t for (d, st_t, _) in slots if d == tomorrow)))
                if len(t_shifts) > 1 and len(tm_shifts) > 1:
                    late_v = [work[(a, today, t_shifts[-1], sk)] for (d, st_t, sk) in slots if d == today and st_t == t_shifts[-1]]
                    early_v = [work[(a, tomorrow, tm_shifts[0], sk)] for (d, st_t, sk) in slots if d == tomorrow and st_t == tm_shifts[0]]
                    model.add(sum(late_v) + sum(early_v) <= 1)

    sla_pen = sum(shortfall[key] * sla_weight for key in slots)
    pref_rew = sum(work[(a, *key)] * int(preferences[(a, *key)] * 10 * agent_weights[a]) for a in agents for key in slots)
    model.maximize(pref_rew - sla_pen)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 20.0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    roster_rows, heatmap_rows, break_rows, bid_stats = [], [], [], []
    pref_hits, neutral_hits, off_overrides = 0, 0, 0

    for a in agents:
        r_row = {"Agent Name": a, "Team Lead": df_agents.loc[df_agents["Agent_Name"] == a, "Team_Lead"].values[0],
                 "Skills": ", ".join(agent_skills[a]), "KPI Score": df_agents.loc[df_agents["Agent_Name"] == a, "KPI_Score"].values[0]}
        worked, a_pref, a_neut, a_over = 0, 0, 0, 0
        for d in DAYS_ORDER:
            assigned_text, shift_code = "OFF", 0
            for (day, st_time, sk) in slots:
                if day == d and solver.value(work[(a, day, st_time, sk)]) == 1:
                    assigned_text = f"{st_time} ({sk})"
                    worked += 1
                    bid_val = preferences[(a, day, st_time, sk)]
                    if bid_val >= 3:
                        pref_hits += 1; a_pref += 1
                    elif bid_val >= 0:
                        neutral_hits += 1; a_neut += 1
                    else:
                        off_overrides += 1; a_over += 1
                    unique_times = sorted(df_slots["Shift_Time"].unique().tolist())
                    shift_code = unique_times.index(st_time) + 1
                    stagger = (agents.index(a) % 4) * 15
                    s_hr = int(st_time.split(":")[0])
                    break_rows.append({"Day": d, "Agent Name": a, "Skill_Queue": sk, "Shift_Time": st_time,
                                       "Break_1 (15m)": f"{(s_hr + 2) % 24:02d}:{stagger:02d}",
                                       "Lunch (60m)": f"{(s_hr + 4) % 24:02d}:{stagger:02d}",
                                       "Break_2 (15m)": f"{(s_hr + 7) % 24:02d}:{stagger:02d}"})
                    break
            r_row[d] = assigned_text
            heatmap_rows.append({"Agent": a, "Day": d, "Assignment": assigned_text, "Shift_Code": shift_code})
        r_row["Working Days"] = worked
        r_row["OFF Days"] = 7 - worked
        roster_rows.append(r_row)
        bid_stats.append({"Agent": a, "Preferred Shifts Won": a_pref, "Neutral Shifts": a_neut, "Off-Day Overrides": a_over})

    coverage_rows = []
    for key in slots:
        d, st_time, sk = key
        sched_agents = [a for a in agents if solver.value(work[(a, *key)]) == 1]
        gap = solver.value(shortfall[key])
        coverage_rows.append({"Day": d, "Shift_Time": st_time, "Skill_Queue": sk, "Client_Required": req_hc[key]["min"],
                              "Scheduled": len(sched_agents), "SLA_Gap": gap, "Assigned_Agents": ", ".join(sched_agents)})

    return {"status": solver.status_name(status), "df_roster": pd.DataFrame(roster_rows), "df_coverage": pd.DataFrame(coverage_rows),
            "df_breaks": pd.DataFrame(break_rows), "df_heatmap": pd.DataFrame(heatmap_rows), "df_bids": pd.DataFrame(bid_stats),
            "summary": {"pref_hits": pref_hits, "neutral_hits": neutral_hits, "off_overrides": off_overrides}}

with st.sidebar:
    st.markdown("## 📂 Upload Input Excel")
    uploaded_excel = st.file_uploader("Upload BPO_Dummy_Input_Data.xlsx", type=["xlsx"])
    if uploaded_excel is not None:
        load_from_excel(uploaded_excel)
        st.success("Loaded uploaded Excel data!")

    st.divider()
    st.markdown("## ⚙️ Solver Rules")
    consec_off = st.toggle("Enforce Consecutive 2 Days Off", value=True)
    no_clopen = st.toggle("Block Clopening (Min Rest)", value=True)

    st.divider()
    st.markdown("### 🧮 Erlang-C Calculator")
    c_vol = st.number_input("Calls / Hr", 5, 2000, 85, 5)
    c_aht = st.number_input("AHT (sec)", 30, 1800, 240, 10)
    c_sl = st.slider("Target SLA (%)", 60, 99, 80) / 100.0
    c_shrink = st.slider("Shrinkage (%)", 0, 50, 25) / 100.0
    rec_hc, est_sl, est_asa = calculate_erlang_c(c_vol, c_aht, c_sl, 20, c_shrink)
    st.info(f"**Required:** `{rec_hc} Agents` (SLA: `{est_sl}%`)")

results = run_wfm_solver(st.session_state.df_slots, st.session_state.df_agents, st.session_state.df_prefs, consec_off, no_clopen)
st.title("📡 Enterprise BPO WFM Command Center")

if results:
    df_roster, df_coverage = results["df_roster"], results["df_coverage"]
    total_req = int(df_coverage["Client_Required"].sum())
    total_gaps = int(df_coverage["SLA_Gap"].sum())
    sla_pct = round(((total_req - total_gaps) / max(1, total_req)) * 100, 1)
    k1, k2, k3 = st.columns(3)
    k1.metric("Client SLA Coverage", f"{sla_pct}%")
    k2.metric("Preferred Shifts Won", results["summary"]["pref_hits"])
    k3.metric("Solver Status", results["status"])
    st.dataframe(df_roster, use_container_width=True)
