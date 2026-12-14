import io
import math
import os
import random
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from openpyxl.styles import Alignment, Font, PatternFill
from ortools.sat.python import cp_model

# =============================================================================
# 1. PAGE CONFIG & HIGH-CONTRAST DARK WFM STYLING
# =============================================================================
st.set_page_config(
    page_title="BPO WFM Command Center | Mega-Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #101010; color: #F5F5F5; }
    [data-testid="stSidebar"] { background-color: #181818; border-right: 1px solid #2A2A2A; }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {
        color: #E5E5E5 !important;
    }
    div[data-testid="stMetric"] {
        background-color: #202020;
        border: 1px solid #303030;
        border-left: 4px solid #C6FF00;
        padding: 14px 18px;
        border-radius: 8px;
    }
    div[data-testid="stMetric"] label { color: #B0B0B0 !important; font-size: 0.85rem !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #FFFFFF !important; font-size: 1.65rem !important; }
    button[data-baseweb="tab"] p { color: #E0E0E0 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #C6FF00 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

DAYS_ORDER = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


# =============================================================================
# 2. ERLANG-C + SHRINKAGE ENGINE
# =============================================================================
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
                req_with_shrink = math.ceil(agents / max(0.05, 1.0 - shrinkage))
                return req_with_shrink, round(sl * 100, 1), round(asa, 1)
        agents += 1
    return agents, 0.0, 0.0


# =============================================================================
# 3. LOAD EXCEL OR INITIALIZE REALISTIC MULTI-QUEUE BPO DATASET
# =============================================================================
def load_from_excel(file_obj):
    st.session_state.df_slots = pd.read_excel(file_obj, sheet_name="Client_Shift_Slots")
    st.session_state.df_agents = pd.read_excel(file_obj, sheet_name="Agent_Rules")
    st.session_state.df_prefs = pd.read_excel(file_obj, sheet_name="Agent_Preferences")


def init_wfm_state():
    if "df_slots" not in st.session_state:
        if os.path.exists("BPO_Dummy_Input_Data.xlsx"):
            load_from_excel("BPO_Dummy_Input_Data.xlsx")
            return

        configs = [
            ("08:00 - 17:00", "English_Voice", 4),
            ("15:00 - 00:00", "English_Voice", 4),
            ("10:00 - 19:00", "Arabic_Chat", 3),
            ("12:00 - 21:00", "Tier2_Escalations", 2),
        ]
        rows = []
        for d in DAYS_ORDER:
            for st_time, skill, base_req in configs:
                req = max(1, base_req - 1) if d in ["Friday", "Saturday"] else base_req
                rows.append({
                    "Day": d,
                    "Shift_Time": st_time,
                    "Required_Skill": skill,
                    "Required_Headcount": req,
                    "Max_Headcount": req + 1,
                })
        st.session_state.df_slots = pd.DataFrame(rows)

    if "df_agents" not in st.session_state:
        agent_rows = []
        for i in range(1, 21):
            if i % 5 == 0:
                skills = "English_Voice, Tier2_Escalations"
            elif i % 3 == 0:
                skills = "Arabic_Chat, English_Voice"
            elif i % 4 == 0:
                skills = "Arabic_Chat"
            else:
                skills = "English_Voice"

            agent_rows.append({
                "Agent_Name": f"Agent_{i:02d}",
                "Team_Lead": f"TL_{(i % 3) + 1}",
                "Skills": skills,
                "KPI_Score": round(82.0 + (i * 0.85) % 17.5, 1),
                "KPI_Weight": round(1.0 + (i % 4) * 0.2, 2),
                "Min_Shifts": 5,
                "Max_Shifts": 5,
            })
        st.session_state.df_agents = pd.DataFrame(agent_rows)

    if "df_prefs" not in st.session_state:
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
                    if d in off_days:
                        row[col] = -10
                    elif st_time == pref_shift:
                        row[col] = 3
                    else:
                        row[col] = 1
            pref_rows.append(row)
        st.session_state.df_prefs = pd.DataFrame(pref_rows)


# =============================================================================
# 4. CP-SAT OPTIMIZER + BREAK/LUNCH ENGINE
# =============================================================================
def run_wfm_solver(df_slots, df_agents, df_prefs, enforce_consec_off=True, enforce_no_clopen=True, sla_weight=10000):
    model = cp_model.CpModel()

    agents = df_agents["Agent_Name"].tolist()
    agent_skills = {
        r["Agent_Name"]: [s.strip() for s in str(r["Skills"]).split(",")]
        for _, r in df_agents.iterrows()
    }
    agent_weights = dict(zip(df_agents["Agent_Name"], df_agents["KPI_Weight"]))
    agent_limits = {
        r["Agent_Name"]: {"min": int(r["Min_Shifts"]), "max": int(r["Max_Shifts"])}
        for _, r in df_agents.iterrows()
    }

    slots = []
    req_hc = {}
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
        model.add_linear_constraint(
            sum(works_day[(a, d)] for d in DAYS_ORDER),
            agent_limits[a]["min"],
            agent_limits[a]["max"],
        )

    if enforce_consec_off:
        for a in agents:
            off_starts = []
            for i in range(len(DAYS_ORDER)):
                today = DAYS_ORDER[i]
                yesterday = DAYS_ORDER[(i - 1) % len(DAYS_ORDER)]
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
        r_row = {
            "Agent Name": a,
            "Team Lead": df_agents.loc[df_agents["Agent_Name"] == a, "Team_Lead"].values[0],
            "Skills": ", ".join(agent_skills[a]),
            "KPI Score": df_agents.loc[df_agents["Agent_Name"] == a, "KPI_Score"].values[0],
        }
        worked = 0
        a_pref, a_neut, a_over = 0, 0, 0

        for d in DAYS_ORDER:
            assigned_text = "OFF"
            shift_code = 0
            for (day, st_time, sk) in slots:
                if day == d and solver.value(work[(a, day, st_time, sk)]) == 1:
                    assigned_text = f"{st_time} ({sk})"
                    worked += 1
                    bid_val = preferences[(a, day, st_time, sk)]
                    if bid_val >= 3:
                        pref_hits += 1
                        a_pref += 1
                    elif bid_val >= 0:
                        neutral_hits += 1
                        a_neut += 1
                    else:
                        off_overrides += 1
                        a_over += 1

                    unique_times = sorted(df_slots["Shift_Time"].unique().tolist())
                    shift_code = unique_times.index(st_time) + 1

                    stagger = (agents.index(a) % 4) * 15
                    s_hr = int(st_time.split(":")[0])
                    break_rows.append({
                        "Day": d,
                        "Agent Name": a,
                        "Skill_Queue": sk,
                        "Shift_Time": st_time,
                        "Break_1 (15m)": f"{(s_hr + 2) % 24:02d}:{stagger:02d}",
                        "Lunch (60m)": f"{(s_hr + 4) % 24:02d}:{stagger:02d}",
                        "Break_2 (15m)": f"{(s_hr + 7) % 24:02d}:{stagger:02d}",
                    })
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
        coverage_rows.append({
            "Day": d,
            "Shift_Time": st_time,
            "Skill_Queue": sk,
            "Client_Required": req_hc[key]["min"],
            "Scheduled": len(sched_agents),
            "SLA_Gap": gap,
            "Fill_Rate_%": round((len(sched_agents) / max(1, req_hc[key]["min"])) * 100, 1),
            "Assigned_Agents": ", ".join(sched_agents),
        })

    return {
        "status": solver.status_name(status),
        "df_roster": pd.DataFrame(roster_rows),
        "df_coverage": pd.DataFrame(coverage_rows),
        "df_breaks": pd.DataFrame(break_rows),
        "df_heatmap": pd.DataFrame(heatmap_rows),
        "df_bids": pd.DataFrame(bid_stats),
        "summary": {
            "pref_hits": pref_hits,
            "neutral_hits": neutral_hits,
            "off_overrides": off_overrides,
        },
    }


# =============================================================================
# 5. MULTI-TAB EXCEL EXPORT
# =============================================================================
def generate_excel_report(res):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        res["df_roster"].to_excel(writer, sheet_name="Published_Roster_Sun_Sat", index=False)
        res["df_coverage"].to_excel(writer, sheet_name="Client_SLA_Coverage", index=False)
        res["df_breaks"].to_excel(writer, sheet_name="Breaks_And_Lunches", index=False)
        res["df_bids"].to_excel(writer, sheet_name="Agent_Bid_Satisfaction", index=False)

        ws = writer.sheets["Published_Roster_Sun_Sat"]
        hdr_fill = PatternFill(start_color="101010", end_color="101010", fill_type="solid")
        hdr_font = Font(bold=True, color="C6FF00")
        off_fill = PatternFill(start_color="2A2A2A", end_color="2A2A2A", fill_type="solid")
        off_font = Font(bold=True, color="BBBBBB")
        shift_fill = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
        shift_font = Font(bold=True, color="1E4620")

        for c_idx in range(1, len(res["df_roster"].columns) + 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center")

        for r_idx in range(2, len(res["df_roster"]) + 2):
            for c_idx in range(5, 12):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.alignment = Alignment(horizontal="center")
                if cell.value == "OFF":
                    cell.fill = off_fill
                    cell.font = off_font
                else:
                    cell.fill = shift_fill
                    cell.font = shift_font

        for sheet_name in writer.sheets:
            sheet = writer.sheets[sheet_name]
            for col in sheet.columns:
                max_len = max(len(str(cell.value or "")) for cell in col) + 4
                sheet.column_dimensions[col[0].column_letter].width = max_len

    return buf.getvalue()


# =============================================================================
# 6. SIDEBAR CONTROLS, EXCEL UPLOADER & ERLANG-C CALCULATOR
# =============================================================================
init_wfm_state()

with st.sidebar:
    st.markdown("## 📂 Upload Input Excel")
    uploaded_excel = st.file_uploader("Upload WFM Input Workbook (.xlsx)", type=["xlsx"])
    if uploaded_excel is not None:
        load_from_excel(uploaded_excel)
        st.success("Loaded uploaded Excel data!")

    st.divider()
    st.markdown("## ⚙️ WFM Solver Controls")
    consec_off = st.toggle("Enforce Consecutive 2 Days Off", value=True)
    no_clopen = st.toggle("Block Clopening (Min Rest)", value=True)
    sla_priority = st.select_slider(
        "Optimization Priority Balance",
        options=["Balanced", "SLA First (Standard)", "Strict Client SLA"],
        value="SLA First (Standard)",
    )
    sla_weight_map = {"Balanced": 500, "SLA First (Standard)": 10000, "Strict Client SLA": 100000}

    st.divider()
    st.markdown("### 🧮 Quick Erlang-C Calculator")
    c_vol = st.number_input("Forecasted Calls / Hr", min_value=5, max_value=2000, value=85, step=5)
    c_aht = st.number_input("Avg Handle Time (sec)", min_value=30, max_value=1800, value=240, step=10)
    c_sl = st.slider("Target SLA (%)", 60, 99, 80) / 100.0
    c_asa = st.number_input("Target Speed of Answer (sec)", min_value=5, max_value=120, value=20)
    c_shrink = st.slider("Shrinkage Buffer (%)", 0, 50, 25) / 100.0

    rec_hc, est_sl, est_asa = calculate_erlang_c(c_vol, c_aht, c_sl, c_asa, c_shrink)
    st.info(f"**Required Headcount:** `{rec_hc} Agents`\n\nEst. SLA: `{est_sl}%` | Est. ASA: `{est_asa}s`")

    st.divider()
    st.markdown("### 🔍 Dashboard Filters")
    selected_tl = st.multiselect(
        "Filter by Team Lead",
        options=sorted(st.session_state.df_agents["Team_Lead"].unique().tolist()),
        default=sorted(st.session_state.df_agents["Team_Lead"].unique().tolist()),
    )
    selected_queue = st.multiselect(
        "Filter by Skill / Queue",
        options=sorted(st.session_state.df_slots["Required_Skill"].unique().tolist()),
        default=sorted(st.session_state.df_slots["Required_Skill"].unique().tolist()),
    )

# =============================================================================
# 7. RUN SOLVER & RENDER HEADER
# =============================================================================
results = run_wfm_solver(
    st.session_state.df_slots,
    st.session_state.df_agents,
    st.session_state.df_prefs,
    enforce_consec_off=consec_off,
    enforce_no_clopen=no_clopen,
    sla_weight=sla_weight_map[sla_priority],
)

st.title("📡 Enterprise BPO Workforce Management Command Center")
st.caption("Real-Time CP-SAT Shift Optimization • Multi-Skill SLA Coverage • Break Concurrency • Agent Self-Service Bidding")

if results is None:
    st.error("Solver could not find a feasible schedule. Check agent min/max shift limits in Tab 5.")
    st.stop()

df_roster = results["df_roster"]
df_coverage = results["df_coverage"]
df_breaks = results["df_breaks"]
df_heatmap = results["df_heatmap"]
df_bids = results["df_bids"]

filtered_roster = df_roster[df_roster["Team Lead"].isin(selected_tl)]
filtered_coverage = df_coverage[df_coverage["Skill_Queue"].isin(selected_queue)]

# =============================================================================
# 8. EXECUTIVE KPI RIBBON (5 METRICS)
# =============================================================================
total_req = int(df_coverage["Client_Required"].sum())
total_gaps = int(df_coverage["SLA_Gap"].sum())
sla_pct = round(((total_req - total_gaps) / max(1, total_req)) * 100, 1)

total_worked_shifts = int(df_roster["Working Days"].sum())
pref_pct = round((results["summary"]["pref_hits"] / max(1, total_worked_shifts)) * 100, 1)
max_capacity = int(st.session_state.df_agents["Max_Shifts"].sum())
util_pct = round((total_worked_shifts / max(1, max_capacity)) * 100, 1)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Client SLA Coverage", f"{sla_pct}%", delta="100% Target Met" if total_gaps == 0 else f"-{total_gaps} Shortfall", delta_color="normal" if total_gaps == 0 else "inverse")
k2.metric("1st-Choice Bid Win Rate", f"{pref_pct}%", delta=f"{results['summary']['pref_hits']} Preferred Shifts")
k3.metric("Floor Utilization", f"{util_pct}%", delta=f"{total_worked_shifts} / {max_capacity} Shifts")
k4.metric("Off-Day Overrides", f"{results['summary']['off_overrides']}", delta="Soft Offs Overridden for SLA", delta_color="off")
k5.metric("Solver Engine Status", results["status"], delta="CP-SAT Optimal")

st.markdown("---")

# =============================================================================
# 9. ALL 5 INTERACTIVE MEGA-DASHBOARD TABS
# =============================================================================
tab_exec, tab_roster, tab_breaks, tab_bid, tab_config = st.tabs([
    "📈 1. Executive Analytics & Visuals",
    "📅 2. Sun–Sat Published Floor Roster",
    "☕ 3. Intraday Break & Lunch Concurrency",
    "🙋‍♂️ 4. Agent Shift Bidding Portal",
    "🛠️ 5. Client Slots & Agent Rules Editor",
])

with tab_exec:
    row1_col1, row1_col2 = st.columns([3, 2])

    with row1_col1:
        st.subheader("Client Demand vs. Scheduled Headcount (Sun – Sat)")
        daily_agg = filtered_coverage.groupby("Day", as_index=False)[["Client_Required", "Scheduled"]].sum()
        daily_agg["Day"] = pd.Categorical(daily_agg["Day"], categories=DAYS_ORDER, ordered=True)
        daily_agg = daily_agg.sort_values("Day")

        fig_sla = go.Figure()
        fig_sla.add_trace(go.Bar(x=daily_agg["Day"], y=daily_agg["Client_Required"], name="Client Required", marker_color="#FF8A30"))
        fig_sla.add_trace(go.Bar(x=daily_agg["Day"], y=daily_agg["Scheduled"], name="Scheduled Agents", marker_color="#C6FF00"))
        fig_sla.update_layout(
            barmode="group", paper_bgcolor="#1A1A1A", plot_bgcolor="#1A1A1A",
            font=dict(color="#E0E0E0"), height=360, margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_sla, use_container_width=True)

    with row1_col2:
        st.subheader("Scheduled Shifts by Skill Queue")
        queue_agg = filtered_coverage.groupby("Skill_Queue", as_index=False)["Scheduled"].sum()
        fig_donut = px.pie(
            queue_agg, names="Skill_Queue", values="Scheduled", hole=0.55,
            color_discrete_sequence=["#C6FF00", "#00D9FF", "#A78BFA", "#FF8A30"],
        )
        fig_donut.update_layout(paper_bgcolor="#1A1A1A", plot_bgcolor="#1A1A1A", font=dict(color="#E0E0E0"), height=360, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_donut, use_container_width=True)

    row2_col1, row2_col2 = st.columns([3, 2])

    with row2_col1:
        st.subheader("Weekly Floor Shift & Off-Day Matrix Heatmap")
        hm_filtered = df_heatmap[df_heatmap["Agent"].isin(filtered_roster["Agent Name"])]
        hm_pivot = hm_filtered.pivot(index="Agent", columns="Day", values="Shift_Code")[DAYS_ORDER]
        hm_text = hm_filtered.pivot(index="Agent", columns="Day", values="Assignment")[DAYS_ORDER]

        fig_hm = go.Figure(data=go.Heatmap(
            z=hm_pivot.values, x=DAYS_ORDER, y=hm_pivot.index.tolist(),
            text=hm_text.values, texttemplate="%{text}", textfont={"size": 10},
            colorscale=[[0.0, "#262626"], [0.25, "#00D9FF"], [0.5, "#C6FF00"], [0.75, "#A78BFA"], [1.0, "#FF8A30"]],
            showscale=False,
        ))
        fig_hm.update_layout(paper_bgcolor="#1A1A1A", plot_bgcolor="#1A1A1A", font=dict(color="#E0E0E0"), height=460, margin=dict(l=20, r=20, t=20, b=20), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_hm, use_container_width=True)

    with row2_col2:
        st.subheader("Agent Preference Satisfaction Breakdown")
        bids_filtered = df_bids[df_bids["Agent"].isin(filtered_roster["Agent Name"])]
        fig_bids = go.Figure()
        fig_bids.add_trace(go.Bar(y=bids_filtered["Agent"], x=bids_filtered["Preferred Shifts Won"], name="1st Choice (+3)", orientation="h", marker_color="#C6FF00"))
        fig_bids.add_trace(go.Bar(y=bids_filtered["Agent"], x=bids_filtered["Neutral Shifts"], name="Available (+1)", orientation="h", marker_color="#00D9FF"))
        fig_bids.add_trace(go.Bar(y=bids_filtered["Agent"], x=bids_filtered["Off-Day Overrides"], name="Off-Day Override", orientation="h", marker_color="#FF8A30"))
        fig_bids.update_layout(
            barmode="stack", paper_bgcolor="#1A1A1A", plot_bgcolor="#1A1A1A",
            font=dict(color="#E0E0E0"), height=460, margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bids, use_container_width=True)

with tab_roster:
    c_head, c_dl = st.columns([3, 1])
    with c_head:
        st.subheader("Published Weekly Floor Roster (Sunday – Saturday)")
    with c_dl:
        excel_data = generate_excel_report(results)
        st.download_button(
            label="📥 Export Full WFM Excel Workbook",
            data=excel_data,
            file_name="Enterprise_BPO_WFM_Roster.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

    def highlight_roster(val):
        if val == "OFF":
            return "background-color: #262626; color: #888888; font-weight: bold;"
        elif "(" in str(val):
            return "background-color: #1E352F; color: #C6FF00; font-weight: bold;"
        return ""

    st.dataframe(filtered_roster.style.map(highlight_roster, subset=DAYS_ORDER), use_container_width=True, height=520)
    st.subheader("Client Interval SLA Coverage Audit")
    st.dataframe(filtered_coverage, use_container_width=True)

with tab_breaks:
    st.subheader("Intraday Break & Lunch Staggering Monitor")
    inspect_day = st.selectbox("Select Day to Inspect Break Concurrency:", DAYS_ORDER)

    day_breaks = df_breaks[df_breaks["Day"] == inspect_day]
    if not day_breaks.empty:
        b1_counts = day_breaks["Break_1 (15m)"].value_counts().rename("Break 1 (15m)")
        lunch_counts = day_breaks["Lunch (60m)"].value_counts().rename("Lunch (60m)")
        b2_counts = day_breaks["Break_2 (15m)"].value_counts().rename("Break 2 (15m)")
        conc_df = pd.concat([b1_counts, lunch_counts, b2_counts], axis=1).fillna(0).sort_index().reset_index()
        conc_df.rename(columns={"index": "Time_Slot"}, inplace=True)

        fig_brk = go.Figure()
        for col_name, color in [("Break 1 (15m)", "#00D9FF"), ("Lunch (60m)", "#FF8A30"), ("Break 2 (15m)", "#A78BFA")]:
            fig_brk.add_trace(go.Bar(x=conc_df["Time_Slot"], y=conc_df[col_name], name=col_name, marker_color=color))

        fig_brk.update_layout(barmode="stack", title=f"Agents Offline on Break/Lunch ({inspect_day})", paper_bgcolor="#1A1A1A", plot_bgcolor="#1A1A1A", font=dict(color="#E0E0E0"), height=340)
        st.plotly_chart(fig_brk, use_container_width=True)

    st.dataframe(day_breaks, use_container_width=True)

with tab_bid:
    st.subheader("🙋‍♂️ Agent Self-Service Shift Preference Portal")
    bid_agent = st.selectbox("Select Agent:", st.session_state.df_agents["Agent_Name"].tolist())
    shift_options = st.session_state.df_slots["Shift_Time"].unique().tolist()

    label_to_score = {
        "Preferred (+3)": 3,
        "Available (+1)": 1,
        "Soft Off Request (-10)": -10,
        "Approved Leave / Blocked (-99)": -99,
    }
    score_to_label = {v: k for k, v in label_to_score.items()}
    ag_idx = st.session_state.df_prefs[st.session_state.df_prefs["Agent_Name"] == bid_agent].index[0]

    with st.form("mega_bid_form"):
        day_cols = st.columns(len(DAYS_ORDER))
        new_bids = {}
        for i, d in enumerate(DAYS_ORDER):
            with day_cols[i]:
                st.markdown(f"**{d}**")
                for st_t in shift_options:
                    c_key = f"{d}_{st_t}"
                    curr = int(st.session_state.df_prefs.loc[ag_idx, c_key])
                    choice = st.selectbox(
                        st_t,
                        options=list(label_to_score.keys()),
                        index=list(label_to_score.keys()).index(score_to_label.get(curr, "Available (+1)")),
                        key=f"form_{bid_agent}_{c_key}",
                    )
                    new_bids[c_key] = label_to_score[choice]

        if st.form_submit_button("💾 Save Bid & Re-Optimize Entire Floor Schedule", type="primary"):
            for k, v in new_bids.items():
                st.session_state.df_prefs.loc[ag_idx, k] = v
            st.rerun()

with tab_config:
    st.subheader("📋 Client Required Shift Slots & Headcount Demand")
    edited_slots = st.data_editor(st.session_state.df_slots, num_rows="dynamic", use_container_width=True)

    st.subheader("👥 Active Floor Roster, Skills & KPI Weights")
    edited_agents = st.data_editor(st.session_state.df_agents, num_rows="dynamic", use_container_width=True)

    if st.button("🔄 Apply Changes & Re-Solve Schedule", type="primary"):
        st.session_state.df_slots = edited_slots
        st.session_state.df_agents = edited_agents
        st.rerun()
