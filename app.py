"""AI-ADMISE dashboard (Streamlit prototype).

    streamlit run app.py

Pages: Overview, Inspection list, School profile (with officer feedback), Duplicate learners,
Model & feedback loop, Audit log. Roles are simulated for the prototype.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from admise import feedback as fbk
from admise.config import CAPITATION_UGX, CURRENT_YEAR, FIGURES, PROCESSED, RAW, REPORTS
from admise.features import FEATURES

st.set_page_config(page_title="AI-ADMISE", layout="wide")

TIER_COLORS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#9c9c9c"}
TIER_ICON = {"High": "▲ High", "Medium": "● Medium", "Low": "○ Low"}
ROLES = ["Viewer (read only)", "Inspection officer", "Administrator"]


# ------------------------------------------------------------------ data
@st.cache_data
def load_static():
    risk = pd.read_csv(PROCESSED / "risk_scores.csv")
    Z = pd.read_csv(PROCESSED / "school_features_z.csv")
    sy = pd.read_csv(RAW / "school_years.csv")
    districts = pd.read_csv(RAW / "districts.csv")
    pairs = pd.read_csv(PROCESSED / "duplicate_pairs.csv")
    return risk, Z, sy, districts, pairs


def with_feedback(risk: pd.DataFrame, Z: pd.DataFrame):
    fb = fbk.load_feedback()
    Zr = Z.set_index("school_id").loc[risk.school_id].reset_index(drop=True)
    lab = fbk.latest_labels(fb)
    pos = pd.Series(range(len(risk)), index=risk.school_id)
    labels = pd.Series(lab.values, index=pos.loc[lab.index].values) if len(lab) else pd.Series(dtype=int)
    score, prob, clf = fbk.blend(Zr, risk.anomaly_score.to_numpy(), labels)
    r = risk.copy()
    r["priority_score"] = score.round(1)
    r["learned_probability"] = prob if prob is not None else float("nan")
    status = fb.sort_values("timestamp").groupby("school_id").outcome.last() if len(fb) else pd.Series(dtype=str)
    r["verification_status"] = r.school_id.map(status).fillna("Not yet verified")
    r["est_grant_at_stake_ugx"] = r.est_excess_learners * r.level.map(CAPITATION_UGX)
    r = r.sort_values("priority_score", ascending=False).reset_index(drop=True)
    r["priority_rank"] = range(1, len(r) + 1)
    return r, fb, clf


risk0, Z, sy, districts, pairs = load_static()
risk, fb, clf = with_feedback(risk0, Z)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("AI-ADMISE")
st.sidebar.caption("Anomaly detection for inflated enrolment in government-funded schools")
user = st.sidebar.text_input("Your name", value="Demo officer")
role = st.sidebar.selectbox("Role (prototype)", ROLES, index=1)
page = st.sidebar.radio("Page", ["Overview", "Inspection list", "School profile", "Duplicate learners",
                                 "Model & feedback loop", "Audit log"])
st.sidebar.divider()
st.sidebar.caption("Prototype on synthetic data. Real EMIS, UNEB and grant data would replace data/raw/.")

if st.session_state.get("last_page") != page:
    fbk.audit(user, role, "view_page", page)
    st.session_state["last_page"] = page

st.info("Flags show where to **verify first**. A high score is not proof of wrongdoing, and the system never "
        "withholds funds automatically.", icon="ℹ️")


def tier_badge(t):
    return TIER_ICON[t]


# ------------------------------------------------------------------ pages
if page == "Overview":
    st.header(f"National overview, {CURRENT_YEAR}")
    hi = (risk.risk_tier == "High").sum()
    me = (risk.risk_tier == "Medium").sum()
    at_stake = risk.loc[risk.risk_tier != "Low", "est_grant_at_stake_ugx"].sum()
    c = st.columns(4)
    c[0].metric("Schools monitored", f"{len(risk):,}")
    c[1].metric("High priority", int(hi), help="Top 5% of risk scores: schedule a verification visit")
    c[2].metric("Medium priority", int(me), help="Next 10%: desk review or phone check")
    c[3].metric("Indicative grant at stake (High+Medium)", f"UGX {at_stake / 1e6:,.0f}M",
                help="Estimated learners above what attendance supports x capitation rate (assumed). Indicative only.")

    st.subheader("Priority schools by district")
    d = (risk.groupby(["district", "risk_tier"]).size().unstack(fill_value=0)
         .reindex(columns=["High", "Medium"], fill_value=0))
    d["total"] = risk.groupby("district").size()
    d = d.sort_values(["High", "Medium"], ascending=True).reset_index()
    fig = go.Figure()
    for t in ["High", "Medium"]:
        fig.add_bar(y=d.district, x=d[t], name=t, orientation="h", marker_color=TIER_COLORS[t],
                    marker_line=dict(color="white", width=2),
                    hovertemplate="%{y}: %{x} " + t + " priority schools<extra></extra>")
    fig.update_layout(barmode="stack", height=560, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="Tier",
                      xaxis_title="Number of schools", plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

    st.subheader("District enrolment vs census (school-age population)")
    cur = sy[sy.year == CURRENT_YEAR].merge(risk0[["school_id", "district"]])
    dd = cur.groupby("district").enrolment_reported.sum().rename("reported_enrolment").reset_index()
    dd = dd.merge(districts[["district", "school_age_population", "refugee_hosting"]])
    dd["coverage_ratio"] = (dd.reported_enrolment / dd.school_age_population).round(2)
    st.caption("A ratio near or above 1.0 means schools report almost every school-age child in the district, "
               "which deserves a closer look (refugee-hosting districts can legitimately be high).")
    st.dataframe(dd.sort_values("coverage_ratio", ascending=False), width="stretch", hide_index=True)

elif page == "Inspection list":
    st.header("Ranked inspection list")
    f = st.columns(4)
    dist = f[0].multiselect("District", sorted(risk.district.unique()))
    lvl = f[1].multiselect("Level", ["Primary", "Secondary"])
    tiers = f[2].multiselect("Tier", ["High", "Medium", "Low"], default=["High", "Medium"])
    status = f[3].selectbox("Verification", ["All", "Not yet verified", "Verified"])
    v = risk.copy()
    if dist:
        v = v[v.district.isin(dist)]
    if lvl:
        v = v[v.level.isin(lvl)]
    if tiers:
        v = v[v.risk_tier.isin(tiers)]
    if status == "Not yet verified":
        v = v[v.verification_status == "Not yet verified"]
    elif status == "Verified":
        v = v[v.verification_status != "Not yet verified"]
    show = v[["priority_rank", "school_id", "school_name", "district", "risk_tier", "priority_score", "reasons",
              "enrolment", "est_excess_learners", "level", "verification_status"]].copy()
    show["risk_tier"] = show.risk_tier.map(tier_badge)
    st.caption(f"{len(show)} schools. Reasons compare each school with similar schools (same level, location, "
               "region and size).")
    st.dataframe(show, width="stretch", hide_index=True, height=600,
                 column_config={"priority_rank": "Rank", "school_id": "EMIS no.", "school_name": "School",
                                "district": "District", "risk_tier": "Tier", "enrolment": "Enrolment",
                                "est_excess_learners": st.column_config.NumberColumn(
                                    "Est. excess learners", help="Enrolment above what attendance supports, vs peers"),
                                "level": "Level", "verification_status": "Verification",
                                "priority_score": st.column_config.ProgressColumn("Priority score", min_value=0,
                                                                                  max_value=100, format="%.1f"),
                                "reasons": st.column_config.TextColumn("Why flagged", width="large")})
    st.download_button("Download list (CSV)", show.to_csv(index=False), "ai_admise_inspection_list.csv")

elif page == "School profile":
    st.header("School profile")
    opts = risk.school_id + " | " + risk.school_name + " | " + risk.district
    pick = st.selectbox("School (ordered by priority)", opts)
    sid = pick.split(" | ")[0]
    r = risk.set_index("school_id").loc[sid]
    c = st.columns(5)
    c[0].metric("Priority rank", f"{int(r.priority_rank)} of {len(risk)}")
    c[1].metric("Tier", tier_badge(r.risk_tier))
    c[2].metric("Reported enrolment", f"{int(r.enrolment):,}", f"{r.growth_1y:+.0%} vs last year", delta_color="off")
    c[3].metric("Average attendance", f"{int(r.attendance):,}", f"{r.attendance_ratio:.0%} of enrolment",
                delta_color="off")
    c[4].metric("Verification", r.verification_status)

    st.subheader("Why this school was flagged")
    if r.reasons:
        for line in r.reasons.split(" | "):
            st.markdown(f"- {line}")
    else:
        st.write("No indicator stands out strongly against similar schools.")

    left, right = st.columns([1, 1])
    with left:
        h = sy[sy.school_id == sid]
        fig = go.Figure()
        fig.add_scatter(x=h.year, y=h.enrolment_reported, name="Reported enrolment", mode="lines+markers",
                        line=dict(color="#257de0", width=2), marker=dict(size=8))
        fig.add_scatter(x=h.year, y=h.avg_daily_attendance, name="Average attendance", mode="lines+markers",
                        line=dict(color="#f47230", width=2), marker=dict(size=8))
        fig.add_scatter(x=h.year, y=h.uneb_candidates, name="UNEB candidates", mode="lines+markers",
                        line=dict(color="#00b894", width=2), marker=dict(size=8))
        fig.update_layout(title="Five-year history (learners)", height=360, hovermode="x unified",
                          margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", xaxis=dict(dtick=1))
        st.plotly_chart(fig, width="stretch")
    with right:
        rows = []
        for f_, (sign, label) in FEATURES.items():
            rows.append({"Indicator": label, "This school": r[f_], "Similar schools": r[f_ + "_peer_median"]})
        t = pd.DataFrame(rows)
        st.dataframe(t, hide_index=True, width="stretch", height=360,
                     column_config={"This school": st.column_config.NumberColumn(format="%.2f"),
                                    "Similar schools": st.column_config.NumberColumn(format="%.2f")})

    dp = pairs[((pairs.school_id_a == sid) | (pairs.school_id_b == sid)) & (pairs.confidence >= 0.5)]
    st.subheader(f"Possible duplicate learners ({len(dp)})")
    if len(dp):
        st.dataframe(dp[["full_name_a", "school_id_a", "full_name_b", "school_id_b", "dob_a", "confidence", "reason"]],
                     hide_index=True, width="stretch")

    st.subheader("Record verification outcome")
    if role == ROLES[0]:
        st.caption("Viewers cannot record outcomes.")
    else:
        with st.form("fb"):
            outcome = st.selectbox("Outcome of verification", list(fbk.OUTCOMES))
            ver = st.number_input("Learners physically verified (optional)", min_value=0, value=0, step=1)
            notes = st.text_area("Notes (what was found, evidence seen)")
            if st.form_submit_button("Save outcome"):
                fbk.save_feedback(sid, outcome, user, notes, int(ver) or None)
                fbk.audit(user, role, "record_outcome", f"{sid}: {outcome}")
                st.success("Saved. The ranking now learns from this outcome.")
                st.rerun()

elif page == "Duplicate learners":
    st.header("Possible duplicate learners across schools")
    st.caption("Matched by Learner ID (LIN), or by the same date of birth and sex with a near-identical name. "
               "Pairs whose records carry different valid LINs are shown as low confidence (likely namesakes).")
    minc = st.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.05)
    p = pairs[pairs.confidence >= minc]
    by_school = pd.concat([p.school_id_a, p.school_id_b]).value_counts().rename("pairs").reset_index()
    by_school = by_school.rename(columns={"index": "school_id"}).merge(
        risk[["school_id", "school_name", "district", "enrolment"]])
    by_school["pairs_per_100_learners"] = (100 * by_school.pairs / by_school.enrolment).round(1)
    c1, c2 = st.columns([2, 3])
    c1.subheader("Schools with most matches")
    c1.dataframe(by_school.sort_values("pairs_per_100_learners", ascending=False).head(30), hide_index=True,
                 width="stretch")
    c2.subheader(f"Matched pairs ({len(p):,})")
    c2.dataframe(p[["full_name_a", "school_id_a", "full_name_b", "school_id_b", "dob_a", "lin_a", "lin_b",
                    "confidence", "reason"]].head(2000), hide_index=True, width="stretch")

elif page == "Model & feedback loop":
    st.header("Model and feedback loop")
    lab = fbk.latest_labels(fb)
    c = st.columns(3)
    c[0].metric("Verified schools", len(lab))
    c[1].metric("Confirmed / partly inflated", int(lab.sum()) if len(lab) else 0)
    c[2].metric("Learning layer", "Active" if clf is not None else "Waiting for data",
                help="Needs at least 20 verified schools with both outcomes")
    st.markdown("""
**How the priority score is built**

1. **Peer groups (clustering).** Schools are grouped with similar schools by level, location, region and size.
2. **Indicators.** Growth and trend break (time series), attendance, teachers, classrooms and UNEB cross-checks,
   and learner-level checks (duplicates, missing or invalid LIN, implausible ages).
3. **Isolation Forest** scores how unusual each school is against its peers, without needing labelled cases.
4. **Explanations** come from resetting each indicator to the peer median and measuring how much the score drops.
5. **Feedback.** Once officers have verified enough schools, a logistic regression learns from the outcomes and is
   blended 50/50 with the Isolation Forest score, so confirmed patterns rise and explained ones (such as refugee
   influx with normal attendance) fall.
""")
    if clf is not None:
        coef = pd.Series(clf.coef_[0], index=list(FEATURES) + ["isolation_forest_score"]).sort_values()
        fig = px.bar(coef, orientation="h", labels={"value": "Weight learned from officer outcomes", "index": ""})
        fig.update_traces(marker_color="#257de0", hovertemplate="%{y}: %{x:.2f}<extra></extra>")
        fig.update_layout(showlegend=False, height=420, plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
    if len(fb):
        st.subheader("Recorded outcomes")
        st.dataframe(fb.sort_values("timestamp", ascending=False), hide_index=True, width="stretch")
    if (REPORTS / "evaluation.md").exists():
        with st.expander("Evaluation on planted cases (synthetic data)"):
            for img in ["pr_curves.png", "detection_by_pattern.png", "feedback_loop.png"]:
                if (FIGURES / img).exists():
                    st.image(str(FIGURES / img))

elif page == "Audit log":
    st.header("Audit log")
    if role != ROLES[2]:
        st.warning("Only administrators can view the audit log.")
    else:
        from admise.config import AUDIT_FILE
        if AUDIT_FILE.exists():
            st.dataframe(pd.read_csv(AUDIT_FILE).sort_values("timestamp", ascending=False), hide_index=True,
                         width="stretch")
        else:
            st.write("No entries yet.")
