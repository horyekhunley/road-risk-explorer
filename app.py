"""Road Risk Explorer: a small interactive browser for historic STATS19 records."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv


st.set_page_config(page_title="Road Risk Explorer", page_icon="🛣️", layout="wide")

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
load_dotenv(APP_DIR / ".env", override=False)
from storage import resolve_database_path

try:
    DB_PATH = resolve_database_path(APP_DIR, st.secrets)
except Exception as exc:
    st.error(f"Could not prepare the accident database ({type(exc).__name__}). Check the private object-storage settings.")
    st.stop()

SEVERITY = {1: "Fatal", 2: "Serious", 3: "Slight"}
AREA = {-1: "Unknown", 1: "Urban", 2: "Rural", 3: "Unclassified"}
ROAD_TYPE = {
    1: "Roundabout", 2: "One way street", 3: "Dual carriageway",
    6: "Single carriageway", 7: "Slip road", 9: "Unknown",
}
LIGHT = {
    1: "Daylight", 4: "Darkness: lights lit", 5: "Darkness: no lighting",
    6: "Darkness: lighting unknown", 7: "Darkness: unknown lighting",
}
WEATHER = {
    1: "Fine", 2: "Rain, no high winds", 3: "Snow, no high winds",
    4: "Fine, high winds", 5: "Rain, high winds", 6: "Snow, high winds",
    7: "Fog or mist", 8: "Other", 9: "Unknown",
}
SURFACE = {
    1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice",
    5: "Flood over 3cm deep", 9: "Unknown",
}


def connect() -> sqlite3.Connection:
    return sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True)


@st.cache_data(show_spinner="Loading accident summaries…")
def get_options() -> dict:
    with connect() as db:
        years = pd.read_sql_query(
            "SELECT DISTINCT accident_year AS value FROM accident ORDER BY value", db
        )["value"].astype(int).tolist()
        limits = pd.read_sql_query(
            "SELECT DISTINCT speed_limit AS value FROM accident ORDER BY value", db
        )["value"].astype(int).tolist()
    return {"years": years, "speed_limits": limits}


def where_clause(years: list[int], severities: list[str], areas: list[str], speed: list[int]) -> tuple[str, list]:
    clauses = ["accident_year IN (" + ",".join("?" for _ in years) + ")"]
    params: list = list(years)
    for column, values, mapping in (
        ("accident_severity", severities, SEVERITY),
        ("urban_or_rural_area", areas, AREA),
    ):
        codes = [code for code, label in mapping.items() if label in values]
        if len(codes) < len(mapping):
            clauses.append(f"{column} IN (" + ",".join("?" for _ in codes) + ")")
            params.extend(codes)
    if speed:
        clauses.append("speed_limit IN (" + ",".join("?" for _ in speed) + ")")
        params.extend(speed)
    return " WHERE " + " AND ".join(clauses), params


@st.cache_data(show_spinner="Querying the database…")
def get_summary(where: str, params: tuple, rate_where: str, rate_params: tuple) -> tuple[pd.DataFrame, ...]:
    queries = [
        (f"SELECT COUNT(*) AS accidents, SUM(number_of_casualties) AS casualties, "
         f"SUM(accident_severity=1) AS fatal, SUM(accident_severity IN (1,2)) AS serious_fatal "
         f"FROM accident{where}", params),
        (f"SELECT accident_year AS year, COUNT(*) AS accidents, "
         f"SUM(accident_severity IN (1,2)) AS serious_fatal FROM accident{where} "
         f"GROUP BY accident_year ORDER BY year", params),
        (f"SELECT CAST(substr(date,4,2) AS INTEGER) AS month, COUNT(*) AS accidents FROM accident{where} "
         f"GROUP BY month ORDER BY month", params),
        (f"SELECT CAST(substr(time,1,2) AS INTEGER) AS hour, COUNT(*) AS accidents FROM accident{where} "
         f"GROUP BY hour ORDER BY hour", params),
        (f"SELECT accident_severity AS code, COUNT(*) AS accidents FROM accident{where} "
         f"GROUP BY accident_severity ORDER BY code", params),
        (f"SELECT light_conditions AS code, COUNT(*) AS accidents, "
         f"SUM(accident_severity IN (1,2)) AS serious_fatal FROM accident{rate_where} "
         f"GROUP BY light_conditions ORDER BY code", rate_params),
    ]
    with connect() as db:
        return tuple(pd.read_sql_query(q, db, params=query_params) for q, query_params in queries)


@st.cache_data(show_spinner="Loading map points…")
def get_map_points(where: str, params: tuple) -> pd.DataFrame:
    query = (
        "SELECT latitude, longitude, accident_severity, accident_year, "
        "speed_limit, urban_or_rural_area FROM accident " + where +
        " AND latitude IS NOT NULL AND longitude IS NOT NULL "
        "ORDER BY accident_index"
    )
    with connect() as db:
        points = pd.read_sql_query(query, db, params=params)
    if len(points) > 30_000:
        points = points.sample(n=30_000, random_state=19)
    return points


st.markdown("<style> .block-container{padding-top:2rem;max-width:1500px} h1{letter-spacing:-.04em} </style>", unsafe_allow_html=True)
st.title("Road Risk Explorer")
st.caption("Explore police-recorded personal injury road accidents in Great Britain, 2017–2020.")

if not DB_PATH.is_file():
    st.error(f"Database not found: `{DB_PATH}`. Set `ACCIDENT_DB_PATH` to the SQLite file location.")
    st.stop()

try:
    options = get_options()
except (sqlite3.Error, pd.errors.DatabaseError) as exc:
    st.error(f"Could not read the accident table: {exc}")
    st.stop()

with st.sidebar:
    st.header("Explore the records")
    years = st.multiselect("Year", options["years"], default=options["years"])
    severities = st.multiselect("Recorded severity", list(SEVERITY.values()), default=list(SEVERITY.values()))
    areas = st.multiselect("Area type", list(AREA.values()), default=list(AREA.values()))
    speed = st.multiselect(
        "Speed limit",
        options["speed_limits"],
        default=options["speed_limits"],
        format_func=lambda limit: f"{limit} mph" if limit > 0 else "Unknown / not recorded",
    )
    st.divider()
    st.caption("Map points are capped at 30,000 for responsiveness. Summary figures use all matching records.")

if not years or not severities or not areas or not speed:
    st.info("Choose at least one value in each filter to explore the records.")
    st.stop()

where, params_list = where_clause(years, severities, areas, speed)
params = tuple(params_list)
try:
    rate_where, rate_params_list = where_clause(years, list(SEVERITY.values()), areas, speed)
    summary, by_year, by_month, by_hour, by_severity, by_light = get_summary(
        where, params, rate_where, tuple(rate_params_list)
    )
    points = get_map_points(where, params)
except (sqlite3.Error, pd.errors.DatabaseError) as exc:
    st.error(f"Database query failed: {exc}")
    st.stop()

metrics = summary.iloc[0]
if not metrics.accidents:
    st.info("No accidents match these filters. Try widening your selection.")
    st.stop()

cols = st.columns(4)
cols[0].metric("Recorded accidents", f"{int(metrics.accidents):,}")
cols[1].metric("Casualties recorded", f"{int(metrics.casualties) if pd.notna(metrics.casualties) else 0:,}")
cols[2].metric("Fatal accidents", f"{int(metrics.fatal) if pd.notna(metrics.fatal) else 0:,}")
cols[3].metric("Serious or fatal accidents", f"{int(metrics.serious_fatal) if pd.notna(metrics.serious_fatal) else 0:,}")

left, right = st.columns([1.35, 1])
with left:
    st.subheader("Where accidents were recorded")
    if points.empty:
        st.info("No mapped accidents match these filters.")
    else:
        points["severity"] = points["accident_severity"].map(SEVERITY)
        points["area"] = points["urban_or_rural_area"].map(AREA)
        fig = px.scatter_map(
            points, lat="latitude", lon="longitude", color="severity",
            color_discrete_map={"Fatal": "#dc2626", "Serious": "#f97316", "Slight": "#2563eb"},
            hover_data={"latitude": ":.4f", "longitude": ":.4f", "accident_year": True,
                        "speed_limit": True, "area": True, "severity": True},
            zoom=4.4, center={"lat": 54.8, "lon": -3.2}, height=540,
        )
        fig.update_traces(marker={"size": 6, "opacity": 0.58})
        fig.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend_title_text="Severity")
        st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Accidents by year")
    fig = px.bar(by_year, x="year", y="accidents", color="year", text_auto=".2s", height=245)
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Recorded accidents", margin={"t": 15, "b": 0})
    st.plotly_chart(fig, width="stretch")
    st.subheader("Recorded severity mix")
    by_severity["severity"] = by_severity["code"].map(SEVERITY)
    fig = px.pie(by_severity, values="accidents", names="severity", hole=0.56,
                 color="severity", color_discrete_map={"Fatal": "#dc2626", "Serious": "#f97316", "Slight": "#2563eb"}, height=260)
    fig.update_layout(margin={"t": 0, "b": 0}, legend_title_text="")
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("When accidents were recorded")
month, hour = st.columns(2)
with month:
    by_month["month_name"] = by_month["month"].map(lambda n: pd.Timestamp(2020, int(n), 1).strftime("%b"))
    fig = px.bar(by_month, x="month_name", y="accidents", text_auto=".2s", height=300,
                 category_orders={"month_name": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]})
    fig.update_layout(xaxis_title=None, yaxis_title="Recorded accidents", margin={"t": 10, "b": 0})
    st.plotly_chart(fig, width="stretch")
with hour:
    fig = px.bar(by_hour, x="hour", y="accidents", text_auto=".2s", height=300)
    fig.update_layout(xaxis_title="Hour of day", yaxis_title="Recorded accidents", xaxis={"dtick": 2}, margin={"t": 10, "b": 0})
    st.plotly_chart(fig, width="stretch")

st.subheader("Serious or fatal share by light condition")
by_light["light"] = by_light["code"].map(LIGHT).fillna("Other / unknown")
by_light["serious_fatal_pct"] = (100 * by_light["serious_fatal"] / by_light["accidents"]).round(1)
by_light = by_light.sort_values("serious_fatal_pct", ascending=False)
fig = px.bar(by_light, x="light", y="serious_fatal_pct", text="serious_fatal_pct",
             hover_data={"accidents": True, "serious_fatal": True, "serious_fatal_pct": ":.1f"}, height=340)
fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", marker_color="#0f766e")
fig.update_layout(xaxis_title=None, yaxis_title="Serious or fatal share of recorded accidents (%)", margin={"t": 25, "b": 0})
st.plotly_chart(fig, width="stretch")
st.caption("This comparison uses all severity levels, even when the severity filter above is narrowed.")

with st.expander("How to read this explorer"):
    st.markdown(
        "This is an exploratory view of police-recorded personal injury accidents, not a measure of "
        "individual road risk. Counts are not adjusted for traffic volume, distance travelled, or "
        "population. Condition comparisons are descriptive and do not establish cause. The data ends "
        "in 2020; changes during 2020 may reflect unusual travel patterns as well as road safety. "
        "The map displays up to 30,000 matching points, while totals and charts include all matches."
    )
    st.caption("Source data: UK Department for Transport STATS19 Road Safety Open Data (2017–2020 extract).")

st.divider()
st.subheader("Ask the data guide")

dashboard_context = (
    f"Selected years: {', '.join(map(str, years))}. "
    f"Selected severities: {', '.join(severities)}. "
    f"Selected area types: {', '.join(areas)}. "
    f"Selected speed limits: {', '.join('unknown' if limit <= 0 else f'{limit} mph' for limit in speed)}. "
    f"Matching accidents: {int(metrics.accidents):,}. "
    f"Casualties recorded: {int(metrics.casualties) if pd.notna(metrics.casualties) else 0:,}. "
    f"Fatal accidents: {int(metrics.fatal) if pd.notna(metrics.fatal) else 0:,}. "
    f"Serious or fatal accidents: {int(metrics.serious_fatal) if pd.notna(metrics.serious_fatal) else 0:,}. "
    f"Accidents by year: {by_year[['year', 'accidents']].to_dict(orient='records')}. "
    f"Accidents by month: {by_month[['month', 'accidents']].to_dict(orient='records')}. "
    f"Accidents by hour: {by_hour[['hour', 'accidents']].to_dict(orient='records')}. "
    f"Serious or fatal share by light condition: "
    f"{by_light[['light', 'serious_fatal_pct', 'accidents']].to_dict(orient='records')}. "
    "Counts are from the selected dashboard filters; the light-condition share uses all severity levels."
)

hf_token = next(
    (
        os.environ.get(name, "").strip()
        for name in (
            "HF_TOKEN",
            "HUGGINGFACEHUB_API_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HUGGINGFACE_API_KEY",
            "HUGGINGFACE_API_TOKEN",
            "HF_API_KEY",
        )
        if os.environ.get(name, "").strip()
    ),
    "",
)
if not hf_token:
    try:
        hf_token = str(st.secrets.get("HF_TOKEN", "")).strip()
    except Exception:
        hf_token = ""

nvidia_token = next(
    (
        os.environ.get(name, "").strip()
        for name in ("NVIDIA_NVIM", "NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY")
        if os.environ.get(name, "").strip()
    ),
    "",
)
if not nvidia_token:
    for name in ("NVIDIA_NVIM", "NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"):
        try:
            nvidia_token = str(st.secrets.get(name, "")).strip()
        except Exception:
            nvidia_token = ""
        if nvidia_token:
            break

if not hf_token and not nvidia_token:
    st.info("Set `HF_TOKEN` or `NVIDIA_NVIM` in the project `.env` file or Streamlit secrets to enable the assistant.")
else:
    from rag import answer_question

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    for message in st.session_state.rag_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("provider"):
                st.caption(f"Answered with {message['provider']}")
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Sources used"):
                    for source_number, source in enumerate(message["sources"], start=1):
                        if source["url"]:
                            st.markdown(f"- [{source_number}] [{source['title']}]({source['url']})")
                        else:
                            st.markdown(f"- [{source_number}] {source['title']} (project notes)")

    suggestions = [
        "Which year had the most accidents in this selection?",
        "What is the serious or fatal share by light condition?",
        "Which hours have the most recorded accidents?",
        "Can these counts tell me which roads are riskiest?",
    ]
    st.markdown("**Suggested questions**")
    suggestion_columns = st.columns(2)
    suggested_question = None
    for index, suggestion in enumerate(suggestions):
        with suggestion_columns[index % 2]:
            if st.button(suggestion, key=f"rag_suggestion_{index}", width="stretch"):
                suggested_question = suggestion

    question = suggested_question or st.chat_input("Ask a question…")
    if question:
        prior_history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.rag_messages[-8:]
        ]
        st.session_state.rag_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the knowledge base and contacting an inference provider…"):
                    answer, sources, provider = answer_question(
                        question,
                        dashboard_context,
                        token=hf_token or None,
                        nvidia_token=nvidia_token or None,
                        history=prior_history,
                        model_name=os.environ.get("HF_TEXT_MODEL", "Qwen/Qwen3-14B:openrouter"),
                        nvidia_model_name=os.environ.get("NVIDIA_TEXT_MODEL", "nvidia/nemotron-3-nano-30b-a3b"),
                        nvidia_embedding_model=os.environ.get(
                            "NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b"
                        ),
                    )
                st.markdown(answer)
                st.caption(f"Answered with {provider}")
                with st.expander("Sources used"):
                    for source_number, source in enumerate(sources, start=1):
                        if source["url"]:
                            st.markdown(f"- [{source_number}] [{source['title']}]({source['url']})")
                        else:
                            st.markdown(f"- [{source_number}] {source['title']} (project notes)")
                st.session_state.rag_messages.append(
                    {"role": "assistant", "content": answer, "sources": sources, "provider": provider}
                )
            except ImportError:
                st.error("Hugging Face client packages are missing. Run `python -m pip install -r requirements.txt`.")
                st.session_state.rag_messages.pop()
            except Exception as exc:
                st.error(f"The hosted assistant could not answer ({type(exc).__name__}).")
                st.caption("Check the Hugging Face or NVIDIA API key, model availability, and provider limits.")
                st.session_state.rag_messages.pop()
