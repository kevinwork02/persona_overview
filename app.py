"""
Persona Overview
[TODO: Add description of what this app does]

Data model (fill in as you design):
  locality_dev.akkio.locality_attributes_latest      → LOCALITY_ID, LUID, DMA_CODE, demo cols
  locality_dev.akkio.experian_mosaic_segments        → LOCALITY_ID, SEGMENT_ID, SEGMENT_SOURCE
  locality_dev.akkio.experian_mosaic_hh_decode       → mosaic_code, mosaic_name
  locality_dev.gold.experian_marketing_attributes    → recd_luid, age/gender/income/education
  locality_dev.silver.deepsync_consumer_attribute_silver → DS_ID, 200 interest/lifestyle cols
  locality_dev.default.dma_codes_v3                  → dma_code, dma_name (lookup)
"""

import os
import re
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from databricks import sql


# ── Configuration ─────────────────────────────────────────────────────────────
def _cfg(env_key: str, secret_key: str | None = None) -> str:
    """Read config from st.secrets (case-insensitive) then os.environ."""
    for key in [secret_key or env_key.lower(), env_key]:
        try:
            val = st.secrets.get(key, "")
            if val:
                return val
        except Exception:
            pass
    return os.environ.get(env_key, "")


SERVER_HOSTNAME = _cfg("DATABRICKS_SERVER_HOSTNAME")
HTTP_PATH       = _cfg("DATABRICKS_HTTP_PATH")
TOKEN           = _cfg("DATABRICKS_TOKEN")


# ── Palette ───────────────────────────────────────────────────────────────────
NAVY       = "#1B2A4A"
CYAN       = "#00BCD4"
LIGHT_CYAN = "#80DEEA"
LIME       = "#C5E063"
DARK_BG    = "#0d1f3a"
BORDER     = "#2a3d5e"
AMBER      = "#FFB74D"


# ── DB helpers ─────────────────────────────────────────────────────────────────
def _conn():
    if not SERVER_HOSTNAME:
        raise ValueError("DATABRICKS_SERVER_HOSTNAME secret is missing or empty.")
    if not HTTP_PATH:
        raise ValueError("DATABRICKS_HTTP_PATH secret is missing or empty.")
    if not TOKEN:
        raise ValueError("DATABRICKS_TOKEN secret is missing or empty.")
    return sql.connect(
        server_hostname=SERVER_HOSTNAME.strip(),
        http_path=HTTP_PATH.strip(),
        access_token=TOKEN.strip(),
    )


def run_query(q: str) -> pd.DataFrame:
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(q)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


# ── Helpers ────────────────────────────────────────────────────────────────────
def fmt_int(v) -> str:
    return f"{int(v):,}"


def fmt_pct(v) -> str:
    return f"{float(v):.1%}"


def fmt_label(col: str) -> str:
    """snake_case → Title Case; strip leading Rc prefix."""
    label = col.replace("_", " ").title()
    if label.lower().startswith("rc "):
        label = label[3:]
    return label


# ── Styles ─────────────────────────────────────────────────────────────────────
CSS = f"""
<style>
.block-container {{ padding-top: 1.25rem; }}
.header-bar {{
    background: linear-gradient(90deg, {NAVY} 0%, {DARK_BG} 100%);
    padding: 1rem 1.5rem; border-radius: 8px; margin-bottom: 1.25rem;
    border-left: 4px solid {CYAN};
}}
.header-bar h1 {{ color: {CYAN}; margin: 0; font-size: 1.7rem; }}
.header-bar p  {{ color: {LIGHT_CYAN}; margin: 0.2rem 0 0 0; font-size: 0.85rem; }}
.step-pill {{
    display: inline-block; background: {NAVY}; color: {CYAN};
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.09em; padding: 0.2rem 0.65rem;
    border-radius: 999px; border: 1px solid {BORDER};
    margin-bottom: 0.5rem;
}}
.kpi-card {{
    background: {NAVY}; border-radius: 8px; padding: 0.85rem 1.1rem;
    border: 1px solid {BORDER};
}}
.kpi-card .val {{ font-size: 1.45rem; font-weight: 700; color: {LIME}; }}
.kpi-card .lbl {{ font-size: 0.72rem; color: {LIGHT_CYAN}; margin-top: 0.12rem; }}
</style>
"""


# ── Shared UI: Boolean audience selector ──────────────────────────────────────
def _boolean_selector(options: list, key_prefix: str) -> tuple:
    """
    Renders the vertical Include / AND / BUT Exclude boolean UI.
    Returns (inc_any_labels, inc_all_labels, exc_labels).
    key_prefix must be unique per tab (e.g. 'mosaic', 'demo', 'ds').
    """
    st.markdown(
        '<div style="font-size:0.9rem;margin-bottom:6px;">'
        '<span style="color:#2ECC71;font-weight:700;">Include</span> '
        'viewers that belong to <strong>any</strong> of these segments</div>',
        unsafe_allow_html=True,
    )
    inc_any = st.multiselect(
        "", options, key=f"{key_prefix}_inc_any",
        placeholder="Search segments…", label_visibility="collapsed",
    )
    st.markdown(
        '<div style="margin:12px 0 2px 0;">'
        f'<span style="background:{NAVY};border:1px solid {BORDER};color:{LIGHT_CYAN};'
        'font-size:0.7rem;font-weight:700;padding:3px 14px;border-radius:4px;'
        'letter-spacing:0.08em;">AND</span></div>'
        '<div style="font-size:0.85rem;color:#aaa;margin-bottom:6px;">'
        'That <strong>also</strong> belong to these segments '
        '<em style="color:#555;">(Optional)</em></div>',
        unsafe_allow_html=True,
    )
    inc_all = st.multiselect(
        "", options, key=f"{key_prefix}_inc_all",
        placeholder="Search segments…", label_visibility="collapsed",
    )
    st.markdown(
        '<div style="margin:12px 0 2px 0;">'
        '<span style="background:#2a1515;border:1px solid #5a2525;color:#E74C3C;'
        'font-size:0.7rem;font-weight:700;padding:3px 14px;border-radius:4px;'
        'letter-spacing:0.08em;">BUT</span></div>'
        '<div style="font-size:0.9rem;margin-bottom:6px;">'
        '<span style="color:#E74C3C;font-weight:700;">Exclude</span> '
        'viewers that belong to <strong>any</strong> of these segments</div>',
        unsafe_allow_html=True,
    )
    exc = st.multiselect(
        "", options, key=f"{key_prefix}_exc",
        placeholder="Search segments…", label_visibility="collapsed",
    )
    return inc_any, inc_all, exc


# ── Shared UI: Results renderer ────────────────────────────────────────────────
def _render_results(
    result: pd.DataFrame,
    audience_label: str,
    n_markets: int,
    total_hhs: int,
    total_aud: int,
    overall_pct: float,
    *,
    hh_col: str,
    hh_label: str,
    pct_label: str,
    bar_color: str,
    csv_key: str,
    csv_file: str,
) -> None:
    """KPI cards, results table, bar chart, CSV export — shared across tabs."""
    c1, c2, c3, c4 = st.columns(4)
    for col_obj, val, lbl in [
        (c1, str(n_markets),       "Markets Selected"),
        (c2, fmt_int(total_hhs),   hh_label),
        (c3, fmt_int(total_aud),   f"{audience_label} HHs"),
        (c4, fmt_pct(overall_pct), f"Avg {pct_label}"),
    ]:
        col_obj.markdown(
            f'<div class="kpi-card"><div class="val">{val}</div>'
            f'<div class="lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.markdown(
        f'<div class="step-pill">Results — {n_markets}-Market Footprint · {audience_label}</div>',
        unsafe_allow_html=True,
    )
    rows = []
    for _, r in result.sort_values(hh_col, ascending=False).iterrows():
        aud_pct_val = fmt_pct(float(r["audience_pct"])) if pd.notna(r["audience_pct"]) else "—"
        rows.append({
            "DMA":                              r["dma_name"],
            "US HH Rank":                       int(r["us_hh_rank"]),
            hh_label:                           fmt_int(int(r[hh_col])),
            f"% of {n_markets}-Mkt Footprint":  fmt_pct(float(r["footprint_pct"])),
            f"{audience_label} (HHs)":          fmt_int(int(r["audience_hhs"])),
            f"{audience_label} {pct_label}":    aud_pct_val,
        })
    rows.append({
        "DMA":                              "TOTAL",
        "US HH Rank":                       "",
        hh_label:                           fmt_int(total_hhs),
        f"% of {n_markets}-Mkt Footprint":  "100.0%",
        f"{audience_label} (HHs)":          fmt_int(total_aud),
        f"{audience_label} {pct_label}":    fmt_pct(overall_pct),
    })
    disp_df  = pd.DataFrame(rows)
    last_idx = len(disp_df) - 1

    def _row_style(row):
        if row.name == last_idx:
            return [f"background-color: {NAVY}; font-weight: bold; color: {LIME}"] * len(row)
        return [""] * len(row)

    st.dataframe(disp_df.style.apply(_row_style, axis=1), use_container_width=True, hide_index=True)

    chart = result.sort_values("audience_pct", ascending=True).copy()
    chart["pct_f"] = chart["audience_pct"].apply(lambda v: float(v) * 100 if pd.notna(v) else 0.0)
    fig = go.Figure(go.Bar(
        x=chart["pct_f"].tolist(),
        y=chart["dma_name"].tolist(),
        orientation="h",
        marker_color=bar_color,
        text=chart["audience_pct"].apply(lambda v: fmt_pct(float(v)) if pd.notna(v) else "—").tolist(),
        textposition="outside",
    ))
    fig.update_layout(
        title=dict(text=f"{audience_label} — {pct_label} by DMA", font_color=LIGHT_CYAN),
        xaxis=dict(title=pct_label, tickformat=".1f", ticksuffix="%",
                   gridcolor=BORDER, title_font_color=LIGHT_CYAN),
        yaxis=dict(gridcolor=BORDER),
        plot_bgcolor=DARK_BG, paper_bgcolor=DARK_BG, font_color=LIGHT_CYAN,
        height=max(320, 42 * len(chart)), margin=dict(l=210, r=90, t=55, b=40),
    )
    fig.add_vline(x=overall_pct * 100, line_dash="dash", line_color=LIME,
                  annotation_text=f"Avg {fmt_pct(overall_pct)}", annotation_font_color=LIME)
    st.plotly_chart(fig, use_container_width=True)

    csv_bytes = disp_df.to_csv(index=False).encode()
    st.download_button("📥 Export CSV", data=csv_bytes, file_name=csv_file,
                       mime="text/csv", key=csv_key)


# ── Data loaders ───────────────────────────────────────────────────────────────
# DMA universe is sourced from locality_attributes_latest (LOCALITY_ID spine)
# for self-consistency with audience numerators in this app.

@st.cache_data(ttl=3600, show_spinner=False)
def load_dma_list() -> pd.DataFrame:
    """All DMAs with HH counts and national rank."""
    df = run_query("""
        SELECT
            d.dma_code,
            d.dma_name,
            COUNT(DISTINCT a.LOCALITY_ID)                              AS hh_count,
            RANK() OVER (ORDER BY COUNT(DISTINCT a.LOCALITY_ID) DESC)  AS us_hh_rank
        FROM locality_dev.akkio.locality_attributes_latest a
        JOIN locality_dev.default.dma_codes_v3             d
          ON a.DMA_CODE = CAST(d.dma_code AS STRING)
        WHERE a.DMA_CODE IS NOT NULL
        GROUP BY d.dma_code, d.dma_name
        ORDER BY hh_count DESC
    """)
    df["hh_count"]   = df["hh_count"].astype(int)
    df["us_hh_rank"] = df["us_hh_rank"].astype(int)
    return df


# TODO: Add loaders for each tab's data source, e.g.:
#
# @st.cache_data(ttl=3600, show_spinner=False)
# def load_mosaic_segments() -> pd.DataFrame:
#     """All Mosaic persona codes + names for the segment dropdown."""
#     return run_query("""
#         SELECT DISTINCT s.SEGMENT_ID AS mosaic_code, d.mosaic_name
#         FROM locality_dev.akkio.experian_mosaic_segments s
#         JOIN locality_dev.akkio.experian_mosaic_hh_decode d
#           ON s.SEGMENT_ID = d.mosaic_code
#         ORDER BY mosaic_code
#     """)
#
# @st.cache_data(ttl=1800, show_spinner=False)
# def load_mosaic_market_data(dma_codes: tuple, mosaic_code: str) -> pd.DataFrame:
#     """Mosaic persona penetration per DMA."""
#     dma_filter = ", ".join(f"'{c}'" for c in dma_codes)
#     df = run_query(f"""
#         SELECT
#             d.dma_name,
#             a.DMA_CODE                                         AS dma_code,
#             COUNT(DISTINCT a.LOCALITY_ID)                      AS hh_count,
#             COUNT(DISTINCT CASE WHEN s.SEGMENT_ID = '{mosaic_code}'
#                                 THEN a.LOCALITY_ID END)        AS audience_hhs
#         FROM locality_dev.akkio.locality_attributes_latest    a
#         JOIN locality_dev.default.dma_codes_v3                d  ON a.DMA_CODE = CAST(d.dma_code AS STRING)
#         LEFT JOIN locality_dev.akkio.experian_mosaic_segments s  ON a.LOCALITY_ID = s.LOCALITY_ID
#         WHERE a.DMA_CODE IN ({dma_filter})
#         GROUP BY d.dma_name, a.DMA_CODE
#         ORDER BY hh_count DESC
#     """)
#     df["hh_count"]    = df["hh_count"].astype(int)
#     df["audience_hhs"] = df["audience_hhs"].astype(int)
#     return df


# ── Tab functions ──────────────────────────────────────────────────────────────
# TODO: Add one function per tab. Signature mirrors market_overview pattern:
#
# def _mosaic_tab(selected_names, selected_codes, n_markets, dma_df) -> None:
#     st.markdown('<div class="step-pill">Step 2 — Select Persona</div>',
#                 unsafe_allow_html=True)
#
#     with st.spinner("Loading Mosaic segments…"):
#         seg_df = load_mosaic_segments()
#
#     seg_mode = st.radio(
#         "Selection mode:",
#         ["Single segment", "Boolean logic  (AND / OR / NOT)"],
#         horizontal=True, label_visibility="collapsed", key="mosaic_mode",
#     )
#
#     seg_labels = seg_df["mosaic_name"].tolist()
#
#     if seg_mode == "Single segment":
#         chosen = st.selectbox("Choose a persona:", [""] + seg_labels, key="mosaic_single",
#                               format_func=lambda x: "— Select —" if x == "" else x)
#         if not chosen:
#             return
#         audience_label = chosen
#         mosaic_code = seg_df.loc[seg_df["mosaic_name"] == chosen, "mosaic_code"].iloc[0]
#         with st.spinner(f"Loading '{chosen}'…"):
#             result = load_mosaic_market_data(tuple(sorted(selected_codes)), mosaic_code)
#     else:
#         inc_any, inc_all, exc = _boolean_selector(seg_labels, key_prefix="mosaic")
#         # TODO: build boolean query and call loader
#         st.info("Boolean mode coming soon.")
#         return
#
#     result = result.merge(dma_df[["dma_code", "us_hh_rank"]], on="dma_code", how="left")
#     result["footprint_pct"] = result["hh_count"] / result["hh_count"].sum()
#     result["audience_pct"]  = result["audience_hhs"] / result["hh_count"].replace(0, pd.NA)
#     total_hhs   = int(result["hh_count"].sum())
#     total_aud   = int(result["audience_hhs"].sum())
#     overall_pct = total_aud / total_hhs if total_hhs > 0 else 0.0
#
#     _render_results(result, audience_label, n_markets, total_hhs, total_aud, overall_pct,
#                     hh_col="hh_count", hh_label="Total HHs", pct_label="% of HHs",
#                     bar_color=CYAN, csv_key="mosaic_csv", csv_file="persona_overview.csv")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Persona Overview",
        page_icon="👤",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown("""
    <div class="header-bar">
        <h1>👤 Persona Overview</h1>
        <p>TODO: Add description</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Step 1: DMA multiselect (shared across all tabs) ──────────────────────
    st.markdown('<div class="step-pill">Step 1 — Select Markets</div>', unsafe_allow_html=True)

    with st.spinner("Loading DMA universe…"):
        dma_df = load_dma_list()

    dma_code_of = dict(zip(dma_df["dma_name"], dma_df["dma_code"]))
    hh_of       = dict(zip(dma_df["dma_name"], dma_df["hh_count"]))

    selected_names = st.multiselect(
        "Choose one or more DMAs:",
        options=dma_df["dma_name"].tolist(),
        default=None,
        format_func=lambda n: f"{n}  —  {hh_of[n]:,.0f} HHs",
        placeholder="Search or select markets…",
    )

    if not selected_names:
        st.info("ℹ️  Select at least one DMA to continue.")
        return

    selected_codes = [dma_code_of[n] for n in selected_names]
    n_markets      = len(selected_codes)

    # ── Tabs — add one per data source ────────────────────────────────────────
    st.markdown("---")
    # TODO: Uncomment and extend once tab functions are implemented above
    # tab1, tab2 = st.tabs(["  👤  Mosaic Personas  ", "  📊  Demographics  "])
    # with tab1:
    #     _mosaic_tab(selected_names, selected_codes, n_markets, dma_df)
    # with tab2:
    #     _demo_tab(selected_names, selected_codes, n_markets, dma_df)

    tab1, = st.tabs(["  👤  Personas (coming soon)  "])
    with tab1:
        st.info("🚧  Implement a loader and tab function, then wire it in above.")


if __name__ == "__main__":
    main()
