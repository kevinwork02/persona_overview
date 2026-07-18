"""
Persona Overview
Top-indexing Experian Mosaic audience profiles and AI-generated personas by DMA.

For each selected DMA, finds the 5 Mosaic segments that over-index most relative
to the national average, then calls an LLM to synthesize a natural-language
audience persona from those segments.

Data model:
  locality_dev.akkio.locality_attributes_latest    → LOCALITY_ID, DMA_CODE (108M HH spine)
  locality_dev.akkio.experian_mosaic_segments      → LOCALITY_ID, SEGMENT_ID
  locality_dev.akkio.experian_mosaic_hh_decode     → mosaic_code, mosaic_name
  locality_dev.default.dma_codes_v3                → dma_code, dma_name
"""

import os
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from databricks import sql
import openai


# ── Configuration ──────────────────────────────────────────────────────────────
def _cfg(env_key: str, secret_key: str | None = None) -> str:
    """Read from st.secrets (case-insensitive) then os.environ."""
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


# ── Palette ────────────────────────────────────────────────────────────────────
NAVY       = "#1B2A4A"
CYAN       = "#00BCD4"
LIGHT_CYAN = "#80DEEA"
LIME       = "#C5E063"
DARK_BG    = "#0d1f3a"
BORDER     = "#2a3d5e"
AMBER      = "#FFB74D"


# ── DB helpers ─────────────────────────────────────────────────────────────────
def _conn():
    for name, val in [
        ("DATABRICKS_SERVER_HOSTNAME", SERVER_HOSTNAME),
        ("DATABRICKS_HTTP_PATH",       HTTP_PATH),
        ("DATABRICKS_TOKEN",           TOKEN),
    ]:
        if not val:
            raise ValueError(f"{name} secret is missing or empty.")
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
    return f"{float(v):.1f}%"


# ── CSS ────────────────────────────────────────────────────────────────────────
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
.persona-card {{
    background: {NAVY}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 1.25rem 1.5rem; margin-bottom: 0.5rem;
    border-left: 4px solid {CYAN};
}}
.persona-card h3 {{
    color: {CYAN}; margin: 0 0 0; font-size: 1.1rem; display: inline;
}}
.persona-card .hh-sub {{
    font-size: 0.75rem; color: {LIGHT_CYAN}; font-weight: 400; margin-left: 0.5rem;
}}
.persona-quote {{
    background: {DARK_BG}; border-left: 3px solid {LIME};
    border-radius: 0 8px 8px 0; padding: 0.9rem 1.1rem; margin-top: 0.75rem;
}}
.persona-quote .qlabel {{
    font-size: 0.68rem; color: {LIME}; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.09em; margin-bottom: 0.4rem;
}}
.persona-quote .qtext {{
    font-size: 0.92rem; color: {LIGHT_CYAN}; line-height: 1.65;
}}
</style>
"""


# ── Data loaders ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_dma_list() -> pd.DataFrame:
    """All DMAs with HH counts from the LOCALITY_ID spine."""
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


@st.cache_data(ttl=1800, show_spinner=False)
def load_mosaic_top5_indexed(dma_codes: tuple) -> pd.DataFrame:
    """
    Top 5 Mosaic segments per DMA ranked by index score.
    Index = (DMA segment %) / (national segment %).
    Segments with < 500 HHs in the DMA are excluded to suppress noise.
    """
    dma_filter = ", ".join(f"'{c}'" for c in dma_codes)
    df = run_query(f"""
    WITH national_universe AS (
        SELECT COUNT(DISTINCT LOCALITY_ID) AS total_national_hhs
        FROM locality_dev.akkio.locality_attributes_latest
    ),
    national_seg AS (
        SELECT SEGMENT_ID, COUNT(DISTINCT LOCALITY_ID) AS national_seg_hhs
        FROM locality_dev.akkio.experian_mosaic_segments
        GROUP BY SEGMENT_ID
    ),
    dma_totals AS (
        SELECT DMA_CODE, COUNT(DISTINCT LOCALITY_ID) AS dma_total_hhs
        FROM locality_dev.akkio.locality_attributes_latest
        WHERE DMA_CODE IN ({dma_filter})
        GROUP BY DMA_CODE
    ),
    dma_seg AS (
        SELECT a.DMA_CODE, s.SEGMENT_ID, COUNT(DISTINCT a.LOCALITY_ID) AS dma_seg_hhs
        FROM locality_dev.akkio.locality_attributes_latest a
        JOIN locality_dev.akkio.experian_mosaic_segments   s ON a.LOCALITY_ID = s.LOCALITY_ID
        WHERE a.DMA_CODE IN ({dma_filter})
        GROUP BY a.DMA_CODE, s.SEGMENT_ID
    ),
    ranked AS (
        SELECT
            d.dma_name,
            ds.DMA_CODE                                                           AS dma_code,
            ds.SEGMENT_ID                                                         AS mosaic_code,
            dec.mosaic_name,
            dt.dma_total_hhs,
            ds.dma_seg_hhs                                                        AS audience_hhs,
            ROUND(ds.dma_seg_hhs * 100.0 / dt.dma_total_hhs,             2)      AS dma_pct,
            ROUND(ns.national_seg_hhs * 100.0 / nu.total_national_hhs,   2)      AS national_pct,
            ROUND(
                (ds.dma_seg_hhs * 1.0 / dt.dma_total_hhs)
                / NULLIF(ns.national_seg_hhs * 1.0 / nu.total_national_hhs, 0),
            2)                                                                    AS index_score,
            ROW_NUMBER() OVER (
                PARTITION BY ds.DMA_CODE
                ORDER BY
                    (ds.dma_seg_hhs * 1.0 / dt.dma_total_hhs)
                    / NULLIF(ns.national_seg_hhs * 1.0 / nu.total_national_hhs, 0) DESC
            )                                                                     AS rn
        FROM dma_seg ds
        JOIN dma_totals      dt  ON dt.DMA_CODE    = ds.DMA_CODE
        JOIN national_seg    ns  ON ns.SEGMENT_ID  = ds.SEGMENT_ID
        CROSS JOIN national_universe nu
        JOIN locality_dev.default.dma_codes_v3            d
          ON ds.DMA_CODE = CAST(d.dma_code AS STRING)
        JOIN locality_dev.akkio.experian_mosaic_hh_decode dec
          ON dec.mosaic_code = ds.SEGMENT_ID
        WHERE ds.dma_seg_hhs >= 500
    )
    SELECT dma_name, dma_code, mosaic_code, mosaic_name,
           dma_total_hhs, audience_hhs, dma_pct, national_pct, index_score
    FROM   ranked
    WHERE  rn <= 5
    ORDER  BY dma_name, index_score DESC
    """)
    for col in ["dma_pct", "national_pct", "index_score"]:
        df[col] = df[col].astype(float)
    for col in ["dma_total_hhs", "audience_hhs"]:
        df[col] = df[col].astype(int)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def generate_persona(dma_name: str, top5_json: str) -> str:
    """
    LLM call: synthesize a 2-3 sentence audience persona from top 5 Mosaic segments.
    top5_json is a JSON string (list of dicts) — used as the cache key.
    """
    segments = json.loads(top5_json)
    lines = "\n".join(
        f"  {i+1}. {s['mosaic_name']} — {s['dma_pct']:.1f}% of HHs "
        f"(index: {s['index_score']:.2f}x national)"
        for i, s in enumerate(segments)
    )
    prompt = (
        f"You are a media planning strategist. Based on the top 5 over-indexing "
        f"Experian Mosaic audience segments in the {dma_name} DMA, write a 2-3 sentence "
        f"audience persona capturing this market's dominant household profile — "
        f"their lifestyle, values, and media consumption habits.\n\n"
        f"Top 5 over-indexing Mosaic segments in {dma_name}:\n{lines}\n\n"
        f"Start with \"This market's audience...\" Be specific and actionable for a media buyer."
    )
    client = openai.OpenAI(
        api_key=TOKEN,
        base_url=f"https://{SERVER_HOSTNAME}/serving-endpoints",
    )
    resp = client.chat.completions.create(
        model="databricks-claude-sonnet-4-6",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=280,
        temperature=0.4,
    )
    return resp.choices[0].message.content.strip()


# ── Persona card renderer ──────────────────────────────────────────────────────
def _render_persona_card(
    dma_name: str,
    top5: pd.DataFrame,
    persona_text: str,
    card_idx: int,
) -> None:
    """One DMA: header + side-by-side [ranked table | index bar chart] + AI persona quote."""
    total_hhs = fmt_int(int(top5["dma_total_hhs"].iloc[0]))

    st.markdown(
        f'<div class="persona-card">'
        f'<h3>📍 {dma_name}</h3>'
        f'<span class="hh-sub">{total_hhs} HHs</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_tbl, col_chart = st.columns([1.15, 0.85])

    with col_tbl:
        st.markdown('<div class="step-pill">Top 5 Indexing Segments</div>', unsafe_allow_html=True)
        tbl = pd.DataFrame([
            {
                "#":              i + 1,
                "Mosaic Segment": r["mosaic_name"],
                "DMA %":          fmt_pct(r["dma_pct"]),
                "Natl %":         fmt_pct(r["national_pct"]),
                "Index":          f"{r['index_score']:.2f}×",
            }
            for i, r in top5.iterrows()
        ])
        st.dataframe(tbl, use_container_width=True, hide_index=True)

    with col_chart:
        chart = top5.sort_values("index_score", ascending=True)
        labels = [
            (n[:32] + "…") if len(n) > 32 else n
            for n in chart["mosaic_name"].tolist()
        ]
        colors = [LIME if v >= 1.5 else CYAN for v in chart["index_score"]]
        fig = go.Figure(go.Bar(
            x=chart["index_score"].tolist(),
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}×" for v in chart["index_score"]],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis=dict(
                title="Index vs National",
                gridcolor=BORDER,
                title_font_color=LIGHT_CYAN,
            ),
            yaxis=dict(gridcolor=BORDER),
            plot_bgcolor=DARK_BG,
            paper_bgcolor=DARK_BG,
            font_color=LIGHT_CYAN,
            height=220,
            margin=dict(l=10, r=70, t=15, b=40),
        )
        fig.add_vline(
            x=1.0, line_dash="dash", line_color=AMBER,
            annotation_text="Natl avg", annotation_font_color=AMBER,
        )
        st.plotly_chart(fig, use_container_width=True, key=f"idx_chart_{card_idx}")

    # AI persona quote block
    st.markdown(
        f'<div class="persona-quote">'
        f'<div class="qlabel">✨ AI Persona</div>'
        f'<div class="qtext">{persona_text}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)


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
        <p>Top-indexing Mosaic audience profiles + AI-generated personas by DMA</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Step 1: Market selection ───────────────────────────────────────────────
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

    # ── Step 2: Index Mosaic segments ─────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="step-pill">Step 2 — Audience Personas</div>', unsafe_allow_html=True)

    with st.spinner(f"Indexing Mosaic segments for {len(selected_names)} market(s)…"):
        top5_all = load_mosaic_top5_indexed(tuple(sorted(selected_codes)))

    if top5_all.empty:
        st.error("No Mosaic index data returned. Check experian_mosaic_segments is populated.")
        return

    # ── Step 3: One persona card per DMA ──────────────────────────────────────
    for card_idx, dma_name in enumerate(selected_names, start=1):
        dma_top5 = (
            top5_all[top5_all["dma_name"] == dma_name]
            .head(5)
            .reset_index(drop=True)
        )
        if dma_top5.empty:
            st.warning(f"No Mosaic index data found for {dma_name}.")
            continue

        with st.spinner(f"Generating persona for {dma_name}…"):
            top5_json = dma_top5[
                ["mosaic_name", "dma_pct", "national_pct", "index_score"]
            ].to_json(orient="records")
            persona_text = generate_persona(dma_name, top5_json)

        _render_persona_card(dma_name, dma_top5, persona_text, card_idx)


if __name__ == "__main__":
    main()
