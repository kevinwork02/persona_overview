"""
Persona Overview
Top-indexing Experian Mosaic audience profiles + AI-generated personas by DMA.
Optionally surfaces ConsumerView audiences with high Mosaic HH overlap + boolean logic.

Data model:
  experian_mosaic_segments.LOCALITY_ID
    -> locality_attributes_latest.LOCALITY_ID -> LUID
    -> experian_location.luid -> dma   (DMA bridge — locality_attributes_latest has NO DMA_CODE)
  experian_consumerview.recd_luid     (526 BOOLEAN audience flags, joined via luid)
  experian_mosaic_hh_decode.mosaic_code -> mosaic_name
  dma_codes_v3.dma_code -> dma_name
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


def fmt_label(col: str) -> str:
    """snake_case → Title Case; strip Rc prefix."""
    label = col.replace("_", " ").title()
    if label.lower().startswith("rc "):
        label = label[3:]
    return label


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
.persona-card h3 {{ color: {CYAN}; margin: 0; font-size: 1.1rem; display: inline; }}
.persona-card .hh-sub {{ font-size: 0.75rem; color: {LIGHT_CYAN}; font-weight: 400; margin-left: 0.5rem; }}
.persona-quote {{
    background: {DARK_BG}; border-left: 3px solid {LIME};
    border-radius: 0 8px 8px 0; padding: 0.9rem 1.1rem; margin-top: 0.75rem;
}}
.persona-quote .qlabel {{
    font-size: 0.68rem; color: {LIME}; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.09em; margin-bottom: 0.4rem;
}}
.persona-quote .qtext {{ font-size: 0.92rem; color: {LIGHT_CYAN}; line-height: 1.65; }}
.cv-section {{
    background: {DARK_BG}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 1rem 1.25rem; margin-top: 0.75rem;
}}
.bool-group {{
    border-radius: 6px; padding: 0.7rem 1rem; margin-bottom: 0.5rem;
}}
.bool-inc  {{ background: #0d2b1a; border-left: 3px solid #2ECC71; }}
.bool-and  {{ background: #0d1f3a; border-left: 3px solid {LIGHT_CYAN}; }}
.bool-excl {{ background: #2a1515; border-left: 3px solid #E74C3C; }}
.bool-head {{ font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
              letter-spacing: 0.08em; margin-bottom: 0.3rem; }}
.bool-pills {{ display: flex; flex-wrap: wrap; gap: 0.3rem; }}
.pill {{
    display: inline-block; font-size: 0.78rem; padding: 0.2rem 0.6rem;
    border-radius: 999px; border: 1px solid;
}}
.pill-inc  {{ color: #2ECC71; border-color: #2ECC71; }}
.pill-and  {{ color: {LIGHT_CYAN}; border-color: {LIGHT_CYAN}; }}
.pill-excl {{ color: #E74C3C; border-color: #E74C3C; }}
</style>
"""


# ── Data loaders ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_dma_list() -> pd.DataFrame:
    df = run_query("""
        SELECT
            d.dma_code,
            d.dma_name,
            COUNT(DISTINCT el.luid)                              AS hh_count,
            RANK() OVER (ORDER BY COUNT(DISTINCT el.luid) DESC)  AS us_hh_rank
        FROM locality_dev.silver.experian_location el
        JOIN locality_dev.default.dma_codes_v3     d  ON el.dma = CAST(d.dma_code AS STRING)
        WHERE el.dma IS NOT NULL
        GROUP BY d.dma_code, d.dma_name
        ORDER BY hh_count DESC
    """)
    df["hh_count"]   = df["hh_count"].astype(int)
    df["us_hh_rank"] = df["us_hh_rank"].astype(int)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def load_mosaic_top5_indexed(dma_codes: tuple) -> pd.DataFrame:
    """Top 5 Mosaic segments per DMA ranked by index (DMA% / national%)."""
    dma_filter = ", ".join(f"'{c}'" for c in dma_codes)
    df = run_query(f"""
    WITH
    hh_dma_mosaic AS (
        SELECT el.luid, el.dma AS dma_code, ms.SEGMENT_ID
        FROM locality_dev.akkio.experian_mosaic_segments   ms
        JOIN locality_dev.akkio.locality_attributes_latest la  ON la.LOCALITY_ID = ms.LOCALITY_ID
        JOIN locality_dev.silver.experian_location         el  ON el.luid        = la.LUID
    ),
    national_universe AS (
        SELECT COUNT(DISTINCT luid) AS total_national_hhs FROM hh_dma_mosaic
    ),
    national_seg AS (
        SELECT SEGMENT_ID, COUNT(DISTINCT luid) AS national_seg_hhs
        FROM hh_dma_mosaic GROUP BY SEGMENT_ID
    ),
    dma_totals AS (
        SELECT dma_code, COUNT(DISTINCT luid) AS dma_total_hhs
        FROM hh_dma_mosaic WHERE dma_code IN ({dma_filter}) GROUP BY dma_code
    ),
    dma_seg AS (
        SELECT dma_code, SEGMENT_ID, COUNT(DISTINCT luid) AS dma_seg_hhs
        FROM hh_dma_mosaic WHERE dma_code IN ({dma_filter}) GROUP BY dma_code, SEGMENT_ID
    ),
    ranked AS (
        SELECT
            d.dma_name,
            ds.dma_code,
            ds.SEGMENT_ID                                                      AS mosaic_code,
            dec.mosaic_name,
            dt.dma_total_hhs,
            ds.dma_seg_hhs                                                     AS audience_hhs,
            ROUND(ds.dma_seg_hhs * 100.0 / dt.dma_total_hhs,           2)     AS dma_pct,
            ROUND(ns.national_seg_hhs * 100.0 / nu.total_national_hhs, 2)     AS national_pct,
            ROUND(
                (ds.dma_seg_hhs * 1.0 / dt.dma_total_hhs)
                / NULLIF(ns.national_seg_hhs * 1.0 / nu.total_national_hhs, 0),
            2)                                                                  AS index_score,
            ROW_NUMBER() OVER (
                PARTITION BY ds.dma_code
                ORDER BY
                    (ds.dma_seg_hhs * 1.0 / dt.dma_total_hhs)
                    / NULLIF(ns.national_seg_hhs * 1.0 / nu.total_national_hhs, 0) DESC
            ) AS rn
        FROM dma_seg ds
        JOIN dma_totals    dt  ON dt.dma_code    = ds.dma_code
        JOIN national_seg  ns  ON ns.SEGMENT_ID  = ds.SEGMENT_ID
        CROSS JOIN national_universe nu
        JOIN locality_dev.default.dma_codes_v3            d   ON ds.dma_code    = CAST(d.dma_code AS STRING)
        JOIN locality_dev.akkio.experian_mosaic_hh_decode dec ON dec.mosaic_code = ds.SEGMENT_ID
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
def load_audience_columns() -> pd.DataFrame:
    """All BOOLEAN columns from experian_consumerview + experian_marketing_attributes."""
    return run_query("""
        SELECT column_name, 'experian_consumerview' AS source_table
        FROM locality_dev.information_schema.columns
        WHERE table_schema = 'silver'
          AND table_name   = 'experian_consumerview'
          AND data_type    = 'BOOLEAN'
        ORDER BY column_name
    """)


@st.cache_data(ttl=1800, show_spinner=False)
def compute_cv_overlap(
    dma_code: str,
    mosaic_codes: tuple,
    candidate_cols_json: str,
) -> pd.DataFrame:
    """
    Actual ConsumerView overlap rates for ~30 candidate columns
    against the Mosaic HH set in the DMA.
    Returns DataFrame: column_name, label, source_table, overlap_pct, sorted desc.
    """
    candidates = json.loads(candidate_cols_json)   # list of {column_name, source_table, label}
    if not candidates:
        return pd.DataFrame()

    mosaic_filter = ", ".join(f"'{c}'" for c in mosaic_codes)

    # Build one-row SUM query for all candidate columns
    col_exprs = ",\n        ".join(
        f"SUM(CASE WHEN cv.`{c['column_name']}` = TRUE THEN 1 ELSE 0 END) AS `{c['column_name']}`"
        for c in candidates
    )
    q = f"""
    WITH mosaic_hhs AS (
        SELECT DISTINCT el.luid
        FROM locality_dev.akkio.experian_mosaic_segments   ms
        JOIN locality_dev.akkio.locality_attributes_latest la  ON la.LOCALITY_ID = ms.LOCALITY_ID
        JOIN locality_dev.silver.experian_location         el  ON el.luid        = la.LUID
        WHERE el.dma = '{dma_code}'
          AND ms.SEGMENT_ID IN ({mosaic_filter})
    )
    SELECT
        {col_exprs},
        COUNT(*) AS total_hhs
    FROM locality_dev.silver.experian_consumerview cv
    WHERE cv.recd_luid IN (SELECT luid FROM mosaic_hhs)
    """
    row = run_query(q)
    if row.empty:
        return pd.DataFrame()

    total = int(row["total_hhs"].iloc[0])
    if total == 0:
        return pd.DataFrame()

    rows = []
    for c in candidates:
        col = c["column_name"]
        if col in row.columns:
            overlap_pct = float(row[col].iloc[0]) / total * 100
            rows.append({
                "column_name":  col,
                "label":        c["label"],
                "source_table": c["source_table"],
                "overlap_pct":  round(overlap_pct, 1),
            })

    return (
        pd.DataFrame(rows)
        .sort_values("overlap_pct", ascending=False)
        .reset_index(drop=True)
    )


@st.cache_data(ttl=3600, show_spinner=False)
def generate_persona(dma_name: str, top5_json: str) -> str:
    """LLM: 2-3 sentence audience persona from top 5 Mosaic segments."""
    segments = json.loads(top5_json)
    lines = "\n".join(
        f"  {i+1}. {s['mosaic_name']} — {s['dma_pct']:.1f}% of HHs "
        f"(index: {s['index_score']:.2f}x national)"
        for i, s in enumerate(segments)
    )
    prompt = (
        f"Based on these top 5 over-indexing Experian Mosaic segments in {dma_name}:\n{lines}\n\n"
        f"Respond with exactly two lines — nothing else:\n"
        f"Line 1: A 3-5 word persona title (e.g. \"Urban Multicultural Strivers\")\n"
        f"Line 2: One sharp sentence — who these households ARE: their identity, culture, and values. "
        f"No \"This market's audience\" opener. No media recommendations. Write it like a real person type."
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


@st.cache_data(ttl=3600, show_spinner=False)
def llm_narrow_cv_candidates(
    dma_name: str,
    top5_json: str,
    persona_text: str,
    all_labels_json: str,
) -> str:
    """
    LLM selects ~30 ConsumerView column names most likely to overlap
    with the Mosaic persona.  Returns JSON list of column names.
    """
    segments  = json.loads(top5_json)
    all_items = json.loads(all_labels_json)   # [{column_name, label, source_table}, ...]
    mosaic_names = [s["mosaic_name"] for s in segments]

    # Present labels to LLM (column_name only is enough for matching)
    label_lines = "\n".join(f"- {it['column_name']}: {it['label']}" for it in all_items)

    prompt = (
        f"You are a data analyst selecting Experian ConsumerView audience segments "
        f"that are most likely to have high household overlap with a specific Mosaic persona.\n\n"
        f"DMA: {dma_name}\n"
        f"Top Mosaic segments: {', '.join(mosaic_names)}\n"
        f"Persona summary: {persona_text[:400]}\n\n"
        f"From the ConsumerView columns below, select the 30 most likely to have "
        f"high household overlap with this persona. Return ONLY a JSON array of the "
        f"exact column_name strings, no explanation.\n\n"
        f"ConsumerView columns:\n{label_lines}"
    )
    client = openai.OpenAI(
        api_key=TOKEN,
        base_url=f"https://{SERVER_HOSTNAME}/serving-endpoints",
    )
    resp = client.chat.completions.create(
        model="databricks-claude-sonnet-4-6",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.2,
    )
    raw = resp.choices[0].message.content.strip()
    # Extract JSON array from response
    start = raw.find("[")
    end   = raw.rfind("]") + 1
    return raw[start:end] if start >= 0 else "[]"


@st.cache_data(ttl=3600, show_spinner=False)
def generate_cv_boolean_logic(
    dma_name: str,
    top_cv_json: str,
    persona_text: str,
) -> str:
    """
    LLM organizes top ConsumerView audiences by overlap into boolean groups.
    Returns JSON: {"include_any": [...labels], "include_all": [...labels], "exclude": [...labels]}
    """
    top_cv = json.loads(top_cv_json)
    lines  = "\n".join(
        f"  {i+1}. {r['label']} ({r['overlap_pct']:.1f}% overlap)"
        for i, r in enumerate(top_cv)
    )
    prompt = (
        f"You are a media planning strategist. Organize these Experian ConsumerView "
        f"audience segments (ranked by overlap with a Mosaic persona in {dma_name}) "
        f"into boolean targeting groups for a media buyer.\n\n"
        f"Persona: {persona_text[:300]}\n\n"
        f"ConsumerView audiences by overlap:\n{lines}\n\n"
        f"Return ONLY a JSON object with three keys:\n"
        f"  include_any: audiences to include if the HH matches ANY of them (primary reach)\n"
        f"  include_all: audiences the HH should match ALL of (optional refinement; keep short)\n"
        f"  exclude: audiences that would contradict this persona (optional; keep short or empty)\n\n"
        f"Use the exact label strings from the list above. Return only valid JSON."
    )
    client = openai.OpenAI(
        api_key=TOKEN,
        base_url=f"https://{SERVER_HOSTNAME}/serving-endpoints",
    )
    resp = client.chat.completions.create(
        model="databricks-claude-sonnet-4-6",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.2,
    )
    raw   = resp.choices[0].message.content.strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    return raw[start:end] if start >= 0 else '{"include_any":[],"include_all":[],"exclude":[]}'


# ── Renderers ──────────────────────────────────────────────────────────────────
def _render_persona_card(
    dma_name: str,
    dma_code: str,
    top5: pd.DataFrame,
    persona_text: str,
    card_idx: int,
) -> None:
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
        chart  = top5.sort_values("index_score", ascending=True)
        labels = [(n[:32] + "…") if len(n) > 32 else n for n in chart["mosaic_name"].tolist()]
        colors = [LIME if v >= 1.5 else CYAN for v in chart["index_score"]]
        fig    = go.Figure(go.Bar(
            x=chart["index_score"].tolist(), y=labels,
            orientation="h", marker_color=colors,
            text=[f"{v:.2f}×" for v in chart["index_score"]],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis=dict(title="Index vs National", gridcolor=BORDER, title_font_color=LIGHT_CYAN),
            yaxis=dict(gridcolor=BORDER),
            plot_bgcolor=DARK_BG, paper_bgcolor=DARK_BG, font_color=LIGHT_CYAN,
            height=220, margin=dict(l=10, r=70, t=15, b=40),
        )
        fig.add_vline(x=1.0, line_dash="dash", line_color=AMBER,
                      annotation_text="Natl avg", annotation_font_color=AMBER)
        st.plotly_chart(fig, use_container_width=True, key=f"idx_chart_{card_idx}")

    # AI persona — parse title (line 1) + body (line 2) from two-line LLM response
    _parts = persona_text.strip().split("\n", 1)
    _title = _parts[0].strip().strip('"').strip("'") if _parts else ""
    _body  = _parts[1].strip() if len(_parts) > 1 else persona_text
    st.markdown(
        f'<div class="persona-quote">'
        f'<div class="qlabel">✨ Persona</div>'
        f'<div style="font-size:1.05rem;font-weight:700;color:#C5E063;margin-bottom:0.35rem;">{_title}</div>'
        f'<div class="qtext">{_body}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ConsumerView suggestion section
    mosaic_codes = tuple(top5["mosaic_code"].tolist())
    _render_cv_suggestion_section(
        dma_name, dma_code, mosaic_codes, top5.to_json(orient="records"),
        persona_text, card_idx,
    )
    st.markdown("<br>", unsafe_allow_html=True)


def _render_cv_suggestion_section(
    dma_name: str,
    dma_code: str,
    mosaic_codes: tuple,
    top5_json: str,
    persona_text: str,
    card_idx: int,
) -> None:
    """Button-gated ConsumerView audience suggestions with boolean logic."""
    key = f"show_cv_{card_idx}"
    if key not in st.session_state:
        st.session_state[key] = False

    if not st.session_state[key]:
        st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "🎯  See suggested ConsumerView audiences for this persona",
            key=f"btn_cv_{card_idx}",
        ):
            st.session_state[key] = True
            st.rerun()
        return

    # ── User said yes — run the pipeline ─────────────────────────────────────
    st.markdown('<div class="cv-section">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="step-pill">ConsumerView Audiences — {dma_name}</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Loading ConsumerView column catalog…"):
        aud_df = load_audience_columns()

    all_items = [
        {"column_name": r["column_name"], "label": fmt_label(r["column_name"]),
         "source_table": r["source_table"]}
        for _, r in aud_df.iterrows()
    ]
    all_labels_json = json.dumps(all_items)

    with st.spinner("Identifying candidate audiences (semantic pass)…"):
        candidate_names_json = llm_narrow_cv_candidates(
            dma_name, top5_json, persona_text, all_labels_json
        )

    try:
        candidate_names = json.loads(candidate_names_json)
    except Exception:
        candidate_names = []

    # Filter to valid columns from aud_df
    valid_cols = {r["column_name"] for _, r in aud_df.iterrows()}
    candidates = [
        it for it in all_items
        if it["column_name"] in candidate_names and it["column_name"] in valid_cols
    ][:30]

    if not candidates:
        st.warning("No ConsumerView candidates matched. Try reloading.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    with st.spinner(f"Computing actual overlap rates for {len(candidates)} candidate segments…"):
        cv_df = compute_cv_overlap(
            dma_code, mosaic_codes, json.dumps(candidates)
        )

    if cv_df.empty:
        st.warning("No overlap data returned. The Mosaic HH set may not have ConsumerView coverage.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    top10 = cv_df.head(10)

    # ── Top 10 overlap table ──────────────────────────────────────────────────
    st.markdown(
        f"Top {len(top10)} ConsumerView audiences by household overlap with "
        f"the {dma_name} Mosaic persona:",
        unsafe_allow_html=False,
    )
    st.dataframe(
        top10.rename(columns={"label": "Audience", "overlap_pct": "Mosaic HH Overlap %",
                               "source_table": "Source"})[["Audience", "Mosaic HH Overlap %", "Source"]],
        use_container_width=True, hide_index=True,
    )

    # ── LLM boolean logic grouping ────────────────────────────────────────────
    with st.spinner("Organizing into boolean targeting logic…"):
        logic_json = generate_cv_boolean_logic(
            dma_name, top10.to_json(orient="records"), persona_text
        )

    try:
        logic = json.loads(logic_json)
    except Exception:
        logic = {"include_any": [], "include_all": [], "exclude": []}

    inc_any = logic.get("include_any", [])
    inc_all = logic.get("include_all", [])
    exclude = logic.get("exclude",     [])

    def _pill(label: str, cls: str) -> str:
        return f'<span class="pill {cls}">{label}</span>'

    if inc_any:
        pills = " ".join(_pill(l, "pill-inc") for l in inc_any)
        st.markdown(
            f'<div class="bool-group bool-inc">'
            f'<div class="bool-head" style="color:#2ECC71;">Include — any of these</div>'
            f'<div class="bool-pills">{pills}</div></div>',
            unsafe_allow_html=True,
        )

    if inc_all:
        pills = " ".join(_pill(l, "pill-and") for l in inc_all)
        st.markdown(
            f'<div class="bool-group bool-and">'
            f'<div class="bool-head" style="color:{LIGHT_CYAN};">AND — also match all of these (optional)</div>'
            f'<div class="bool-pills">{pills}</div></div>',
            unsafe_allow_html=True,
        )

    if exclude:
        pills = " ".join(_pill(l, "pill-excl") for l in exclude)
        st.markdown(
            f'<div class="bool-group bool-excl">'
            f'<div class="bool-head" style="color:#E74C3C;">BUT exclude — any of these</div>'
            f'<div class="bool-pills">{pills}</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(
        "💡 Use these in the **Experian Audiences** tab of the "
        "Target Market Overview app — switch to Boolean mode and paste the segments above."
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Persona Overview", page_icon="👤",
        layout="wide", initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="header-bar">
        <h1>👤 Persona Overview</h1>
        <p>Top-indexing Mosaic audience profiles + AI-generated personas by DMA</p>
    </div>
    """, unsafe_allow_html=True)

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

    st.markdown("---")
    st.markdown('<div class="step-pill">Step 2 — Audience Personas</div>', unsafe_allow_html=True)

    with st.spinner(f"Indexing Mosaic segments for {len(selected_names)} market(s)…"):
        top5_all = load_mosaic_top5_indexed(tuple(sorted(selected_codes)))

    if top5_all.empty:
        st.error("No Mosaic index data returned. Check experian_mosaic_segments is populated.")
        return

    for card_idx, dma_name in enumerate(selected_names, start=1):
        dma_code = dma_code_of[dma_name]
        dma_top5 = (
            top5_all[top5_all["dma_name"] == dma_name]
            .head(5).reset_index(drop=True)
        )
        if dma_top5.empty:
            st.warning(f"No Mosaic index data found for {dma_name}.")
            continue

        with st.spinner(f"Generating persona for {dma_name}…"):
            top5_json = dma_top5[
                ["mosaic_name", "dma_pct", "national_pct", "index_score"]
            ].to_json(orient="records")
            persona_text = generate_persona(dma_name, top5_json)

        _render_persona_card(dma_name, dma_code, dma_top5, persona_text, card_idx)


if __name__ == "__main__":
    main()
