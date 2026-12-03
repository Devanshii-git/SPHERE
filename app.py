"""
SPHERE — Minimal Upload-First UI (CSV / JSON Upload -> Structured Data & Download)
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from sphere_lite.final_arbiter import FinalPriorityArbiter
from sphere_lite.json_parser import JSONPreprocessor
from sphere_lite.prioritizer import RequirementPrioritizer
from sphere_lite.semantic_corrector import SemanticPriorityCorrector
from sphere_lite.structurer import RequirementStructurer

ROOT_DIR = Path(__file__).resolve().parent
LOGO_PATH = ROOT_DIR / "assets" / "sphere_logo.png"

st.set_page_config(
    page_title="SPHERE",
    page_icon="🌍",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F0F7FF 0%, #F8FAFC 38%, #F0FDF4 100%);
        }
        .block-container, .stMainBlockContainer {
            padding-top: 3.5rem;
            padding-bottom: 2.5rem;
            max-width: 960px;
        }
        .accent-bar {
            height: 5px;
            width: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 45%, #059669 100%);
            margin-bottom: 1.1rem;
        }
        .upload-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 1.25rem 1.4rem 0.6rem 1.4rem;
            box-shadow: 0 6px 20px rgba(30, 58, 138, 0.06);
            margin-bottom: 0.75rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(135deg, #EFF6FF 0%, #ECFDF5 100%);
            border: 2px dashed #3B82F6;
            border-radius: 12px;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #059669;
            background: linear-gradient(135deg, #DBEAFE 0%, #D1FAE5 100%);
        }
        button[kind="primary"] {
            background: linear-gradient(135deg, #1E3A8A 0%, #059669 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 3px 10px rgba(30, 58, 138, 0.22) !important;
        }
        button[kind="primary"]:hover {
            filter: brightness(1.06);
        }
        button[kind="primary"]:disabled {
            background: #CBD5E1 !important;
            color: #64748B !important;
            box-shadow: none !important;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        }
        .kpi-blue { border-top: 4px solid #2563EB; background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 45%); }
        .kpi-red  { border-top: 4px solid #DC2626; background: linear-gradient(180deg, #FEF2F2 0%, #FFFFFF 45%); }
        .kpi-green { border-top: 4px solid #059669; background: linear-gradient(180deg, #ECFDF5 0%, #FFFFFF 45%); }
        .kpi-label { font-size: 0.75rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em; }
        .kpi-val-blue { font-size: 1.65rem; font-weight: 800; color: #1E3A8A; margin-top: 0.15rem; }
        .kpi-val-red  { font-size: 1.65rem; font-weight: 800; color: #B91C1C; margin-top: 0.15rem; }
        .kpi-val-green { font-size: 1.45rem; font-weight: 800; color: #047857; margin-top: 0.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_pipeline():
    return (
        JSONPreprocessor(),
        RequirementStructurer(),
        RequirementPrioritizer(),
        SemanticPriorityCorrector(),
        FinalPriorityArbiter(),
    )


def _extract_from_csv(raw_bytes: bytes) -> list[str]:
    df = pd.read_csv(io.BytesIO(raw_bytes))
    preferred = [
        "Requirement_Text",
        "requirement_text",
        "sentence",
        "text",
        "comment",
        "comments",
        "description",
        "body",
        "feedback",
        "message",
        "title",
    ]
    cols = [c for c in preferred if c in df.columns]
    if not cols:
        cols = [c for c in df.columns if df[c].dtype == object][:2]
    if not cols:
        cols = list(df.columns[:1])

    texts: list[str] = []
    for c in cols:
        texts.extend(df[c].dropna().astype(str).tolist())
    return texts


def _extract_from_prestructured_json(parsed: Any) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """If uploaded JSON already matches SPHERE requirement_groups schema, normalize cleanly."""
    if not isinstance(parsed, dict) or "requirement_groups" not in parsed:
        return None

    groups = parsed.get("requirement_groups", [])
    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    idx = 0
    for g in groups:
        gid = g.get("group_id", "")
        gprio = g.get("priority", "LOW")
        gsil = g.get("silhouette_score", 0.0)
        summary = g.get("summary", "")
        for r in g.get("requirements", []):
            idx += 1
            domain = r.get("requirement_type", "General Urban Planning")
            prio = r.get("priority", gprio)
            score = r.get("priority_score", 0)
            sent = r.get("sentence", "")
            rows.append(
                {
                    "ID": f"REQ-{idx:04d}",
                    "Group": gid,
                    "Domain": domain,
                    "Priority": prio,
                    "Score": score,
                    "Requirement": sent,
                }
            )
            records.append(
                {
                    "id": f"REQ-{idx:04d}",
                    "group_id": gid,
                    "domain": domain,
                    "priority": prio,
                    "priority_score": score,
                    "silhouette_score": gsil,
                    "summary": summary,
                    "sentence": sent,
                }
            )

    payload = {
        "metadata": {
            "engine": "SPHERE",
            "total_requirements": len(records),
        },
        "requirements": records,
    }
    return pd.DataFrame(rows), payload


def process_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, dict[str, Any]]:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    preprocessor, structurer, prioritizer, corrector, arbiter = get_pipeline()

    raw_texts: list[str] = []
    if name.endswith(".csv"):
        raw_texts = _extract_from_csv(raw_bytes)
    elif name.endswith(".json"):
        parsed = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
        pre = _extract_from_prestructured_json(parsed)
        if pre is not None:
            return pre

        flat = preprocessor.parse_to_text(parsed)
        if flat.strip():
            raw_texts = [flat]
        else:
            preferred_keys = {
                "sentence", "requirement_text", "text", "description", "summary",
                "comment", "body", "message", "feedback", "title", "content",
            }
            collected: list[str] = []

            def _walk(obj: Any) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and (k.lower() in preferred_keys or len(v.split()) >= 4):
                            collected.append(v)
                        else:
                            _walk(v)
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, str) and len(item.split()) >= 3:
                            collected.append(item)
                        else:
                            _walk(item)

            _walk(parsed)
            raw_texts = collected

    # Segment sentences cleanly in O(N) linear time across large datasets
    sentences: list[str] = []
    for item in raw_texts:
        cleaned = preprocessor._clean_text(str(item)[:2000])
        if not cleaned:
            continue
        if cleaned[-1] not in ".!?":
            cleaned += "."
        for s in re.split(r"(?<=[.!?])\s+", cleaned):
            s = s.strip()
            if len(s) > 3:
                sentences.append(s)

    if not sentences:
        return pd.DataFrame(), {"metadata": {"engine": "SPHERE", "total_requirements": 0}, "requirements": []}

    reqs: list[dict[str, Any]] = []
    struct_cache: dict[str, dict[str, Any]] = {}
    empty_grouped = {"STAKEHOLDER": [], "INFRASTRUCTURE": [], "METRIC": []}
    for sent in sentences:
        cached_s = struct_cache.get(sent)
        if cached_s is None:
            cached_s = structurer.structure({"sentence": sent, "grouped": empty_grouped})["structured"]
            struct_cache[sent] = cached_s
        reqs.append({"sentence": sent, "grouped": empty_grouped, "structured": cached_s})

    reqs = prioritizer.prioritize_all(reqs)

    # Deduplicate Tier 2 & Tier 3 triage evaluations by (sentence, priority, priority_score)
    triage_cache: dict[tuple[str, str, float], tuple[str, dict[str, Any], dict[str, Any]]] = {}
    for r in reqs:
        key = (r["sentence"], r["priority"], r["priority_score"])
        hit = triage_cache.get(key)
        if hit is not None:
            r["priority"], r["semantic_correction"], r["final_arbitration"] = hit
        else:
            corrector.correct(r)
            arbiter.arbitrate(r, None)
            triage_cache[key] = (r["priority"], r["semantic_correction"], r["final_arbitration"])

    rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for idx, r in enumerate(reqs, 1):
        domain = r.get("structured", {}).get("requirement_type", "General Urban Planning")
        prio = r.get("priority", "LOW")
        score = r.get("priority_score", 0)
        reasons = r.get("priority_reasons", [])
        rows.append(
            {
                "ID": f"REQ-{idx:04d}",
                "Domain": domain,
                "Priority": prio,
                "Score": score,
                "Requirement": r["sentence"],
            }
        )
        records.append(
            {
                "id": f"REQ-{idx:04d}",
                "domain": domain,
                "priority": prio,
                "priority_score": score,
                "priority_reasons": reasons,
                "structured": r.get("structured", {}),
                "sentence": r["sentence"],
            }
        )

    payload = {
        "metadata": {
            "engine": "SPHERE",
            "source_file": uploaded_file.name,
            "total_requirements": len(records),
        },
        "requirements": records,
    }
    return pd.DataFrame(rows), payload


def _build_grouped_view(
    df_res: pd.DataFrame, payload: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse identical requirement rows into unique rows with an exact Count column."""
    if df_res.empty:
        return df_res, payload

    group_cols = ["Domain", "Priority", "Score", "Requirement"]
    agg_spec: dict[str, tuple[str, str]] = {"ID": ("ID", "first")}
    if "Group" in df_res.columns:
        agg_spec["Group"] = ("Group", "first")
    agg_spec["Count"] = ("Requirement", "size")

    grouped_df = (
        df_res.groupby(group_cols, sort=False, as_index=False)
        .agg(**agg_spec)
        .sort_values(by=["Count", "Score"], ascending=[False, False], kind="mergesort")
        .reset_index(drop=True)
    )
    col_order = (
        ["ID"]
        + (["Group"] if "Group" in grouped_df.columns else [])
        + ["Count", "Domain", "Priority", "Score", "Requirement"]
    )
    grouped_df = grouped_df[col_order]

    first_rec: dict[tuple[str, str, Any, str], dict[str, Any]] = {}
    for rec in payload.get("requirements", []):
        k = (
            str(rec.get("domain", "")),
            str(rec.get("priority", "")),
            rec.get("priority_score", 0),
            str(rec.get("sentence", "")),
        )
        if k not in first_rec:
            first_rec[k] = rec

    grouped_records: list[dict[str, Any]] = []
    for row in grouped_df.itertuples(index=False):
        k = (str(row.Domain), str(row.Priority), row.Score, str(row.Requirement))
        base = dict(first_rec.get(k, {}))
        base["id"] = row.ID
        base["occurrences"] = int(row.Count)
        grouped_records.append(base)

    meta = dict(payload.get("metadata", {}))
    meta["total_requirements"] = len(df_res)
    meta["unique_requirements"] = len(grouped_records)
    return grouped_df, {"metadata": meta, "requirements": grouped_records}


def _style_priority(val: Any) -> str:
    colors = {
        "HIGH": "background-color: #FEE2E2; color: #991B1B; font-weight: 700;",
        "MEDIUM": "background-color: #FEF3C7; color: #92400E; font-weight: 600;",
        "LOW": "background-color: #E2E8F0; color: #334155;",
    }
    return colors.get(str(val), "")


def _style_domain(val: Any) -> str:
    colors = {
        "Environmental": "background-color: #DCFCE7; color: #166534; font-weight: 600;",
        "Sustainability": "background-color: #CCFBF1; color: #115E59; font-weight: 600;",
        "Public Health": "background-color: #FEF3C7; color: #92400E; font-weight: 600;",
        "Transportation & Mobility": "background-color: #EDE9FE; color: #5B21B6; font-weight: 600;",
        "General Urban Planning": "background-color: #DBEAFE; color: #1E40AF; font-weight: 600;",
    }
    return colors.get(str(val), "")


def render_upload_page() -> None:
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=270)
    else:
        st.title("SPHERE")

    st.markdown('<div class="upload-card"><h3 style="margin:0;color:#1E3A8A;">Upload Dataset</h3></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV or JSON file",
        type=["csv", "json"],
    )

    if st.button("Process Dataset", type="primary", width="stretch", disabled=uploaded_file is None):
        with st.spinner("Structuring data..."):
            df_res, payload = process_uploaded_file(uploaded_file)
            grouped_df, grouped_payload = _build_grouped_view(df_res, payload)
        st.session_state["structured_df"] = df_res
        st.session_state["structured_json"] = payload
        st.session_state["grouped_df"] = grouped_df
        st.session_state["grouped_json"] = grouped_payload
        st.session_state["file_name"] = uploaded_file.name
        st.session_state["page"] = "results"
        st.rerun()


def render_results_page() -> None:
    raw_df: pd.DataFrame = st.session_state.get("structured_df", pd.DataFrame())
    raw_payload: dict[str, Any] = st.session_state.get("structured_json", {})
    file_name: str = st.session_state.get("file_name", "dataset")

    if "grouped_df" not in st.session_state or "grouped_json" not in st.session_state:
        grouped_df, grouped_payload = _build_grouped_view(raw_df, raw_payload)
        st.session_state["grouped_df"] = grouped_df
        st.session_state["grouped_json"] = grouped_payload
    else:
        grouped_df = st.session_state["grouped_df"]
        grouped_payload = st.session_state["grouped_json"]

    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=210)
    st.markdown(f'<h3 style="margin-top:0.2rem;color:#0F172A;">Structured Data — <span style="color:#1E3A8A;">{file_name}</span></h3>', unsafe_allow_html=True)

    group_dups = st.toggle(
        "Group identical requirements (show occurrence count)",
        value=True,
        help="Combines repeated template sentences into one row with exact Count; uncheck to view every raw submission row.",
    )
    active_df = grouped_df if group_dups else raw_df
    active_payload = grouped_payload if group_dups else raw_payload

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("⬅ Upload New File", width="stretch"):
            st.session_state["page"] = "upload"
            st.rerun()
    with c2:
        json_str = (
            json.dumps(active_payload, indent=2, ensure_ascii=False)
            if len(active_df) <= 5000
            else json.dumps(active_payload, ensure_ascii=False)
        )
        st.download_button(
            "⬇ Download JSON",
            data=json_str.encode("utf-8"),
            file_name="sphere_structured_data.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )
    with c3:
        st.download_button(
            "⬇ Download CSV",
            data=active_df.to_csv(index=False).encode("utf-8") if not active_df.empty else b"",
            file_name="sphere_structured_data.csv",
            mime="text/csv",
            width="stretch",
            disabled=active_df.empty,
        )

    if raw_df.empty:
        st.warning("No text requirements found in the uploaded file.")
        return

    m1, m2, m3 = st.columns(3)
    total_raw = len(raw_df)
    total_unique = len(grouped_df)
    high_raw = int((raw_df["Priority"] == "HIGH").sum())
    top_dom = str(raw_df["Domain"].mode().iloc[0])

    total_label = f"{total_raw:,}" + (
        f' <span style="font-size:0.85rem;font-weight:500;color:#64748B;">({total_unique:,} unique)</span>'
        if group_dups and total_unique < total_raw
        else ""
    )

    m1.markdown(
        f'<div class="kpi-card kpi-blue"><div class="kpi-label">Total Requirements</div>'
        f'<div class="kpi-val-blue">{total_label}</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="kpi-card kpi-red"><div class="kpi-label">HIGH Priority</div>'
        f'<div class="kpi-val-red">{high_raw:,}</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="kpi-card kpi-green"><div class="kpi-label">Top Domain</div>'
        f'<div class="kpi-val-green">{top_dom}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    f1, f2 = st.columns(2)
    with f1:
        doms = ["All"] + sorted(active_df["Domain"].unique().tolist())
        sel_dom = st.selectbox("Domain", doms)
    with f2:
        prios = ["All", "HIGH", "MEDIUM", "LOW"]
        sel_prio = st.selectbox("Priority", prios)

    view_df = active_df.copy()
    if sel_dom != "All":
        view_df = view_df[view_df["Domain"] == sel_dom]
    if sel_prio != "All":
        view_df = view_df[view_df["Priority"] == sel_prio]

    col_cfg = (
        {"Count": st.column_config.NumberColumn("Count", format="%d×")}
        if group_dups and "Count" in view_df.columns
        else None
    )

    if len(view_df) <= 5000:
        styled = view_df.style.map(_style_priority, subset=["Priority"]).map(_style_domain, subset=["Domain"])
        st.dataframe(styled, width="stretch", hide_index=True, column_config=col_cfg)
    else:
        st.dataframe(view_df, width="stretch", hide_index=True, column_config=col_cfg)

    with st.expander("JSON Preview"):
        preview_payload = {
            "metadata": active_payload.get("metadata", {}),
            "requirements": active_payload.get("requirements", [])[:25],
        }
        st.json(preview_payload)


def main() -> None:
    if "page" not in st.session_state:
        st.session_state["page"] = "upload"

    if st.session_state["page"] == "upload":
        render_upload_page()
    else:
        render_results_page()


if __name__ == "__main__":
    main()
