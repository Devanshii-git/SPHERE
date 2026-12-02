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
        .block-container, .stMainBlockContainer {
            padding-top: 3.5rem;
            padding-bottom: 2.5rem;
            max-width: 960px;
        }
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

    # Segment sentences cleanly (cap raw records cleanly for interactive responsiveness)
    sentences: list[str] = []
    for item in raw_texts[:1500]:
        cleaned = preprocessor._clean_text(str(item))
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
    for sent in sentences:
        req = {
            "sentence": sent,
            "grouped": {"STAKEHOLDER": [], "INFRASTRUCTURE": [], "METRIC": []},
        }
        reqs.append(structurer.structure(req))

    reqs = prioritizer.prioritize_all(reqs)
    reqs = corrector.correct_all(reqs)
    reqs = arbiter.arbitrate_all(reqs)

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


def render_upload_page() -> None:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=260)
    else:
        st.title("SPHERE")

    st.subheader("Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV or JSON file",
        type=["csv", "json"],
    )

    if st.button("Process Dataset", type="primary", width="stretch", disabled=uploaded_file is None):
        with st.spinner("Structuring data..."):
            df_res, payload = process_uploaded_file(uploaded_file)
        st.session_state["structured_df"] = df_res
        st.session_state["structured_json"] = payload
        st.session_state["file_name"] = uploaded_file.name
        st.session_state["page"] = "results"
        st.rerun()


def render_results_page() -> None:
    df_res: pd.DataFrame = st.session_state.get("structured_df", pd.DataFrame())
    payload: dict[str, Any] = st.session_state.get("structured_json", {})
    file_name: str = st.session_state.get("file_name", "dataset")

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=200)
    st.subheader(f"Structured Data — {file_name}")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("⬅ Upload New File", width="stretch"):
            st.session_state["page"] = "upload"
            st.rerun()
    with c2:
        st.download_button(
            "⬇ Download JSON",
            data=json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="sphere_structured_data.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )
    with c3:
        st.download_button(
            "⬇ Download CSV",
            data=df_res.to_csv(index=False).encode("utf-8") if not df_res.empty else b"",
            file_name="sphere_structured_data.csv",
            mime="text/csv",
            width="stretch",
            disabled=df_res.empty,
        )

    if df_res.empty:
        st.warning("No text requirements found in the uploaded file.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Requirements", f"{len(df_res):,}")
    m2.metric("HIGH Priority", f"{int((df_res['Priority'] == 'HIGH').sum()):,}")
    m3.metric("Top Domain", str(df_res["Domain"].mode().iloc[0]))

    f1, f2 = st.columns(2)
    with f1:
        doms = ["All"] + sorted(df_res["Domain"].unique().tolist())
        sel_dom = st.selectbox("Domain", doms)
    with f2:
        prios = ["All", "HIGH", "MEDIUM", "LOW"]
        sel_prio = st.selectbox("Priority", prios)

    view_df = df_res.copy()
    if sel_dom != "All":
        view_df = view_df[view_df["Domain"] == sel_dom]
    if sel_prio != "All":
        view_df = view_df[view_df["Priority"] == sel_prio]

    st.dataframe(view_df, width="stretch", hide_index=True)

    with st.expander("JSON Preview"):
        preview_payload = {
            "metadata": payload.get("metadata", {}),
            "requirements": payload.get("requirements", [])[:25],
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
