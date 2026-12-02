"""
SPHERE: Stakeholder Prioritization and Holistic Environmental Requirements Engine
Upload-First Streamlit Workflow -> Structured Civil Requirements Dashboard
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from pypdf import PdfReader

from sphere_lite.final_arbiter import FinalPriorityArbiter
from sphere_lite.json_parser import JSONPreprocessor
from sphere_lite.prioritizer import RequirementPrioritizer
from sphere_lite.semantic_corrector import SemanticPriorityCorrector
from sphere_lite.structurer import RequirementStructurer

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "sphere_logo.png"
COMPRESSED_DATA_PATH = ROOT_DIR / "data" / "sphere_clusters.json.gz"
RAW_MOCKDATA_PATH = ROOT_DIR / "SPHERE_Codebase" / "Frontend" / "src" / "utils" / "mockData.json"
MODEL_DIR = ROOT_DIR / "SPHERE_Codebase" / "Model"
CLS_WEIGHTS_DIR = MODEL_DIR / "requirement_classifier" / "saved_model"
NER_WEIGHTS_DIR = MODEL_DIR / "ner_model" / "output" / "model-best"

DOMAIN_COLORS = {
    "General Urban Planning": "#3B82F6",
    "Environmental": "#10B981",
    "Public Health": "#F59E0B",
    "Transportation & Mobility": "#8B5CF6",
    "Sustainability": "#059669",
}

SAMPLE_CONSULTATIONS = {
    "Drinking Water Directive Safety Hazard": (
        "The sustainable protection of source waters is essential for the supply of safe, "
        "clean drinking water that complies with the requirements set by the Drinking Water "
        "Directive (DWD), now and for future generations. Local water treatment facilities must "
        "be modernized immediately to eliminate pollutant contamination before winter."
    ),
    "Rail Freight Noise & Transit Target": (
        "Together with good maintenance of railway tracks, the rolling noise of freight wagons "
        "must be reduced by up to 10 dB(A) in passing traffic near residential corridors. "
        "Public transit authorities should accelerate clean rail upgrades by 2030."
    ),
    "Clean Hydrogen Energy Network": (
        "Transmission system operators support the European Clean Hydrogen partnership and require "
        "clear pipeline safety metrics and predictable funding schedules for zero-carbon grid "
        "modernization across municipal districts."
    ),
    "Routine Descriptive / Cosmetic Comment": (
        "Our regional transport association represents over 170 member operators across the country. "
        "Authorities could consider painting park benches green along minor walkways."
    ),
}

st.set_page_config(
    page_title="SPHERE | Civil Requirements Engine",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; }
        .hero-box {
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 55%, #ECFDF5 100%);
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.2rem;
        }
        .hero-title { font-size: 2.1rem; font-weight: 800; color: #0F172A; margin-bottom: 0.35rem; }
        .hero-sub { font-size: 1.02rem; color: #475569; margin-bottom: 0; }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label { font-size: 0.78rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
        .kpi-value { font-size: 1.55rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0; }
        .kpi-sub { font-size: 0.78rem; color: #475569; }
        .badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .badge-high { background: #FEE2E2; color: #991B1B; }
        .badge-medium { background: #FEF3C7; color: #92400E; }
        .badge-low { background: #E2E8F0; color: #334155; }
        .badge-domain { background: #DBEAFE; color: #1E40AF; }
    </style>
    """,
    unsafe_allow_html=True,
)


def local_neural_available() -> tuple[bool, bool]:
    return (
        CLS_WEIGHTS_DIR.exists() and (CLS_WEIGHTS_DIR / "model.safetensors").exists(),
        NER_WEIGHTS_DIR.exists(),
    )


@st.cache_data(show_spinner="Loading SPHERE EU consultation dataset (10,691 clusters)...")
def load_corpus() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load precomputed 10,691-cluster / 33,613-requirement corpus."""
    if COMPRESSED_DATA_PATH.exists():
        with gzip.open(COMPRESSED_DATA_PATH, "rt", encoding="utf-8") as f:
            payload = json.load(f)
    elif RAW_MOCKDATA_PATH.exists():
        with open(RAW_MOCKDATA_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        raise FileNotFoundError(
            "Neither data/sphere_clusters.json.gz nor mockData.json was found."
        )

    groups = payload.get("requirement_groups", [])
    cluster_rows: list[dict[str, Any]] = []
    req_rows: list[dict[str, Any]] = []

    for g in groups:
        gid = g.get("group_id", "")
        gname = g.get("group_name", "")
        gprio = g.get("priority", "LOW")
        gsil = float(g.get("silhouette_score", 0.0) or 0.0)
        summary = g.get("summary", "")
        reqs = g.get("requirements", [])

        domains_in_group = [r.get("requirement_type", "General Urban Planning") for r in reqs]
        primary_domain = (
            max(set(domains_in_group), key=domains_in_group.count)
            if domains_in_group
            else "General Urban Planning"
        )
        max_conf = max((float(r.get("confidence", 0.0) or 0.0) for r in reqs), default=0.0)

        cluster_rows.append(
            {
                "group_id": gid,
                "group_name": gname,
                "priority": gprio,
                "primary_domain": primary_domain,
                "size": len(reqs),
                "silhouette_score": round(gsil, 3),
                "max_confidence": round(max_conf, 4),
                "summary": summary,
                "cluster_kind": "Multi-Member" if len(reqs) > 1 else "Singleton",
                "raw_requirements": reqs,
            }
        )

        for r in reqs:
            req_rows.append(
                {
                    "group_id": gid,
                    "sentence": r.get("sentence", ""),
                    "priority": r.get("priority", "LOW"),
                    "priority_score": float(r.get("priority_score", 0.0) or 0.0),
                    "requirement_type": r.get("requirement_type", "General Urban Planning"),
                    "confidence": float(r.get("confidence", 0.0) or 0.0),
                    "priority_reasons": "; ".join(r.get("priority_reasons", [])),
                }
            )

    return payload.get("metadata", {}), pd.DataFrame(cluster_rows), pd.DataFrame(req_rows)


@st.cache_resource(show_spinner=False)
def get_rule_pipeline():
    return (
        JSONPreprocessor(),
        RequirementStructurer(),
        RequirementPrioritizer(),
        SemanticPriorityCorrector(),
        FinalPriorityArbiter(),
    )


@st.cache_resource(show_spinner="Loading local DistilBERT & spaCy NER models...")
def load_local_neural_models():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from ner_model.inference_ner import NERExtractor
    from requirement_classifier.inference import RequirementClassifier

    return (
        RequirementClassifier(model_dir=str(CLS_WEIGHTS_DIR)),
        NERExtractor(model_dir=str(NER_WEIGHTS_DIR)),
    )


def extract_text_from_upload(uploaded_file) -> tuple[str, str]:
    """Extract normalized text from uploaded .csv, .pdf, .txt, or .json files."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore"), "TXT document"

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        joined = "\n".join(t for t in pages_text if t)
        return joined, f"PDF ({len(reader.pages)} page(s))"

    if name.endswith(".csv"):
        df_up = pd.read_csv(io.BytesIO(raw_bytes))
        preferred_cols = [
            "Requirement_Text",
            "requirement_text",
            "text",
            "sentence",
            "comment",
            "comments",
            "description",
            "body",
            "feedback",
            "message",
            "title",
        ]
        chosen = [c for c in preferred_cols if c in df_up.columns]
        if not chosen:
            chosen = [c for c in df_up.columns if df_up[c].dtype == object][:2]
        if not chosen:
            chosen = list(df_up.columns[:1])
        texts: list[str] = []
        for c in chosen:
            texts.extend(df_up[c].dropna().astype(str).tolist())
        return "\n".join(texts[:500]), f"CSV ({len(df_up):,} rows, cols: {', '.join(chosen)})"

    if name.endswith(".json"):
        preprocessor = JSONPreprocessor()
        parsed = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
        text_out = preprocessor.parse_to_text(parsed)
        if not text_out.strip():
            collected: list[str] = []
            preferred_json_keys = {
                "sentence", "requirement_text", "text", "description", "summary",
                "comment", "body", "message", "feedback", "title", "content",
            }

            def _walk(obj: Any) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and (k.lower() in preferred_json_keys or len(v.split()) >= 4):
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
            text_out = " ".join(
                t if t.rstrip().endswith((".", "!", "?")) else t.rstrip() + "."
                for t in (preprocessor._clean_text(c) for c in collected)
                if t
            )
        return text_out, "JSON payload"

    return raw_bytes.decode("utf-8", errors="ignore"), "Text"


def analyze_custom_text(
    raw_text: str,
    source_name: str = "Direct Text Input",
    conf_threshold: float = 0.50,
    use_local_neural: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run SPHERE sentence splitting, structuring, and 3-tier prioritization."""
    preprocessor, structurer, prioritizer, corrector, arbiter = get_rule_pipeline()

    cleaned = preprocessor._clean_text(raw_text.strip())
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 3]
    if not sentences:
        return pd.DataFrame(), {"metadata": {"source": source_name, "total_requirements": 0}, "requirements": []}

    cls_labels = ["Rule-Mode"] * len(sentences)
    cls_scores: list[float | None] = [None] * len(sentences)
    grouped_entities: list[dict[str, list[str]]] = [
        {"STAKEHOLDER": [], "INFRASTRUCTURE": [], "METRIC": []} for _ in sentences
    ]

    if use_local_neural:
        cls_model, ner_model = load_local_neural_models()
        preds = cls_model.predict_batch(sentences)
        cls_scores = [float(p.get("confidence", p.get("probability", 0.0))) for p in preds]
        cls_labels = [
            "Requirement" if sc >= conf_threshold else "Not Requirement"
            for sc in cls_scores
        ]
        for idx, sent in enumerate(sentences):
            if cls_labels[idx] == "Requirement":
                ner_res = ner_model.extract(sent)
                grouped_entities[idx] = ner_res.get(
                    "grouped", {"STAKEHOLDER": [], "INFRASTRUCTURE": [], "METRIC": []}
                )

    reqs: list[dict[str, Any]] = []
    for idx, sent in enumerate(sentences):
        req = {
            "sentence": sent,
            "grouped": grouped_entities[idx],
            "screening_label": cls_labels[idx],
            "screening_confidence": cls_scores[idx],
        }
        req = structurer.structure(req)
        reqs.append(req)

    reqs = prioritizer.prioritize_all(reqs)
    reqs = corrector.correct_all(reqs)
    reqs = arbiter.arbitrate_all(reqs)

    rows = []
    structured_records = []
    for idx, r in enumerate(reqs, 1):
        tier1 = "; ".join(r.get("priority_reasons", []))
        tier2 = "; ".join(r.get("semantic_correction", {}).get("reason", []))
        tier3 = "; ".join(r.get("final_arbitration", {}).get("reason", []))
        ents = r.get("grouped", {})
        ent_summary = ", ".join(f"{k}: {v}" for k, v in ents.items() if v) or "—"
        domain_val = r.get("structured", {}).get("requirement_type", "General Urban Planning")
        rows.append(
            {
                "#": idx,
                "ID": f"REQ-{idx:03d}",
                "Sentence": r["sentence"],
                "Screening": (
                    f"{r['screening_label']} ({r['screening_confidence']:.2%})"
                    if r["screening_confidence"] is not None
                    else "Bypassed (Rule Triage)"
                ),
                "Civil Domain": domain_val,
                "Final Priority": r.get("priority", "LOW"),
                "Score": r.get("priority_score", 0),
                "Extracted Entities": ent_summary,
                "Triggered Signals": tier1,
                "Audit Rationale": f"Tier 1: {tier1} | Tier 2: {tier2} | Tier 3: {tier3}",
            }
        )
        structured_records.append(
            {
                "id": f"REQ-{idx:03d}",
                "sentence": r["sentence"],
                "screening": {
                    "label": r.get("screening_label"),
                    "confidence": r.get("screening_confidence"),
                },
                "domain": domain_val,
                "structured": r.get("structured", {}),
                "entities": ents,
                "priority": r.get("priority", "LOW"),
                "priority_score": r.get("priority_score", 0),
                "priority_reasons": r.get("priority_reasons", []),
                "semantic_correction": r.get("semantic_correction", {}),
                "final_arbitration": r.get("final_arbitration", {}),
            }
        )

    prio_counts = {
        tier: sum(1 for rec in structured_records if rec["priority"] == tier)
        for tier in ("HIGH", "MEDIUM", "LOW")
    }
    json_payload = {
        "metadata": {
            "engine": "SPHERE",
            "source": source_name,
            "mode": "Full Local Neural + 3-Tier Cascade" if use_local_neural else "Lightweight 3-Tier Rule Cascade",
            "total_requirements": len(structured_records),
            "priority_distribution": prio_counts,
        },
        "requirements": structured_records,
    }
    return pd.DataFrame(rows), json_payload


def badge_html(label: str, kind: str) -> str:
    cls = {
        "HIGH": "badge-high",
        "MEDIUM": "badge-medium",
        "LOW": "badge-low",
    }.get(kind, "badge-domain")
    return f'<span class="badge {cls}">{label}</span>'


def render_upload_page(has_cls: bool, has_ner: bool) -> None:
    """Page 1: Upload-first intake flow matching the React app's Home -> Upload design."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">AI Requirements Engineering for Civil Infrastructure</div>
            <p class="hero-sub">
                Upload civil consultation documents (<code>.csv</code>, <code>.pdf</code>, <code>.txt</code>, <code>.json</code>),
                paste stakeholder feedback, or open the pre-processed 10,000-submission EU consultation corpus.
                SPHERE extracts, structures, prioritizes, and exports results in structured JSON and CSV.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, col_pre = st.columns([1.35, 1.0], gap="large")

    with col_up:
        st.subheader("1. Upload Consultation Dataset")
        uploaded_file = st.file_uploader(
            "Select a .csv, .pdf, .txt, or .json consultation file",
            type=["csv", "pdf", "txt", "json"],
            help="CSV tables auto-detect Requirement_Text/text/comment columns; PDFs extract full text; JSON runs JSONPreprocessor.",
        )

        preset_choice = st.selectbox(
            "Or choose a sample civil consultation text if no file is uploaded",
            list(SAMPLE_CONSULTATIONS.keys()),
        )
        default_text = ""
        src_label = "Custom Text"
        if uploaded_file is not None:
            default_text, src_info = extract_text_from_upload(uploaded_file)
            src_label = f"{uploaded_file.name} ({src_info})"
            st.success(f"Loaded `{uploaded_file.name}` ({src_info})")
        else:
            default_text = SAMPLE_CONSULTATIONS[preset_choice]
            src_label = f"Sample: {preset_choice}"

        text_to_process = st.text_area(
            "Preview / Edit Text to Process",
            value=default_text,
            height=145,
        )

        o1, o2 = st.columns(2)
        with o1:
            use_neural = st.checkbox(
                "Enable Local DistilBERT + Civil NER",
                value=False,
                disabled=not (has_cls and has_ner),
                help="Available automatically on workstations/servers with saved model weights.",
            )
        with o2:
            tau = st.slider("Screening Threshold (τ)", 0.1, 0.9, 0.50, 0.05)

        if st.button("🚀 Process & View Structured Requirements", type="primary", use_container_width=True):
            if not text_to_process.strip():
                st.warning("Please upload a non-empty file or enter consultation text.")
            else:
                prog = st.progress(0, text="Ingesting & normalizing text...")
                time.sleep(0.15)
                prog.progress(45, text="Structuring into 5 civil domains...")
                res_df, payload = analyze_custom_text(
                    text_to_process,
                    source_name=src_label,
                    conf_threshold=tau,
                    use_local_neural=use_neural,
                )
                prog.progress(100, text="Priority arbitration complete.")
                st.session_state["active_mode"] = "uploaded"
                st.session_state["uploaded_df"] = res_df
                st.session_state["uploaded_json"] = payload
                st.session_state["uploaded_source"] = src_label
                st.session_state["_pending_page"] = "results"
                st.rerun()

    with col_pre:
        st.subheader("2. Explore Pre-Processed Corpus")
        st.markdown(
            """
            Open the full **SPHERE EU Consultation Benchmark** compiled from
            **10,000** submissions across **283** European Union initiatives:
            - **54,026** segmented candidate sentences
            - **33,613** retained actionable requirements (`92.46%` DistilBERT recall)
            - **10,691** semantic clusters (`2,098` multi-member + `8,593` singletons)
            - **5** civil infrastructure domains & **3-tier** safety triage
            - Full **Structured JSON** and **CSV** download built in
            """
        )
        if st.button("📊 Open Structured Benchmark Corpus (10,691 Clusters)", use_container_width=True):
            st.session_state["active_mode"] = "corpus"
            st.session_state["_pending_page"] = "results"
            st.rerun()

        st.divider()
        st.caption(
            "Pipeline Metrics: DistilBERT ROC AUC `0.8213` | Civil NER Test Micro F1 `95.24%` | "
            "Peak RTX 3050 VRAM `762.6 MB`."
        )


def render_uploaded_results() -> None:
    """Page 2A: Structured dashboard & JSON/CSV export for user-uploaded datasets."""
    res_df: pd.DataFrame = st.session_state.get("uploaded_df", pd.DataFrame())
    payload: dict[str, Any] = st.session_state.get("uploaded_json", {})
    src_label: str = st.session_state.get("uploaded_source", "Uploaded Dataset")

    top_l, top_r1, top_r2, top_r3 = st.columns([2.2, 1.0, 1.3, 1.1])
    with top_l:
        st.title("Structured Requirements Output")
        st.caption(f"Source: **{src_label}** · Mode: `{payload.get('metadata', {}).get('mode', '')}`")
    with top_r1:
        if st.button("⬅ New Upload", use_container_width=True):
            st.session_state["_pending_page"] = "upload"
            st.rerun()
    with top_r2:
        st.download_button(
            "⬇ Download Structured JSON",
            data=json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="sphere_analyzed_requirements.json",
            mime="application/json",
            type="primary",
            use_container_width=True,
        )
    with top_r3:
        st.download_button(
            "⬇ Download CSV",
            data=res_df.to_csv(index=False).encode("utf-8"),
            file_name="sphere_analyzed_requirements.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if res_df.empty:
        st.warning("No sentences were extracted from the submitted input.")
        return

    k1, k2, k3, k4 = st.columns(4)
    high_cnt = int((res_df["Final Priority"] == "HIGH").sum())
    med_cnt = int((res_df["Final Priority"] == "MEDIUM").sum())
    env_cnt = int((res_df["Civil Domain"] == "Environmental").sum())
    for col, lbl, val, sub in [
        (k1, "Extracted Requirements", str(len(res_df)), "Segmented & structured"),
        (k2, "HIGH Priority", str(high_cnt), f"{med_cnt} MEDIUM priority"),
        (k3, "Environmental Domain", str(env_cnt), "Rule + keyword mapped"),
        (k4, "Top Civil Domain", res_df["Civil Domain"].mode().iloc[0], "Most frequent sector"),
    ]:
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
            f'<div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    f_col1, f_col2, f_col3 = st.columns([1.4, 1.0, 1.0])
    with f_col1:
        kw = st.text_input("Filter structured items by keyword", placeholder="Search text or signal...").strip().lower()
    with f_col2:
        doms = sorted(res_df["Civil Domain"].unique().tolist())
        sel_dom = st.multiselect("Filter Civil Domain", doms, default=doms)
    with f_col3:
        sel_prio = st.multiselect("Filter Priority", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])

    view_df = res_df[res_df["Civil Domain"].isin(sel_dom) & res_df["Final Priority"].isin(sel_prio)].copy()
    if kw:
        view_df = view_df[
            view_df["Sentence"].str.lower().str.contains(kw, na=False)
            | view_df["Audit Rationale"].str.lower().str.contains(kw, na=False)
        ]

    tab_cards, tab_table, tab_json = st.tabs(["🗂️ Structured Cards", "📋 Structured Table", "{ } JSON Output"])

    with tab_cards:
        prio_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        view_df["_rank"] = view_df["Final Priority"].map(prio_rank).fillna(3)
        sorted_df = view_df.sort_values(by=["_rank", "Score"], ascending=[True, False])
        max_cards = 100
        if len(sorted_df) > max_cards:
            st.caption(f"Showing top {max_cards} cards of {len(sorted_df):,} extracted requirements (all {len(sorted_df):,} are included in Table, JSON, and CSV exports).")
        for _, r in sorted_df.head(max_cards).iterrows():
            with st.container(border=True):
                st.markdown(
                    badge_html(r["Final Priority"], r["Final Priority"])
                    + badge_html(r["Civil Domain"], "DOM")
                    + f" **`{r['ID']}`** · **Score:** `{r['Score']}` · **Screening:** `{r['Screening']}`",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{r['Sentence']}**")
                if r["Extracted Entities"] != "—":
                    st.caption(f"Entities: {r['Extracted Entities']}")
                st.caption(f"Audit Trail: {r['Audit Rationale']}")

    with tab_table:
        st.dataframe(view_df.drop(columns=["_rank"], errors="ignore"), use_container_width=True, hide_index=True)

    with tab_json:
        st.json(payload)


def render_corpus_results(df_clusters: pd.DataFrame, df_reqs: pd.DataFrame) -> None:
    """Page 2B: Structured explorer & benchmarks over the 10,691-cluster EU consultation dataset."""
    h1, h2 = st.columns([3.5, 1.1])
    with h1:
        st.title("SPHERE Structured Requirements Dashboard")
        st.caption("10,000 EU Consultation Submissions · 33,613 Actionable Requirements · 10,691 Semantic Clusters")
    with h2:
        if st.button("⬅ Upload New Dataset", use_container_width=True):
            st.session_state["_pending_page"] = "upload"
            st.rerun()

    tab_exp, tab_ov, tab_arch = st.tabs(
        [
            "🔍 Cluster Explorer (10,691)",
            "📊 Overview & Benchmarks",
            "🏗️ Pipeline & Hardware Specs",
        ]
    )

    with tab_exp:
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0])
        with f1:
            q = st.text_input(
                "Keyword or Cluster ID (e.g., REQ-528, Drinking Water, 10 dB)",
                value="",
                placeholder="Search summaries or requirement text...",
            ).strip()
        with f2:
            sel_prio = st.multiselect("Priority Tier", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
        with f3:
            all_domains = sorted(df_clusters["primary_domain"].unique().tolist())
            sel_dom = st.multiselect("Primary Civil Domain", all_domains, default=all_domains)
        with f4:
            sel_kind = st.selectbox("Cluster Structure", ["All", "Multi-Member", "Singleton"])

        min_sil = st.slider("Minimum Silhouette Score", 0.0, 0.55, 0.0, step=0.05)

        mask = (
            df_clusters["priority"].isin(sel_prio)
            & df_clusters["primary_domain"].isin(sel_dom)
            & (df_clusters["silhouette_score"] >= min_sil)
        )
        if sel_kind != "All":
            mask &= df_clusters["cluster_kind"] == sel_kind
        if q:
            ql = q.lower()
            text_match = (
                df_clusters["group_id"].str.lower().str.contains(ql, na=False)
                | df_clusters["summary"].str.lower().str.contains(ql, na=False)
                | df_clusters["raw_requirements"].apply(
                    lambda rs: any(ql in r.get("sentence", "").lower() for r in rs)
                )
            )
            mask &= text_match

        filtered = df_clusters[mask].copy()
        prio_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        filtered["_rank"] = filtered["priority"].map(prio_rank).fillna(3)
        filtered = filtered.sort_values(by=["_rank", "size", "silhouette_score"], ascending=[True, False, False])

        m1, m2, m3, m4 = st.columns([1.3, 1.3, 1.7, 1.7])
        m1.metric("Matching Clusters", f"{len(filtered):,}")
        m2.metric("Matching Requirements", f"{int(filtered['size'].sum()):,}")
        export_cols = ["group_id", "priority", "primary_domain", "size", "silhouette_score", "max_confidence", "summary"]
        filtered_json_payload = {
            "metadata": {
                "exported_clusters": len(filtered),
                "exported_requirements": int(filtered["size"].sum()),
                "filters": {"priorities": sel_prio, "domains": sel_dom, "cluster_kind": sel_kind, "query": q},
            },
            "requirement_groups": [
                {
                    "group_id": row["group_id"],
                    "group_name": row["group_name"],
                    "priority": row["priority"],
                    "primary_domain": row["primary_domain"],
                    "silhouette_score": row["silhouette_score"],
                    "summary": row["summary"],
                    "requirements": row["raw_requirements"],
                }
                for _, row in filtered.iterrows()
            ],
        }
        m3.download_button(
            "⬇ Download Structured JSON",
            data=json.dumps(filtered_json_payload, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="sphere_filtered_clusters.json",
            mime="application/json",
            type="primary",
            use_container_width=True,
        )
        m4.download_button(
            "⬇ Download Filtered CSV",
            data=filtered[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="sphere_filtered_clusters.csv",
            mime="text/csv",
            use_container_width=True,
        )

        show_n = min(100, len(filtered))
        if show_n == 0:
            st.warning("No clusters match the selected filters.")
        else:
            st.caption(f"Showing top {show_n} prioritized clusters (of {len(filtered):,} matching):")
            for _, row in filtered.head(show_n).iterrows():
                hdr = (
                    f"[{row['priority']}] {row['group_id']} · {row['primary_domain']} · "
                    f"{row['size']} req(s) · Sil {row['silhouette_score']:.3f}"
                )
                with st.expander(hdr, expanded=(row["group_id"] in {"REQ-528", "REQ-394"} and not q)):
                    st.markdown(
                        badge_html(row["priority"], row["priority"])
                        + badge_html(row["primary_domain"], "DOM")
                        + f" **Max Screening Confidence:** `{row['max_confidence']:.2%}` | "
                        f"**Silhouette:** `{row['silhouette_score']:.3f}`",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**Cluster Summary:** {row['summary'] or 'Single short requirement.'}")
                    req_table = [
                        {
                            "Sentence": r.get("sentence", ""),
                            "Priority": r.get("priority", ""),
                            "Score": r.get("priority_score", 0),
                            "Confidence": round(float(r.get("confidence", 0.0) or 0.0), 4),
                            "Triggered Signals": "; ".join(r.get("priority_reasons", [])),
                        }
                        for r in row["raw_requirements"]
                    ]
                    st.dataframe(pd.DataFrame(req_table), use_container_width=True, hide_index=True)

    with tab_ov:
        k1, k2, k3, k4, k5 = st.columns(5)
        for col, lbl, val, sub in [
            (k1, "Raw Submissions", "10,000", "283 EU Initiatives (54,026 sents)"),
            (k2, "Retained Requirements", f"{len(df_reqs):,}", "62.22% DistilBERT retention"),
            (k3, "Thematic Clusters", f"{len(df_clusters):,}", "2,098 multi · 8,593 singleton"),
            (k4, "DistilBERT Recall / AUC", "92.46%", "F1 84.79% · ROC AUC 0.8213"),
            (k5, "Civil NER Test F1", "95.24%", "Stakeholder 100% · Metric 91.89%"),
        ]:
            col.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                f'<div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Civil Domain Breakdown (N = 33,613)")
            dom_df = df_reqs["requirement_type"].value_counts().rename_axis("Domain").reset_index(name="Count")
            dom_df["Share (%)"] = (dom_df["Count"] / len(df_reqs) * 100).round(2)
            chart_dom = (
                alt.Chart(dom_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Count:Q", title="Requirements Count"),
                    y=alt.Y("Domain:N", sort="-x", title=None),
                    color=alt.Color("Domain:N", scale=alt.Scale(domain=list(DOMAIN_COLORS.keys()), range=list(DOMAIN_COLORS.values())), legend=None),
                    tooltip=["Domain", "Count", "Share (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_dom, use_container_width=True)

        with c_right:
            st.subheader("Priority Stratification: Requirements vs. Clusters")
            req_p = df_reqs["priority"].value_counts(normalize=True).mul(100).round(2)
            cls_p = df_clusters["priority"].value_counts(normalize=True).mul(100).round(2)
            prio_df = pd.DataFrame(
                [
                    {"Priority Tier": tier, "Unit": "Requirements (33,613)", "Share (%)": float(req_p.get(tier, 0.0))}
                    for tier in ["HIGH", "MEDIUM", "LOW"]
                ]
                + [
                    {"Priority Tier": tier, "Unit": "Clusters (10,691)", "Share (%)": float(cls_p.get(tier, 0.0))}
                    for tier in ["HIGH", "MEDIUM", "LOW"]
                ]
            )
            chart_prio = (
                alt.Chart(prio_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Priority Tier:N", sort=["HIGH", "MEDIUM", "LOW"], title=None),
                    y=alt.Y("Share (%):Q", title="Share of Total (%)"),
                    color=alt.Color("Unit:N", scale=alt.Scale(range=["#64748B", "#DC2626"]), legend=alt.Legend(orient="bottom", title=None)),
                    xOffset="Unit:N",
                    tooltip=["Priority Tier", "Unit", "Share (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_prio, use_container_width=True)

    with tab_arch:
        st.subheader("Eight-Phase Pipeline & GPU Hardware Profile (NVIDIA RTX 3050 4,096 MB)")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Stage": "DistilBERT Screening (batch 64)", "Peak Allocated": "532.7 MB", "CUDA Reserved": "652.0 MB", "Speed": "258.1 sents/s"},
                    {"Stage": "Civil Transformer NER (batch 32)", "Peak Allocated": "466.0 MB", "CUDA Reserved": "522.0 MB", "Speed": "13.2 sents/s"},
                    {"Stage": "SBERT all-MiniLM-L6-v2 (batch 32)", "Peak Allocated": "536.1 MB", "CUDA Reserved": "586.0 MB", "Speed": "694.9 sents/s"},
                    {"Stage": "T5-Small Summarizer (sequential)", "Peak Allocated": "762.6 MB", "CUDA Reserved": "812.0 MB", "Speed": "1.6 clust/s"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def _on_nav_change() -> None:
    choice = st.session_state.get("workflow_nav", "1. Upload Dataset")
    st.session_state["page"] = "upload" if choice.startswith("1.") else "results"


def main() -> None:
    if "page" not in st.session_state:
        st.session_state["page"] = "upload"
    if "active_mode" not in st.session_state:
        st.session_state["active_mode"] = "corpus"

    # Apply any button-triggered page switch cleanly BEFORE sidebar st.radio instantiation
    pending = st.session_state.pop("_pending_page", None)
    if pending in ("upload", "results"):
        st.session_state["page"] = pending
        st.session_state["workflow_nav"] = (
            "1. Upload Dataset"
            if pending == "upload"
            else "2. Structured Output & Explorer"
        )
    elif "workflow_nav" not in st.session_state:
        st.session_state["workflow_nav"] = (
            "1. Upload Dataset"
            if st.session_state["page"] == "upload"
            else "2. Structured Output & Explorer"
        )

    has_cls, has_ner = local_neural_available()

    try:
        _, df_clusters, df_reqs = load_corpus()
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.title("🌍 SPHERE")
        st.caption("Civic Infrastructure Requirements Engineering")
        st.divider()

        nav_options = ["1. Upload Dataset", "2. Structured Output & Explorer"]
        st.radio("Workflow Step", nav_options, key="workflow_nav", on_change=_on_nav_change)

        st.divider()
        st.markdown("**Runtime Mode**")
        if has_cls and has_ner:
            st.success("Full Local Neural Mode Ready (DistilBERT + spaCy NER)")
        else:
            st.info("Cloud Mode Active (3-Tier Rule Engine + 10,691-Cluster Corpus)")
        st.caption("Authors: Shivang Mangal & Devanshi Jain · UPES")

    if st.session_state["page"] == "upload":
        render_upload_page(has_cls, has_ner)
    else:
        if st.session_state.get("active_mode") == "uploaded" and "uploaded_df" in st.session_state:
            render_uploaded_results()
        else:
            render_corpus_results(df_clusters, df_reqs)


if __name__ == "__main__":
    main()
