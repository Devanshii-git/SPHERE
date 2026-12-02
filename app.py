"""
SPHERE: Stakeholder Prioritization and Holistic Environmental Requirements Engine
Streamlit Dashboard & Interactive Civil Requirements Analyzer
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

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

PRIO_COLORS = {
    "HIGH": "#DC2626",
    "MEDIUM": "#D97706",
    "LOW": "#475569",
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
    page_title="SPHERE | Civil Requirements Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label { font-size: 0.78rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
        .kpi-value { font-size: 1.6rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0; }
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


@st.cache_data(show_spinner="Loading SPHERE processed corpus (10,691 clusters)...")
def load_corpus() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load precomputed 10,691-cluster / 33,613-requirement dataset."""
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

    df_clusters = pd.DataFrame(cluster_rows)
    df_reqs = pd.DataFrame(req_rows)
    return payload.get("metadata", {}), df_clusters, df_reqs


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
    """Load local neural checkpoints when running on a workstation/server with saved weights."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    from ner_model.inference_ner import NERExtractor
    from requirement_classifier.inference import RequirementClassifier

    cls_model = RequirementClassifier(model_dir=str(CLS_WEIGHTS_DIR))
    ner_model = NERExtractor(model_dir=str(NER_WEIGHTS_DIR))
    return cls_model, ner_model


def extract_text_from_upload(uploaded_file) -> tuple[str, str]:
    """Extract normalized text from uploaded .txt, .csv, or .json consultation files."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore"), "TXT"

    if name.endswith(".csv"):
        import io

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
            # Fallback recursive extraction for nested dicts under keys like "comments" or custom schemas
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
        return text_out, "JSON"

    return raw_bytes.decode("utf-8", errors="ignore"), "Text"


def analyze_custom_text(
    raw_text: str, conf_threshold: float = 0.50, use_local_neural: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run SPHERE sentence splitting, structuring, and 3-tier prioritization on custom text."""
    preprocessor, structurer, prioritizer, corrector, arbiter = get_rule_pipeline()

    cleaned = preprocessor._clean_text(raw_text.strip())
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 3]
    if not sentences:
        return pd.DataFrame(), {"metadata": {"total_sentences": 0}, "requirements": []}

    # Optional neural screening + NER when local weights exist and user requests them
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

    # Phase 6: Tier 1 -> Tier 2 -> Tier 3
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
        ent_summary = ", ".join(
            f"{k}: {v}" for k, v in ents.items() if v
        ) or "—"
        domain_val = r.get("structured", {}).get("requirement_type", "General Urban Planning")
        rows.append(
            {
                "#": idx,
                "Sentence": r["sentence"],
                "Screening": (
                    f"{r['screening_label']} ({r['screening_confidence']:.2%})"
                    if r["screening_confidence"] is not None
                    else "Bypassed (Triage Active)"
                ),
                "Civil Domain": domain_val,
                "Final Priority": r.get("priority", "LOW"),
                "Tier 1 Score": r.get("priority_score", 0),
                "Extracted Entities": ent_summary,
                "Audit Rationale": f"Tier 1: {tier1} | Tier 2: {tier2} | Tier 3: {tier3}",
            }
        )
        structured_records.append(
            {
                "id": f"REQ-LIVE-{idx:03d}",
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


def main() -> None:
    try:
        meta, df_clusters, df_reqs = load_corpus()
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    has_cls, has_ner = local_neural_available()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.title("🌍 SPHERE")
        st.caption(
            "Stakeholder Prioritization & Holistic Environmental Requirements Engine"
        )
        st.divider()
        st.markdown("**Runtime Environment**")
        if has_cls and has_ner:
            st.success("Full Local Neural Mode Available (DistilBERT + spaCy BERT NER)")
        else:
            st.info(
                "Cloud Lightweight Mode Active: Explorer (10,691 clusters) + "
                "3-Tier Rule Priority Cascade (No GPU/Cloud OOM)"
            )
        st.markdown("**Project Metadata**")
        st.markdown(
            "- **Authors:** Shivang Mangal & Devanshi Jain\n"
            "- **Institution:** UPES, Dehradun\n"
            "- **Corpus:** EU Open Consultations (10,000 docs / 283 initiatives)\n"
            "- **Extracted:** 33,613 reqs in 10,691 clusters"
        )
        st.divider()
        st.caption("Local single-command Chrome launch: `streamlit run app.py`")

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("SPHERE: Civil Infrastructure Requirements Analytics")
    st.markdown(
        "Interactive dashboard for exploring **33,613** extracted requirements organized into "
        "**10,691** semantic clusters from European Union public consultations, alongside a "
        "real-time civil requirement analyzer."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Overview & Benchmarks",
            "🔍 Cluster Explorer (10,691)",
            "⚡ Live Requirement Analyzer",
            "🏗️ Pipeline & Architecture",
        ]
    )

    # ── TAB 1: OVERVIEW ───────────────────────────────────────────────────────
    with tab1:
        k1, k2, k3, k4, k5 = st.columns(5)
        kpis = [
            (k1, "Raw Submissions", "10,000", "283 EU Initiatives (54,026 sents)"),
            (k2, "Retained Requirements", f"{len(df_reqs):,}", "62.22% DistilBERT retention"),
            (k3, "Thematic Clusters", f"{len(df_clusters):,}", "2,098 multi · 8,593 singleton"),
            (k4, "DistilBERT Recall / AUC", "92.46%", "F1 84.79% · ROC AUC 0.8213"),
            (k5, "Civil NER Test F1", "95.24%", "Stakeholder 100% · Metric 91.89%"),
        ]
        for col, lbl, val, sub in kpis:
            col.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                f'<div class="kpi-value">{val}</div>'
                f'<div class="kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("Civil Domain Breakdown (N = 33,613)")
            dom_df = (
                df_reqs["requirement_type"]
                .value_counts()
                .rename_axis("Domain")
                .reset_index(name="Count")
            )
            dom_df["Share (%)"] = (dom_df["Count"] / len(df_reqs) * 100).round(2)
            chart_dom = (
                alt.Chart(dom_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Count:Q", title="Requirements Count"),
                    y=alt.Y("Domain:N", sort="-x", title=None),
                    color=alt.Color(
                        "Domain:N",
                        scale=alt.Scale(
                            domain=list(DOMAIN_COLORS.keys()),
                            range=list(DOMAIN_COLORS.values()),
                        ),
                        legend=None,
                    ),
                    tooltip=["Domain", "Count", "Share (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_dom, use_container_width=True)

        with c_right:
            st.subheader("Priority Stratification: Requirements vs. Clusters")
            req_p = df_reqs["priority"].value_counts(normalize=True).mul(100).round(2)
            cls_p = df_clusters["priority"].value_counts(normalize=True).mul(100).round(2)
            prio_rows = []
            for tier in ["HIGH", "MEDIUM", "LOW"]:
                prio_rows.append(
                    {
                        "Priority Tier": tier,
                        "Unit": "Individual Requirements (33,613)",
                        "Share (%)": float(req_p.get(tier, 0.0)),
                    }
                )
                prio_rows.append(
                    {
                        "Priority Tier": tier,
                        "Unit": "Safety-Elevated Clusters (10,691)",
                        "Share (%)": float(cls_p.get(tier, 0.0)),
                    }
                )
            prio_df = pd.DataFrame(prio_rows)
            chart_prio = (
                alt.Chart(prio_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Priority Tier:N", sort=["HIGH", "MEDIUM", "LOW"], title=None),
                    y=alt.Y("Share (%):Q", title="Share of Total (%)"),
                    color=alt.Color(
                        "Unit:N",
                        scale=alt.Scale(range=["#64748B", "#DC2626"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    xOffset="Unit:N",
                    tooltip=["Priority Tier", "Unit", "Share (%)"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_prio, use_container_width=True)

        st.subheader("Model Evaluation Summary")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            st.markdown("**DistilBERT Binary Screening (Held-Out N = 300, τ = 0.50)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Metric": "Recall (Sensitivity)", "Score": "92.46%", "Detail": "184 TP / 15 FN"},
                        {"Metric": "Precision", "Score": "78.30%", "Detail": "184 TP / 51 FP"},
                        {"Metric": "F1-Score", "Score": "84.79%", "Detail": "Best epoch 3 (max_len 128)"},
                        {"Metric": "Accuracy", "Score": "78.00%", "Detail": "184 TP + 50 TN / 300"},
                        {"Metric": "ROC AUC", "Score": "0.8213", "Detail": "Held-out CUDA evaluation"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        with b_col2:
            st.markdown("**Civil-Domain NER (`spaCy 3.8 + bert-base-uncased`)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Entity Class": "STAKEHOLDER", "Train Spans": 411, "Dev F1": "98.15%", "Test F1": "100.00%"},
                        {"Entity Class": "METRIC", "Train Spans": 130, "Dev F1": "82.35%", "Test F1": "91.89%"},
                        {"Entity Class": "INFRASTRUCTURE", "Train Spans": 38, "Dev F1": "0.00%", "Test F1": "0.00%"},
                        {"Entity Class": "Overall (Micro Avg.)", "Train Spans": 579, "Dev F1": "89.93%", "Test F1": "95.24%"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    # ── TAB 2: CLUSTER EXPLORER ───────────────────────────────────────────────
    with tab2:
        st.subheader("Search & Triage 10,691 Thematic Clusters")
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0])
        with f1:
            q = st.text_input(
                "Keyword or Cluster ID (e.g., REQ-528, Drinking Water, 10 dB)",
                value="",
                placeholder="Search summaries or requirement text...",
            ).strip()
        with f2:
            sel_prio = st.multiselect(
                "Priority Tier",
                ["HIGH", "MEDIUM", "LOW"],
                default=["HIGH", "MEDIUM", "LOW"],
            )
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
        filtered = filtered.sort_values(
            by=["_rank", "size", "silhouette_score"], ascending=[True, False, False]
        )

        m1, m2, m3, m4 = st.columns([1.4, 1.4, 1.6, 1.6])
        m1.metric("Matching Clusters", f"{len(filtered):,}")
        m2.metric("Matching Requirements", f"{int(filtered['size'].sum()):,}")
        export_cols = ["group_id", "priority", "primary_domain", "size", "silhouette_score", "max_confidence", "summary"]
        m3.download_button(
            "Download Filtered CSV",
            data=filtered[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="sphere_filtered_clusters.csv",
            mime="text/csv",
            use_container_width=True,
        )
        filtered_json_payload = {
            "metadata": {
                "exported_clusters": len(filtered),
                "exported_requirements": int(filtered["size"].sum()),
                "filters": {
                    "priorities": sel_prio,
                    "domains": sel_dom,
                    "cluster_kind": sel_kind,
                    "min_silhouette": min_sil,
                    "query": q,
                },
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
        m4.download_button(
            "Download Structured JSON",
            data=json.dumps(filtered_json_payload, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="sphere_filtered_clusters.json",
            mime="application/json",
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
                    st.markdown("**Constituent Citizen Submissions & Triggered Signals:**")
                    req_table = []
                    for r in row["raw_requirements"]:
                        req_table.append(
                            {
                                "Sentence": r.get("sentence", ""),
                                "Priority": r.get("priority", ""),
                                "Score": r.get("priority_score", 0),
                                "Confidence": round(float(r.get("confidence", 0.0) or 0.0), 4),
                                "Triggered Signals": "; ".join(r.get("priority_reasons", [])),
                            }
                        )
                    st.dataframe(pd.DataFrame(req_table), use_container_width=True, hide_index=True)

    # ── TAB 3: LIVE ANALYZER ──────────────────────────────────────────────────
    with tab3:
        st.subheader("Live Civil Consultation Analyzer")
        st.markdown(
            "Upload a consultation file (`.txt`, `.csv`, `.json`) or paste stakeholder text below. "
            "Five-domain mapping and the **3-tier priority cascade** execute instantaneously everywhere; "
            "local workstations with saved weights can also enable DistilBERT + spaCy BERT NER."
        )

        uploaded_file = st.file_uploader(
            "Upload Consultation File (.txt, .csv, .json)",
            type=["txt", "csv", "json"],
            help="Supports raw text files, CSV tables (e.g., Requirement_Text/text/comment columns), or JSON consultation payloads.",
        )

        if uploaded_file is not None:
            user_text, src_info = extract_text_from_upload(uploaded_file)
            st.success(f"Loaded `{uploaded_file.name}` ({src_info}) — ready to analyze & export.")
        else:
            preset = st.selectbox("Or Load Sample Consultation Text", list(SAMPLE_CONSULTATIONS.keys()))
            user_text = st.text_area(
                "Citizen or Stakeholder Consultation Feedback",
                value=SAMPLE_CONSULTATIONS[preset],
                height=135,
            )

        c_opt1, c_opt2, c_opt3 = st.columns([1.4, 1.4, 1.2])
        with c_opt1:
            use_neural = st.checkbox(
                "Enable Local DistilBERT Screening + Civil NER",
                value=False,
                disabled=not (has_cls and has_ner),
                help="Available automatically when saved model checkpoints exist on local disk/GPU server.",
            )
        with c_opt2:
            tau = st.slider("Screening Confidence Threshold (τ)", 0.1, 0.9, 0.50, 0.05)
        with c_opt3:
            run_btn = st.button("Analyze Requirements", type="primary", use_container_width=True)

        if run_btn or user_text.strip():
            res_df, json_payload = analyze_custom_text(user_text, conf_threshold=tau, use_local_neural=use_neural)
            if res_df.empty:
                st.info("Upload a file or enter one or more complete sentences to analyze.")
            else:
                r1, r2, r3 = st.columns(3)
                r1.metric("Segmented Sentences", len(res_df))
                r2.metric("HIGH Priority Detected", int((res_df["Final Priority"] == "HIGH").sum()))
                r3.metric(
                    "Top Civil Domain",
                    res_df["Civil Domain"].mode().iloc[0] if not res_df.empty else "—",
                )
                st.dataframe(res_df, use_container_width=True, hide_index=True)

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Download Structured JSON",
                    data=json.dumps(json_payload, indent=2, ensure_ascii=False).encode("utf-8"),
                    file_name="sphere_analyzed_requirements.json",
                    mime="application/json",
                    use_container_width=True,
                )
                dl2.download_button(
                    "Download Analyzed CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="sphere_analyzed_requirements.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                with st.expander("Preview Structured JSON Output"):
                    st.json(json_payload)

    # ── TAB 4: PIPELINE & HARDWARE ────────────────────────────────────────────
    with tab4:
        st.subheader("Eight-Phase Local-First Architecture & GPU Benchmarks")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                """
                **Cascading NLP Architecture (`SPHERE_Codebase/Model`)**
                1. **Ingestion & Cleanup (`JSONPreprocessor`):** Strips URLs, emails, markup; normalizes UTF-8.
                2. **Sentence Splitting:** Segments feedback at `(?<=[.!?])\\s+` (`10,000` docs -> `54,026` sents).
                3. **Binary Screening (`DistilBERT`):** Filters conversational noise (`92.46%` recall -> `33,613` kept).
                4. **Civil NER (`spaCy 3.8 + bert-base-uncased`):** Extracts `STAKEHOLDER`, `INFRASTRUCTURE`, `METRIC`.
                5. **Five-Domain Structuring:** Maps requirements across Urban Planning, Environmental, Health, Transport, Sustainability.
                6. **Semantic Clustering (`SBERT + UMAP + HDBSCAN`):** Projects `384d -> 5d`, discovers `10,691` clusters.
                7. **3-Tier Priority Cascade:** `RequirementPrioritizer` -> `SemanticPriorityCorrector` -> `FinalPriorityArbiter`.
                8. **Synthesis & Audit Trail:** Local `T5-small` cluster summary + traceable signal rationales.
                """
            )
        with col_b:
            st.markdown("**Measured GPU Footprint (`NVIDIA RTX 3050 4,096 MB VRAM`)**")
            hw_df = pd.DataFrame(
                [
                    {"Stage": "DistilBERT Screening (batch 64)", "Peak Allocated": "532.7 MB", "CUDA Reserved": "652.0 MB", "Speed": "258.1 sents/s"},
                    {"Stage": "Civil Transformer NER (batch 32)", "Peak Allocated": "466.0 MB", "CUDA Reserved": "522.0 MB", "Speed": "13.2 sents/s"},
                    {"Stage": "SBERT all-MiniLM-L6-v2 (batch 32)", "Peak Allocated": "536.1 MB", "CUDA Reserved": "586.0 MB", "Speed": "694.9 sents/s"},
                    {"Stage": "T5-Small Summarizer (sequential)", "Peak Allocated": "762.6 MB", "CUDA Reserved": "812.0 MB", "Speed": "1.6 clust/s"},
                ]
            )
            st.dataframe(hw_df, use_container_width=True, hide_index=True)

            st.info(
                "**Deployment Ready:** This `app.py` runs locally in Chrome via `streamlit run app.py`, "
                "deploys in 2 minutes on Streamlit Community Cloud (`share.streamlit.io`) using "
                "`data/sphere_clusters.json.gz` (2.0 MB), or containers via the included `Dockerfile`."
            )


if __name__ == "__main__":
    main()
