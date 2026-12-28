<div align="center">

<img src="assets/sphere_logo.png" alt="SPHERE — Stakeholder Prioritization and Holistic Environmental Requirements Engine" width="520" />

### Stakeholder Prioritization and Holistic Environmental Requirements Engine

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](#how-to-run--deploy)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit_App-FF4B4B?logo=streamlit&logoColor=white)](#option-a-streamlit-web-app-recommended)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.4-EE4C2C?logo=pytorch&logoColor=white)](#hardware--gpu-profiling-nvidia-rtx-3050)
[![spaCy](https://img.shields.io/badge/spaCy-3.8_Transformer-09A3D5?logo=spacy&logoColor=white)](#empirical-benchmarks--validation)
[![Corpus](https://img.shields.io/badge/EU_Consultations-10%2C000_Docs_%7C_283_Initiatives-059669)](#corpus--5-domain-distribution)
[![Local First](https://img.shields.io/badge/Deployment-Local_First_%7C_Zero_Cloud_Calls-1E3A8A)](#key-highlights)

<p>
  <a href="#introduction">Introduction</a> ·
  <a href="#methodology">Methodology</a> ·
  <a href="#key-highlights">Key Highlights</a> ·
  <a href="#graphical-abstract">Graphical Abstract</a> ·
  <a href="#interactive-pipeline-architecture">Architecture</a> ·
  <a href="#empirical-benchmarks--validation">Benchmarks</a> ·
  <a href="#how-to-run--deploy">How to Run</a> ·
  <a href="#references">References [1–19]</a>
</p>

</div>

---

> **SPHERE** (*Stakeholder Prioritization and Holistic Environmental Requirements Engine*) is an eight-phase, local-first Natural Language Processing (NLP) framework that converts unstructured public consultation submissions into structured, clustered, and safety-prioritized civil infrastructure requirements.

---

## Introduction

### Background & Problem Statement
Public authorities rely on digital consultation portals to invite residents, civic organizations, and industry groups to submit commentary before enacting environmental, transport, or municipal reforms [1], [2]. At scale, these portals accumulate thousands of free-text submissions whose noise, conversational grammar, and cross-sector diversity exceed manual planning review capacity [1], [2]. Existing **software NLP4RE** models (such as NoRBERT [5] and classical normalization baselines [17]) target digital system schemas rather than public health, water directives, or built-asset safety, whereas **civil construction NLP** systems target standardized building codes written by licensed engineers [8], [9], [10], [11] rather than informal public commentary. Simultaneously, transmitting public consultation records to commercial cloud LLMs creates token costs and **GDPR data-sovereignty** barriers.

### Project Objectives (`O1`–`O4`)
* **O1 — Recall-Prioritized Noise Screening:** Train and benchmark a lightweight transformer classifier (`DistilBERT`) on zero-leakage splits (`1,285` train / `250` dev / `592` human-verified test) to retain actionable directives while filtering conversational filler upstream.
* **O2 — Civil-Domain Entity Extraction & Taxonomy Routing:** Adapt a `spaCy 3.8 bert-base-uncased` NER parser (`889` train / `49` dev / `168` human-verified test) to extract `STAKEHOLDER`, `INFRASTRUCTURE`, and `METRIC` spans, paired with boundary-aware + `Sentence-BERT` domain classification across five civil domains (`General Urban Planning`, `Environmental`, `Public Health`, `Transportation & Mobility`, and `Sustainability`).
* **O3 — Unsupervised Thematic Clustering & Civic Synthesis:** Project `384`-dimensional `Sentence-BERT` vectors via `5D UMAP`, group recurring concerns via `HDBSCAN` while preserving unclustered outliers as singletons, and summarize dense clusters locally via fine-tuned civic `T5-small` (`saved_t5_civic`) hardened with an entity-faithfulness guard.
* **O4 — Explainable Priority Triage & Edge Execution:** Combine a three-tier deterministic arbiter (`RequirementPrioritizer` -> `SemanticPriorityCorrector` -> `FinalPriorityArbiter`) with a local workstation footprint (`<= 4,096 MB` VRAM) and interactive upload/export dashboards.

---

## Methodology

### Experimental Corpus & Benchmarks
SPHERE is evaluated on **`SPHERE_10000_Requirements_Dataset.csv`** (`62.63 MB`, `10,000` European Union open consultation submissions matched to **`283` unique initiatives** in `consultations_meta.csv`). Following a `1,000`-character preprocessing bound in the corpus export, `JSONPreprocessor` and sentence boundary splitting expand the corpus into **`54,026` candidate sentences**, supplemented by two zero-leakage supervised benchmarks (`0` cross-split overlap): **`2,127` classifier sentences** (`1,285` train / `250` dedicated `dev.csv` / `592` human-verified test rows combining `300` baseline + `292` audited additions) and **`1,106` NER sentences** (`1,724` spans: `889` train [`1,332` spans: `619` `INFRASTRUCTURE`, `484` `STAKEHOLDER`, `229` `METRIC`] / `49` dev [`75` spans] / `168` human-verified test [`317` spans: `149` `STAKEHOLDER`, `84` `INFRASTRUCTURE`, `84` `METRIC`]).

### Eight-Phase Processing Pipeline
1. **Phases 1–2 (Ingestion & Segmentation):** `JSONPreprocessor` strips URLs, emails, and markup, normalizes UTF-8 whitespace, and splits sentences at `(?<=[.!?])\s+`.
2. **Phase 3 (DistilBERT Binary Screening — `O1`):** Fine-tuned `distilbert-base-uncased` [14] (`5` epochs, `AdamW lr = 2e-5`, `10%` linear warmup, `max_length = 128`, `batch_size = 16`, Epoch 4 checkpoint selected on `dev.csv` without test peeking) classifies candidate sentences at threshold `τ = 0.50` (`batch = 64` CUDA inference).
3. **Phases 4–4b (Civil NER & 5-Domain Structuring — `O2`):** Retained sentences pass to `spaCy 3.8` + `bert-base-uncased` [13], [19] (`window = 128`, `stride = 96`, `dropout = 0.35`, `AdamW lr = 5e-5`, `L2 = 0.05`, `100` warmup steps, `max_steps = 2,500`, `patience = 1,600`, `seed = 42`, compounding batch `64–128` on CUDA). `RequirementStructurer` trims leading articles/punctuation and classifies requirements across `DOM-01`–`DOM-05` via boundary-aware civil regex scoring plus `Sentence-BERT` (`all-MiniLM-L6-v2`) semantic prototype routing (`min_sim = 0.19, margin = 0.005`) on remaining fallback items.
4. **Phase 5 (Manifold Projection & Clustering — `O3`):** `all-MiniLM-L6-v2` [15] generates `384`-d embeddings, `UMAP` reduces to `5` components (`cosine` metric, `n_neighbors = 15`, `random_state = 42`), and `HDBSCAN` [16] (`min_cluster_size in [2, 5]`, `min_samples = 1`, `eom`) discovers clusters while retaining label `-1` outliers as singletons.
5. **Phase 6 (3-Tier Deterministic Priority Arbitration — `O4`):**
   * *Tier 1 (`RequirementPrioritizer`):* Combines hazard/risk sentiment (`+4`), urgency/statutory terms (`+3`), deadlines (`+2`), modal strength (`+1/+0.5`), `METRIC` spans (`+1`), recurrence (`+1/+3`), and cosmetic dampeners (`-2`) with distribution guard (`>= 5 HIGH`, `>= 2 MEDIUM`, `< 2 LOW`).
   * *Tier 2 (`SemanticPriorityCorrector`):* Checks `23` critical civil-asset terms (e.g., `water treatment`, `hospital`, `bridge`, `railway`, `sewage`, `dam`) and semantic urgency regexes while preventing cosmetic items from reaching `HIGH`.
   * *Tier 3 (`FinalPriorityArbiter`):* Elevates cluster-level ratings when urgent safety/compliance directives appear inside multi-member groups.
6. **Phases 7–8 (Civic Synthesis, Audit Trail & Delivery):** Locally fine-tuned civic `T5-small` (`saved_t5_civic`, `2` epochs over `1,200` medoid-grounded EU clusters, `do_sample = False`) + deterministic `_verify_and_repair_summary` faithfulness guard generates grounded cluster digests (`0` geographic drifts across `10,691` clusters) paired with triggered signal rationales and civil entity exports (`stakeholders`, `infrastructures`, `metrics`) in `mockData.json` (`11,983 / 33,613` populated), Streamlit (`app.py`), and React (`SPHERE_Codebase/Frontend`).

### Evaluation Criteria
Classification and NER use **Precision**, **Recall**, **F1-score**, **Accuracy**, and **ROC AUC**; semantic clustering uses **Cosine Similarity** and the **Silhouette Coefficient** $s(i) = (b(i) - a(i)) / \max(a(i), b(i))$; edge efficiency is quantified on `CUDA` via peak allocated VRAM, peak reserved memory, and throughput.

---

## Key Highlights

| Pillar | What SPHERE Delivers | Verified Outcome |
| :--- | :--- | :--- |
| **Upstream Noise Screening (O1)** | Fine-tuned `DistilBERT` sequence classifier trained on leak-free splits retains actionable directives while dropping conversational filler [5], [14]. | **80.30% F1** (`0.7758` AUC) at `N=300`; **79.31% Recall**, **68.09% F1**, **0.7344 AUC** at `N=592` (`33,613` of `54,026` kept) |
| **Civil NER & 5 Domains (O2)** | `spaCy 3.8` (`bert-base-uncased`) extracts `STAKEHOLDER`, `INFRASTRUCTURE`, and `METRIC` spans, paired with boundary-aware + `SBERT` 5-domain routing [13], [19]. | **93.42% Dev**, **94.66% (`N=49`)**, **60.79% Relaxed (`N=168`, `68.26%` Infra)**; **47.37%** specialized domain share |
| **Density Clustering & Civic Synthesis (O3)** | `Sentence-BERT` (`all-MiniLM-L6-v2`) + `5D UMAP` + `HDBSCAN` consolidate duplicates without dropping minority outliers, summarized by civic fine-tuned `T5-small` [15], [16]. | **10,691 Clusters** (`2,098` multi-member + `8,593` singletons; `0.1077` overall / `0.1293` clustered-mean sil.; **0 geo drifts**) |
| **3-Tier Priority & Entity Exports (O4)** | Deterministic signal scorer + semantic critical-asset guard + cluster escalation prevent urgent water/safety warnings from dilution, with `mockData.json` entity exports. | Lifts `HIGH` share from **6.15%** (`2,067` reqs) to **10.10%** (`1,080` clusters); **`11,983 / 33,613`** NER-populated |
| **100% Local Edge Footprint** | Runs end-to-end on consumer GPU hardware with zero external cloud LLM API leakage (GDPR-aligned) [1], [7]. | **466.0–762.6 MB** base stage VRAM (**399.0 MB** batched civic `T5-small`) on RTX 3050 (`4,096 MB`) |
| **Interactive Upload & Export UI** | Clean 2-page Streamlit app (`app.py`): upload **`.csv`** or **`.json`** -> view color-coded structured data -> export **Structured JSON** or **CSV**. | Single command (`streamlit run app.py`) or React/Electron (`SPHERE_Codebase/Frontend`) |

---

## Graphical Abstract

<div align="center">
  <img src="assets/graphical_abstract.png" alt="SPHERE Graphical Abstract" width="900" />
  <br />
  <em>SPHERE end-to-end local-first pipeline transforming unstructured EU consultation prose into prioritized civil deliverables.</em>
</div>

---

## Interactive Pipeline Architecture

<div align="center">
  <img src="assets/system_architecture.png" alt="SPHERE System Architecture" width="900" />
  <br />
  <em>Layered architecture across Streamlit/React delivery, ingestion, the 8-phase Python NLP engine, and local model artifacts.</em>
</div>

```mermaid
flowchart LR
    A["EU Consultation Intake<br/>10,000 Docs · 283 Initiatives"] --> B["Phase 1–2: JSONPreprocessor<br/>& Regex Splitter<br/>54,026 Sentences"]
    B --> C["Phase 3: DistilBERT Screening<br/>80.30% F1 (N=300) · 0.7344 AUC (N=592)<br/>33,613 Retained"]
    C --> D["Phase 4–4b: spaCy BERT NER<br/>& SBERT 5-Domain Structurer<br/>94.66% (N=49) · 60.79% Rel. (N=168)"]
    D --> E["Phase 5: SBERT + 5D UMAP<br/>+ HDBSCAN Clustering<br/>10,691 Groups · 0.1293 Clustered Sil."]
    E --> F["Phase 6: 3-Tier Safety<br/>Priority Arbiter<br/>10.10% HIGH Clusters"]
    F --> G["Phase 7–8: Civic T5-Small<br/>(0 Geo Drift) + MockData / UI"]
```

<details>
<summary><b>Click to inspect ASCII End-to-End Architecture & Data Contracts</b></summary>

```text
Citizen & Stakeholder Feedback (.csv / .json / Consultation Streams)
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 1–2: JSONPreprocessor & Punctuation Splitter         │
 │  URL/email/markup removal -> (?<=[.!?])\s+ (54,026 sents)   │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 3: DistilBERT Binary Classifier (distilbert-base)    │
 │  tau = 0.50, max_len = 128 -> 33,613 kept (62.22%)          │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 4–4b: spaCy 3.8 bert-base-uncased NER + Structurer   │
 │  STAKEHOLDER, INFRASTRUCTURE, METRIC -> 5 Civil Domains     │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 5: SBERT (384-d) -> UMAP (5-d) -> HDBSCAN Clustering │
 │  2,098 Multi-Member Clusters + 8,593 Singleton Submissions  │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 6–8: 3-Tier Arbiter + T5-Small + Streamlit / React   │
 │  Priority Tiers (HIGH / MEDIUM / LOW) + Structured JSON/CSV │
 └─────────────────────────────────────────────────────────────┘
```

</details>

---

## Empirical Benchmarks & Validation

### Core Quantitative Metrics (`O1`–`O4`)

| Evaluation Stage | Split / Dataset | Key Quantitative Results | Notes |
| :--- | :--- | :--- | :--- |
| **DistilBERT Classifier (`O1`)** | Leak-Free (`1,285 / 250 dev / 592 test`) | `N=300`: **80.30%** F1, **0.7758** AUC · `N=592`: **79.31%** Rec, **68.09%** F1, **0.7344** AUC | `0` leakage; Epoch 4 selected on `dev.csv` (`83.85%` dev F1) |
| **Civil NER (`O2`)** | Train (`889`) / Dev (`49`) / Test (`168`) | Dev **93.42%** (`76.92%` Infra) · `N=49` **94.66%** (`57.14%` Infra) · `N=168` **45.03%** Strict / **60.79%** Relaxed | Relaxed `N=168`: `INFRASTRUCTURE 68.26%`, `STAKEHOLDER 62.22%`, `METRIC 49.65%` |
| **Density Clustering (`O3`)** | All Retained (`33,613`) | **10,691** groups, **0.1077** overall sil. / **0.1117** sample-weighted / **0.1293** cluster-mean (`max 0.549`) | Preserves all `8,593` unclustered outliers as singletons; `2,098` multi-member clusters |
| **Priority & Summarization (`O4`)** | Clusters (`10,691`) & `mockData.json` | Req: `6.15% H / 16.72% M / 77.13% L` -> Cluster: `10.10% H / 21.20% M / 68.70% L` | `11,983 / 33,613` (`35.6%`) NER-populated; **`0`** geo-drift hallucinations (civic `T5-small`) |

<details id="corpus--5-domain-distribution">
<summary><b>Click to expand: Corpus Composition (283 Initiatives), 5-Domain Breakdown & Known Limitations</b></summary>

#### 1. Five Civil Infrastructure Domains (`N = 33,613`)

| Domain ID | Civil Infrastructure Domain | Count | Share (%) | Primary Topics Observed |
| :--- | :--- | ---: | ---: | :--- |
| `DOM-01` | **General Urban Planning** | `17,691` | `52.63%` | Cross-sector EU legal, financial, and administrative clauses |
| `DOM-03` | **Public Health** | `6,682` | `19.88%` | Health thresholds, EDC/biocide safety, medical devices, sanitation |
| `DOM-02` | **Environmental** | `4,809` | `14.31%` | Drinking Water / Floods Directives, agriculture, biodiversity, emissions |
| `DOM-04` | **Transportation & Mobility** | `2,385` | `7.10%` | Rail freight noise (`10 dB(A)`), aviation, maritime ports, clean transit |
| `DOM-05` | **Sustainability** | `2,046` | `6.09%` | Clean hydrogen, circular plastics/vehicles, renewable energy targets |

#### 2. Dataset Provenance (`SPHERE_10000_Requirements_Dataset.csv` + `consultations_meta.csv`)
* `10,000` submissions (`62.63 MB`) joined across **`283` unique EU consultation initiatives**, led by plant protection (`2,051` rows), Annex XVI medical devices (`1,150`), institutional investor sustainability duties (`374`), agricultural greening (`217`), Water Framework & Floods Directive (`215`), and end-of-life vehicles (`188`).

#### 3. Transparent Limitations Recorded in Evaluation
* **NER Span-Boundary Convention Gap:** The human-verified `N = 168` test split mixes concise `N = 49` head-noun tags (`"road"`, `"EU"`) with broader multi-word compound phrases and organizations (`"water treatment plants"`, `"SDG indicator 6.3.1"`), giving `45.03%` strict exact-match F1 vs. **`60.79%` boundary-relaxed F1** (`68.26%` relaxed `INFRASTRUCTURE`).
* **Residual Governance Fallback & Singleton Retention:** Cross-cutting legal/financial directives keep `52.63%` in `DOM-01` (down from `78.25%` before semantic refinement), and retaining `8,593` singleton safety complaints alongside `2,098` clusters keeps overall silhouette modest (`0.1077` overall / `0.1293` clustered-mean).
* **English-Only Pipeline:** Models target English consultation text only; pan-European multilingual streams require labeled non-English training sets (`XLM-RoBERTa`).

</details>

<details id="hardware--gpu-profiling-nvidia-rtx-3050">
<summary><b>Click to expand: Workstation GPU Profiling (NVIDIA GeForce RTX 3050, 4,096 MB VRAM)</b></summary>

| Pipeline Stage | Runtime / Batch Size | Peak Allocated VRAM | Peak CUDA Reserved | Measured Throughput |
| :--- | :--- | ---: | ---: | :--- |
| **DistilBERT Screening** | PyTorch / HF (`batch = 64`) | `532.7 MB` | `652.0 MB` | `258.1 sents/s` (`0.775s / 200`) |
| **Civil Transformer NER** | spaCy 3.8 + BERT (`batch = 32`) | `466.0 MB` | `522.0 MB` | `13.2 sents/s` (`15.138s / 200`) |
| **SBERT Embeddings** | `all-MiniLM-L6-v2` (`batch = 32`) | `536.1 MB` | `586.0 MB` | `694.9 sents/s` (`0.288s / 200`) |
| **T5-Small (Base Sequential)** | PyTorch / HF (`sequential`) | `762.6 MB` | `812.0 MB` | `1.6 clust/s` (`12.379s / 20`) |
| **Civic T5-Small (`saved_t5_civic`)** | PyTorch / HF (`batch = 16`) | `399.0 MB` | `460.0 MB` | `17.7 clust/s` (`118.8s / 2,098`) |

All neural stages operate comfortably below the `4,096 MB` ceiling with zero out-of-memory exceptions.

</details>

<details>
<summary><b>Click to expand: Sample Verified Records & Exported Structured JSON Format</b></summary>

```json
{
  "metadata": {
    "engine": "SPHERE",
    "source_file": "sample_consultation.csv",
    "total_requirements": 2
  },
  "requirements": [
    {
      "id": "REQ-0001",
      "domain": "Environmental",
      "priority": "HIGH",
      "priority_score": 4,
      "priority_reasons": [
        "Urgency keyword: 'immediately' (+3)",
        "Severe civil hazard/risk signal (+4)"
      ],
      "structured": {
        "requirement_type": "Environmental",
        "structured_statement": "The community demands focus on public infrastructure."
      },
      "sentence": "Water treatment facilities must be modernized immediately to prevent contamination before winter."
    }
  ]
}
```

**Real Corpus Benchmarks Verified in `mockData.json`:**
* **`REQ-528` (`HIGH`, Silhouette `0.549`, `n = 6`):** Drinking Water Directive source-water protection (DistilBERT conf `96.67%`, elevated from `MEDIUM` to `HIGH` via cluster arbitration).
* **`REQ-394` (`HIGH`, Silhouette `0.549`, `n = 8`):** Rail freight rolling noise reduction up to `10 dB(A)` (`82.41%` conf, `score = 5`; civic `T5-small` digest: *"This will combat a major source of noise in rail freight transport."*).
* **`REQ-9621` (`MEDIUM`, Silhouette verified, `0` Geo Drift):** Clean hydrogen feedback in the European Union — civic fine-tuned `T5-small` + `_verify_and_repair_summary` preserves grounded EU phrasing (`"...in the EU"`), eliminating all `36` prior drift cases.
* **`REQ-3171` (`LOW`, Singleton):** Descriptive organization statement (`"UTP represents over 170 urban transport undertakings..."`), safely anchored at `score = 0` (`LOW`).

</details>

---

## Repository Structure

```text
SPHERE/
├── app.py                              # Two-page Streamlit UI (CSV/JSON upload -> structured output & export)
├── sphere_lite/                        # Zero-GPU pure-Python domain structurer & 3-tier priority cascade
├── assets/
│   ├── sphere_logo.png                 # SPHERE project emblem & wordmark
│   ├── graphical_abstract.png          # End-to-end pipeline graphical abstract
│   └── system_architecture.png         # Layered system architecture diagram
├── .streamlit/config.toml              # Clean theme & telemetry-disabled browser config
├── requirements.txt                    # Streamlit Cloud Python dependencies
├── Documents & PPT/                    # Final Capstone Report PDF, Plagiarism Report, SPHERE PPT
├── Copyright & Research Paper/         # Research manuscript, architecture & gap docs
├── Research Papers/                    # 18 reference scholarly PDFs cited as [1]–[18]
├── Training Scripts/                   # Fine-tuning scripts for DistilBERT & spaCy NER
├── SPHERE_Codebase/                    # Full ML engine, React/Electron UI, Spring Boot API
└── README.md                           # Project guide & documentation
```

---

## How to Run & Deploy

### Option A: Streamlit Web App (Recommended)

Run the lightweight two-page UI in Chrome with a single command from the project root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

1. **Page 1 (`Upload Dataset`):** Upload any **`.csv`** or **`.json`** consultation dataset (or upload `mockData.json`), then click **Process Dataset**.
2. **Page 2 (`Structured Data`):** Filter by `Domain` and `Priority`, inspect structured rows and JSON preview, and export **Download JSON** or **Download CSV**.

#### Deploy Online (`share.streamlit.io`)
* **Streamlit Community Cloud:** Push this repo to GitHub (`ShivangMangal/SPHERE`, `main`), open [share.streamlit.io](https://share.streamlit.io/), set **Main file path** to `app.py`, and click **Deploy**.

<details>
<summary><b>More Run Options: React/Electron Frontend, Full ML Pipeline, Model Evaluation & Spring Boot API</b></summary>

#### Option B: React 18 / Vite 6 / Electron 33 Frontend (`SPHERE_Codebase/Frontend`)
```bash
cd SPHERE_Codebase/Frontend
npm install
npm run dev -- --open        # Opens Vite dashboard in Chrome on http://localhost:5173
# or: npm run electron:dev   # Launches desktop Electron wrapper
```

#### Option C: Full 8-Phase Python NLP Pipeline (`SPHERE_Codebase/Model`)
```bash
cd SPHERE_Codebase/Model
python -m venv venv && .\venv\Scripts\Activate.ps1   # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python run_e2e_validation.py
```

#### Option D: Reproduce Held-Out Evaluation Benchmarks
```bash
cd SPHERE_Codebase/Model
python -m requirement_classifier.evaluate    # DistilBERT O1 evaluation (N = 592 human-verified)
python -m ner_model.evaluate_ner             # Civil NER O2 evaluation (Train/Dev/Test Strict + Relaxed)
```

#### Option E: Optional Spring Boot Connector (`SPHERE_Codebase/BackEnd`, Java 21)
```bash
cd SPHERE_Codebase/BackEnd
mvnw.cmd spring-boot:run                     # HTTPS REST API on https://localhost:8443
```

</details>

---

## References

[1] M. Hofmann, S. Münster, and J. R. Noennig, "A Theoretical Framework for the Evaluation of Massive Digital Participation Systems in Urban Planning," *Journal of Geovisualization and Spatial Analysis*, vol. 4, no. 1, art. 3, 2020. DOI: [`10.1007/s41651-019-0040-3`](https://doi.org/10.1007/s41651-019-0040-3)

[2] H. Jiang, M. Qiang, and P. Lin, "Assessment of online public opinions on large infrastructure projects: A case study of the Three Gorges Project in China," *Environmental Impact Assessment Review*, vol. 61, pp. 38–51, 2016. DOI: [`10.1016/j.eiar.2016.06.004`](https://doi.org/10.1016/j.eiar.2016.06.004)

[3] F. Dalpiaz, A. Ferrari, X. Franch, and C. Palomares, "Natural Language Processing for Requirements Engineering: The Best Is Yet to Come," *IEEE Software*, vol. 35, no. 5, pp. 115–119, Sep./Oct. 2018. DOI: [`10.1109/MS.2018.3571242`](https://doi.org/10.1109/MS.2018.3571242)

[4] L. Zhao, W. Alhoshan, A. Ferrari, K. J. Letsholo, M. A. Ajagbe, E.-V. Chioasca, and R. T. Batista-Navarro, "Natural Language Processing for Requirements Engineering: A Systematic Mapping Study," *ACM Computing Surveys*, vol. 54, no. 3, art. 55, pp. 1–41, 2021. DOI: [`10.1145/3444689`](https://doi.org/10.1145/3444689)

[5] T. Hey, J. Keim, A. Koziolek, and W. F. Tichy, "NoRBERT: Transfer Learning for Requirements Classification," in *Proc. 28th IEEE International Requirements Engineering Conference (RE)*, Zurich, Switzerland, 2020, pp. 169–179. DOI: [`10.1109/RE48521.2020.00028`](https://doi.org/10.1109/RE48521.2020.00028)

[6] A. Waqar, "Natural language processing for construction engineering: Artificial intelligence-driven text analysis techniques," *Applied Soft Computing*, vol. 190, art. 114585, 2026. DOI: [`10.1016/j.asoc.2026.114585`](https://doi.org/10.1016/j.asoc.2026.114585)

[7] A. I. Almulhim, "Integrating Artificial Intelligence into Smart Infrastructure Management for Sustainable Urban Planning," *Technologies*, vol. 13, no. 11, art. 481, 2025. DOI: [`10.3390/technologies13110481`](https://doi.org/10.3390/technologies13110481)

[8] J. Zhang and N. M. El-Gohary, "Semantic NLP-Based Information Extraction from Construction Regulatory Documents for Automated Compliance Checking," *Journal of Computing in Civil Engineering*, vol. 30, no. 2, p. 04015014, 2016. DOI: [`10.1061/(ASCE)CP.1943-5487.0000346`](https://doi.org/10.1061/(ASCE)CP.1943-5487.0000346)

[9] S. Moon, G. Lee, S. Chi, and H. Oh, "Automated Construction Specification Review with Named Entity Recognition Using Natural Language Processing," *Journal of Construction Engineering and Management*, vol. 147, no. 1, p. 04020147, 2021. DOI: [`10.1061/(ASCE)CO.1943-7862.0001953`](https://doi.org/10.1061/(ASCE)CO.1943-7862.0001953)

[10] C. Wu, X. Li, Y. Guo, J. Wang, Z. Ren, M. Wang, and Z. Yang, "Natural language processing for smart construction: Current status and future directions," *Automation in Construction*, vol. 134, p. 104059, 2022. DOI: [`10.1016/j.autcon.2021.104059`](https://doi.org/10.1016/j.autcon.2021.104059)

[11] S. Zhang, F. Boukamp, and J. Teizer, "Ontology-based semantic modeling of construction safety knowledge: Towards automated safety planning for job hazard analysis (JHA)," *Automation in Construction*, vol. 52, pp. 29–41, 2015. DOI: [`10.1016/j.autcon.2015.02.005`](https://doi.org/10.1016/j.autcon.2015.02.005)

[12] B. Nuseibeh and S. Easterbrook, "Requirements Engineering: A Roadmap," in *Proc. Conference on the Future of Software Engineering (ICSE)*, Limerick, Ireland, 2000, pp. 35–46. DOI: [`10.1145/336512.336523`](https://doi.org/10.1145/336512.336523)

[13] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, Minneapolis, MN, USA, 2019, pp. 4171–4186. DOI: [`10.18653/v1/N19-1423`](https://doi.org/10.18653/v1/N19-1423)

[14] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," in *Proc. NeurIPS Workshop on Energy Efficient Machine Learning and Cognitive Computing*, Vancouver, Canada, 2019. DOI: [`10.48550/arXiv.1910.01108`](https://doi.org/10.48550/arXiv.1910.01108)

[15] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proc. EMNLP-IJCNLP*, Hong Kong, 2019, pp. 3980–3990. DOI: [`10.18653/v1/D19-1410`](https://doi.org/10.18653/v1/D19-1410)

[16] R. J. G. B. Campello, D. Moulavi, and J. Sander, "Density-Based Clustering Based on Hierarchical Density Estimates," in *Proc. PAKDD*, Gold Coast, Australia, 2013, pp. 160–172. DOI: [`10.1007/978-3-642-37456-2_14`](https://doi.org/10.1007/978-3-642-37456-2_14)

[17] Z. S. H. Abad, O. Karras, P. Ghazi, M. Glinz, G. Ruhe, and K. Schneider, "What Works Better? A Study of Classifying Requirements," in *Proc. 25th IEEE International Requirements Engineering Conference (RE)*, Lisbon, Portugal, 2017, pp. 496–501. DOI: [`10.1109/RE.2017.36`](https://doi.org/10.1109/RE.2017.36)

[18] F. Murtagh and P. Legendre, "Ward's Hierarchical Agglomerative Clustering Method: Which Algorithms Implement Ward's Criterion?" *Journal of Classification*, vol. 31, no. 3, pp. 274–295, 2014. DOI: [`10.1007/s00357-014-9161-z`](https://doi.org/10.1007/s00357-014-9161-z)

[19] I. Montani, M. Honnibal, S. Van Landeghem, and A. Boyd, "explosion/spaCy: Industrial-strength Natural Language Processing in Python," Zenodo, Software Concept Archive, DOI: [`10.5281/zenodo.1212303`](https://doi.org/10.5281/zenodo.1212303)

---

## Authors & Acknowledgments

- **Authors:** **Shivang Mangal** (`R2142230269`, SAP ID `500124202`) & **Devanshi Jain** (`R2142230278`, SAP ID `500123468`)
- **Project Mentors:** **Dr. Madhuben Sharma** & **Dr. Dharmendra Kumar Gupta**
- **Institution:** **UPES, Dehradun** — B.Tech Capstone Project (`2026`)
