<p align="center">
  <img src="assets/sphere_logo.png" alt="SPHERE — Civic Requirements Engine" width="460" />
</p>

# SPHERE: AI-Driven Requirements Engineering for Civil Infrastructure & Sustainability

> **SPHERE** (*Stakeholder Prioritization and Holistic Environmental Requirements Engine*) is an eight-phase, edge-executable Natural Language Processing pipeline that transforms unstructured public consultation feedback into domain-categorized, clustered, and prioritized civil requirements.

---

## Architecture & System Overview

SPHERE processes raw public consultation submissions into structured, prioritized requirements across five civil domains (`General Urban Planning`, `Environmental`, `Public Health`, `Transportation & Mobility`, and `Sustainability`).

```
Citizen & Stakeholder Feedback (.txt / .csv / .json)
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 1–2: Ingestion & Sentence Segmentation               │
 │  (JSONPreprocessor cleanup + regex boundary splitting)      │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 3: Binary Requirement Screening                      │
 │  (Fine-tuned DistilBERT — 92.46% Recall, 84.79% F1)        │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 4–4b: Civil NER & Five-Domain Structuring            │
 │  (spaCy 3.8 + bert-base-uncased — 95.24% Test Micro F1)     │
 │  Entities: STAKEHOLDER, METRIC, INFRASTRUCTURE              │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 5: Semantic Manifold Projection & Clustering         │
 │  (SBERT all-MiniLM-L6-v2 -> 5D UMAP -> HDBSCAN: 10,691 grp) │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Phase 6–8: 3-Tier Priority Arbitration & T5 Synthesis      │
 │  (Safety-aware triage + T5-small summary + JSON/CSV export) │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
   Interactive Streamlit & React Dashboards + Structured JSON
```

---

## Empirical Benchmark & Validation Results

Evaluated on `SPHERE_10000_Requirements_Dataset.csv` (`10,000` EU consultation submissions across `283` matched initiatives -> `54,026` segmented sentences -> `33,613` retained requirements -> `10,691` semantic clusters):

| Pipeline Stage | Model / Engine | Key Metric | Measured Result | Evaluation Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Binary Screening (O1)** | DistilBERT (`distilbert-base-uncased`) | Recall / F1 / AUC | **92.46% / 84.79% / 0.8213** | Held-out test split (`N = 300`, `τ = 0.50`) |
| **Civil NER (O2)** | `spaCy 3.8` (`bert-base-uncased`) | Test Micro F1 | **95.24%** | `STAKEHOLDER`: **100.00%**, `METRIC`: **91.89%**, `INFRASTRUCTURE`: `0.00%` |
| **Semantic Clustering (O3)** | SBERT (`all-MiniLM-L6-v2`) + UMAP + HDBSCAN | Clusters / Silhouette | **10,691** (`0.1077` mean sil.) | `2,098` multi-member groups + `8,593` singletons |
| **Priority Triage & Hardware (O4)** | 3-Tier Arbiter + `T5-small` | Peak VRAM / HIGH Tier | **<= 762.6 MB** alloc / **10.10%** | Measured via `torch.cuda` on NVIDIA RTX 3050 (`4,096 MB`) |

---

## Quick Start: Launch Streamlit Dashboard in Chrome (Single Command)

Run the interactive dashboard locally (starts port `8501` and opens Chrome automatically) with file upload (`.txt`, `.csv`, `.json`), `10,691`-cluster explorer, live 3-tier priority analyzer, and **structured JSON / CSV exports**:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

### Deploy Online (`share.streamlit.io` or Docker)
1. Push `app.py`, `requirements.txt`, `.streamlit/config.toml`, `assets/`, `sphere_lite/`, and `data/sphere_clusters.json.gz` to GitHub (`main`).
2. On [share.streamlit.io](https://share.streamlit.io/), click **Create app** -> select **`ShivangMangal/SPHERE`**, branch **`main`**, file **`app.py`**, and click **Deploy**.
3. Or build via Docker:
   ```bash
   docker build -t sphere-app .
   docker run -p 8501:8501 sphere-app
   ```

---

## Prerequisites (Full Local Codebase)

- **Python**: `3.10`–`3.12` (with `pip`)
- **Node.js**: `v18.0.0+` & `npm` (for optional React/Vite/Electron UI)
- **Java JDK**: `21` (optional Spring Boot REST backend)
- **Hardware**: Runs on CPU or NVIDIA CUDA GPU (`4,096 MB VRAM` tested).

---

## Additional Ways to Run Components

### Option A: React / Electron Frontend (`SPHERE_Codebase/Frontend`)

1. Navigate to the Frontend directory:
   ```bash
   cd SPHERE_Codebase/Frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Launch directly in Chrome:
   ```bash
   npm run dev -- --open
   ```

*(Optional) Launch as a desktop app via Electron:*
```bash
npm run electron:dev
```

---

### Option B: Python NLP Pipeline & End-to-End Inference

Run the core machine learning pipeline to process raw text through classification, NER extraction, semantic clustering, and requirement synthesis.

1. Navigate to the Model directory:
   ```bash
   cd SPHERE_Codebase/Model
   ```

2. (Recommended) Create and activate a Python virtual environment:
   ```bash
   # Windows PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the end-to-end pipeline validation script:
   ```bash
   python run_e2e_validation.py
   ```

---

### Option C: Run Full Model Evaluation Benchmarks

To reproduce the exact empirical evaluation metrics reported in the research documentation:

1. Ensure your virtual environment is active in `SPHERE_Codebase/Model`.
2. Run the unified evaluation test suite:
   ```bash
   python -m evaluation.run_all_evaluations
   ```

3. Run individual module evaluations:
   - **Requirement Classifier (DistilBERT):**
     ```bash
     python -m requirement_classifier.evaluate
     ```
   - **Named Entity Recognition (spaCy Transformer):**
     ```bash
     python -m ner_model.evaluate_ner
     ```

---

### Option D: Spring Boot Enterprise Backend (Optional Service)

The Spring Boot backend exposes REST endpoints for data persistence, multi-user project management, and pipeline orchestration.

1. Navigate to the BackEnd directory:
   ```bash
   cd SPHERE_Codebase/BackEnd
   ```

2. Start the application using Maven:
   - **Windows:**
     ```cmd
     mvnw.cmd spring-boot:run
     ```
   - **Linux / macOS:**
     ```bash
     ./mvnw spring-boot:run
     ```

3. The REST API will be accessible at:
   ```
   http://localhost:8080
   ```

---

## Local Project Folders

- `Documents & PPT/`: Final Capstone Report PDF (`SPHERE_Project_Report.pdf`), Plagiarism Report, Project Proposal, Timeline, Architecture Diagram, and Graphical Abstract.
- `Copuright & Research Paper/`: Working Word manuscripts and research documentation.
- `Research Papers/`: Core scholarly PDF literature referenced across the study.
- `SPHERE_Codebase/`: Full local Python NLP engine, React/Vite/Electron frontend, and Spring Boot backend connector (excluded from GitHub via `.gitignore`).

---

## Authors & Acknowledgments

- **Authors**: Shivang Mangal & Devanshi Jain
- **Institution**: UPES, Dehradun
- **Domain**: Natural Language Processing, Requirements Engineering, Sustainable Civil Infrastructure
