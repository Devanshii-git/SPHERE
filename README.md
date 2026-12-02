<p align="center">
  <img src="assets/sphere_logo.png" alt="SPHERE — Civic Requirements Engine" width="460" />
</p>

# SPHERE: AI-Driven Requirements Engineering for Sustainable Smart Cities

> **SPHERE** (*Stakeholder Prioritization and Holistic Environmental Requirements Engine* / *Stakeholder-centric Pipeline for Holistic Extraction and Requirements Engineering*) is an end-to-end, multi-tier natural language processing framework that automates the extraction, semantic classification, named entity recognition, clustering, priority arbitration, and synthesis of civil and sustainability requirements from citizen and stakeholder feedback.

---

## Architecture & System Overview

SPHERE processes unstructured citizen feedback into structured, prioritized engineering requirements across five civil domains (`General Urban Planning`, `Environmental`, `Public Health`, `Transportation & Mobility`, and `Sustainability`).

```
Citizen & Stakeholder Feedback (.csv / .pdf / .txt / .json)
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Tier 1: Document Ingestion & Sentence Segmentation         │
 │  (JSONPreprocessor cleanup + regex boundary splitting)      │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Tier 2: Binary Requirement Classifier                      │
 │  (DistilBERT Sequence Classification — 92.46% Rec, 84.79 F1)│
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Tier 3: Domain Named Entity Recognition (NER)              │
 │  (spaCy Transformer bert-base-uncased — 95.24% Test F1)     │
 │  Entities: STAKEHOLDER, METRIC, INFRASTRUCTURE              │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Tier 4: Semantic Clustering & Deduplication                │
 │  (Sentence-BERT all-MiniLM-L6-v2 + 5D UMAP + HDBSCAN)       │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────────┐
 │  Tier 5: Priority Triage & Abstractive Synthesis            │
 │  (3-Tier Arbiter + Local T5-Small + Structured JSON/CSV)    │
 └─────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
   Structured Sustainable Requirements & Interactive Dashboards
```

---

## Empirical Benchmark & Validation Results

Evaluated on `SPHERE_10000_Requirements_Dataset.csv` (`10,000` EU consultation submissions across `283` initiatives, `54,026` segmented sentences, `33,613` retained requirements, and `10,691` semantic clusters):

| Pipeline Stage | Model Architecture | Metric | Result | Benchmark Details |
| :--- | :--- | :--- | :--- | :--- |
| **Requirement Screening (O1)** | DistilBERT (`distilbert-base-uncased`) | Recall / F1 / AUC | **92.46% / 84.79% / 0.8213** | Evaluated on held-out split (`N = 300`, `τ = 0.50`) across 5 epochs |
| **Named Entity Recognition (O2)** | spaCy Transformer (`bert-base-uncased`) | Test Micro F1 | **95.24%** | `STAKEHOLDER`: **100.00%**, `METRIC`: **91.89%**, `INFRASTRUCTURE`: `0.00%` |
| **Semantic Clustering (O3)** | SBERT (`all-MiniLM-L6-v2`) + UMAP + HDBSCAN | Total Clusters | **10,691** (`0.1077` mean sil.) | `2,098` multi-member groups + `8,593` singletons |
| **Priority & Summarization (O4)** | 3-Tier Priority Arbiter + `T5-small` | Peak VRAM / HIGH Tier | **<= 762.6 MB** / **10.10%** | Profiled on NVIDIA RTX 3050 (`4,096 MB VRAM`) |

---

## Repository Structure

```
SPHERE/
├── app.py                              # Upload-first Streamlit web app & JSON exporter
├── sphere_lite/                        # Pure-Python 3-tier prioritization & domain modules
├── data/
│   └── sphere_clusters.json.gz         # Compressed 10,691-cluster processed corpus (2.0 MB)
├── assets/
│   └── sphere_logo.png                 # Official SPHERE project logo
├── .streamlit/
│   └── config.toml                     # Streamlit UI theme & browser settings
├── requirements.txt                    # Streamlit Cloud Python dependencies
├── Dockerfile                          # Container setup for Render / Railway / Cloud VMs
├── Documents & PPT/                    # Capstone Report PDF, Plag Report, Proposal, Diagrams
├── Copuright & Research Paper/         # Research Paper, Architecture & Gaps documentation
├── Research Papers/                    # 18 reference scholarly PDFs
├── Training Scripts/                   # DistilBERT & spaCy NER training scripts
├── SPHERE_Codebase/                    # (Local workspace via .gitignore)
│   ├── Frontend/                       # React 18 + Vite 6 + Electron 33 Desktop UI
│   ├── Model/                          # PyTorch / spaCy / HuggingFace 8-phase pipeline
│   └── BackEnd/                        # Spring Boot 4.0.3 REST API Connector
└── README.md                           # Project documentation & run guide
```

---

## Prerequisites

Before running the project components, ensure you have the following installed:

- **Python**: `3.10`–`3.12` (with `pip` and virtual environment support)
- **Node.js**: `v18.0.0` or higher (`v20+` recommended) & `npm` (for Option B React/Electron UI)
- **Java JDK**: `21` (required only if running Option E Spring Boot backend)
- **Hardware**: Works on CPU for Streamlit Cloud/lightweight mode; NVIDIA GPU with CUDA recommended for full neural training/inference.

---

## How to Run the Project

### Option A: Interactive Streamlit Web App (Recommended — Single Command Opens Chrome)

Start the upload-first Streamlit web interface on port `8501` and launch Chrome automatically:

1. Install Streamlit dependencies from the project root:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the app in Chrome with one command:
   ```bash
   streamlit run app.py
   ```

3. Workflow inside the app:
   - **Page 1 (`1. Upload Dataset`):** Upload `.csv`, `.pdf`, `.txt`, or `.json` files (or pick a sample consultation / open the `10,691`-cluster corpus), then click **Process & View Structured Requirements**.
   - **Page 2 (`2. Structured Output & Explorer`):** Filter structured requirements by domain/priority, inspect triggered audit signals, and download results via **Download Structured JSON** or **Download CSV**.

#### Hosting Online (`share.streamlit.io` or Docker)
- **Streamlit Community Cloud:** Push the repository to GitHub (`ShivangMangal/SPHERE`, branch `main`), sign in at [share.streamlit.io](https://share.streamlit.io/), set **Main file path** to `app.py`, and click **Deploy**.
- **Docker (Render / Railway / Cloud VM):**
  ```bash
  docker build -t sphere-app .
  docker run -p 8501:8501 sphere-app
  ```

---

### Option B: React / Electron Frontend (`SPHERE_Codebase/Frontend`)

The React web/desktop interface visualizes extracted requirements and cluster priorities from `mockData.json`.

1. Navigate to the Frontend directory:
   ```bash
   cd SPHERE_Codebase/Frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the Vite dev server directly in Chrome:
   ```bash
   npm run dev -- --open
   ```

*(Optional) To launch as a standalone desktop app via Electron:*
```bash
npm run electron:dev
```

---

### Option C: Python NLP Pipeline & End-to-End Inference (`SPHERE_Codebase/Model`)

Run the full neural ML pipeline to process raw text through DistilBERT screening, transformer NER, UMAP/HDBSCAN clustering, priority arbitration, and T5-small synthesis.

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

3. Install model dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the end-to-end validation script:
   ```bash
   python run_e2e_validation.py
   ```

---

### Option D: Run Full Model Evaluation Benchmarks

To reproduce the exact empirical evaluation metrics reported in the capstone report:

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

### Option E: Spring Boot Enterprise Backend (Optional Service)

The Spring Boot backend exposes REST endpoints for Jira/Slack ingestion, OAuth2, and MongoDB persistence.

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

3. The HTTPS API connector runs on:
   ```
   https://localhost:8443
   ```

---

## Documentation & Research Artifacts

Detailed project deliverables and research documentation are stored locally:

- **[Capstone Project Report PDF](Documents%20%26%20PPT/SPHERE_Project_Report.pdf)**: Complete UPES B.Tech capstone report covering methodology, verified benchmarks, diagrams, and core codebase.
- **[Introduction & Methodology](Copuright%20%26%20Research%20Paper/Introduction_Methodology.docx)**: Formal problem formulation, mathematical models, and pipeline definitions.
- **[System Architecture](Copuright%20%26%20Research%20Paper/SPHERE_Architecture.docx)**: Architecture design, data contracts, and triage modules.
- **[Research Gaps & Prior Art](Copuright%20%26%20Research%20Paper/SPHERE_Research_Gaps.docx)**: Comparative analysis against prior NLP4RE and civil NLP literature.
- **[Research Paper](Copuright%20%26%20Research%20Paper/SPHERE_Research_Paper.docx)**: Full research manuscript and citations (`[1]`–`[19]`).

---

## Authors & Acknowledgments

- **Authors**: Shivang Mangal & Devanshi Jain
- **Project Mentors**: Dr. Madhuben Sharma & Dr. Dharmendra Kumar Gupta
- **Institution**: UPES, Dehradun
- **Domain**: Natural Language Processing, Requirements Engineering, Sustainable Civil Infrastructure
