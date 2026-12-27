"""
structurer.py - Requirement Structuring (CIVIL ENGINEERING VERSION)
=========================================
Converts raw NER-enriched requirement dicts into structured format
with explicit STAKEHOLDER, INFRASTRUCTURE, and METRIC separation.
"""

from typing import Any
import re

class RequirementStructurer:
    """
    Convert NER-enriched civil requirements into structured format.
    """

    def structure(self, requirement: dict[str, Any]) -> dict[str, Any]:
        grouped = requirement.get("grouped", {})
        sentence = requirement.get("sentence", "")

        # Extract civil entities
        stakeholders = self._cleanup_spans(grouped.get("STAKEHOLDER", []))
        infrastructures = self._cleanup_spans(grouped.get("INFRASTRUCTURE", []))
        metrics = self._cleanup_spans(grouped.get("METRIC", []))

        # Determine the specific civil category
        req_type = self._classify_civil_type(sentence, infrastructures, metrics)

        # Build structured representation
        structured = {
            "stakeholders": stakeholders,
            "infrastructures": infrastructures,
            "metrics": metrics,
            "requirement_type": req_type,
            "structured_statement": self._build_statement(
                stakeholders, infrastructures, metrics
            ),
        }

        requirement["structured"] = structured
        return requirement

    @staticmethod
    def _classify_civil_type(sentence: str, infrastructures: list[str], metrics: list[str]) -> str:
        """
        Categorize the requirement across five civil & environmental domains
        using boundary-aware civil taxonomy triggers and dominant signal scoring.
        """
        text = (sentence + " " + " ".join(infrastructures) + " " + " ".join(metrics)).lower()

        domain_patterns = {
            "Environmental": (
                r"\b(carbon|emissions?|co2|ghg|greenhouse\s+gas|pollut\w*|air\s+quality|"
                r"water\w*|wastewater|sewage|flood\w*|river\w*|marine|ocean\w*|ecosystem\w*|"
                r"biodiversity|pollinator\w*|wildlife|habitat\w*|soil\w*|forest\w*|nature|"
                r"climate|microplastic\w*|nitrate\w*|phosphate\w*|ecological|agricultur\w*|"
                r"farmland|aquaculture|biofuel\w*|animal\s+welfare|pesticide\s+use)\b"
            ),
            "Sustainability": (
                r"\b(sustainab\w*|renewable\w*|solar|wind\s+(?:power|energy)|green\s+(?:deal|transition|energy|hydrogen)|"
                r"energy\s+efficiency|energy\s+saving\w*|electricity|power\s+grid|recycl\w*|circular\s+economy|"
                r"waste\s+(?:management|reduction|treatment)|packaging|hydrogen|decarboni\w*|"
                r"zero[- ]carbon|net[- ]zero|end[- ]of[- ]life|ecodesign|repairab\w*|sdg)\b"
            ),
            "Public Health": (
                r"\b(health\w*|safety|hospital\w*|clinic\w*|patient\w*|disease\w*|death\w*|fatal\w*|"
                r"danger\w*|endanger\w*|complication\w*|medical|medicine\w*|clinical|endocrine|edcs?|"
                r"biocid\w*|pesticid\w*|toxic\w*|chemical\w*|contaminant\w*|carcinogen\w*|"
                r"sanitation|hygiene|hazard\w*|antimicrobial|food\s+safety|human\s+exposure)\b"
            ),
            "Transportation & Mobility": (
                r"\b(transit|traffic|highway\w*|roads?|rail\w*|trains?|bus(?:es)?|coach(?:es)?|"
                r"transport\w*|congestion|airport\w*|aviation|airline\w*|flight\w*|passenger\w*|"
                r"maritime|ports?|seaport\w*|vessel\w*|shipping|freight|wagon\w*|vehicle\w*|"
                r"toll\w*|mobility|commuter\w*|charging\s+(?:station|point|infrastructure)|rde)\b"
            ),
        }

        scores: dict[str, int] = {}
        for domain, pat in domain_patterns.items():
            hits = re.findall(pat, text)
            if hits:
                scores[domain] = len(hits)

        if not scores:
            return "General Urban Planning"

        # Deterministic tie-break order preserves civil priority specificity
        priority_order = [
            "Public Health",
            "Transportation & Mobility",
            "Environmental",
            "Sustainability",
        ]
        best_score = max(scores.values())
        for domain in priority_order:
            if scores.get(domain) == best_score:
                return domain
        return "General Urban Planning"

    @staticmethod
    def _cleanup_spans(spans: list[str]) -> list[str]:
        """Edge-only trims."""
        cleaned = []
        for span in spans:
            original = span.strip()
            # Trim trailing prepositions/punctuation
            span = re.sub(r"[\s,;:!?.]+$", "", original)
            span = re.sub(r"^(the|a|an)\s+", "", span, flags=re.IGNORECASE)
            cleaned.append(span.strip())
        return cleaned

    def structure_all(
        self,
        requirements: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [self.structure(r) for r in requirements]

    def structure_clusters(
        self,
        clusters: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        for cluster in clusters:
            cluster["requirements"] = self.structure_all(
                cluster["requirements"]
            )
        return clusters

    @staticmethod
    def _build_statement(
        stakeholders: list[str],
        infrastructures: list[str],
        metrics: list[str],
    ) -> str:
        """
        Build a canonical civil engineering statement.
        """
        parts = []

        if stakeholders:
            parts.append(stakeholders[0].capitalize())
        else:
            parts.append("The community")

        parts.append("demands focus on")

        if infrastructures:
            parts.append(", ".join(infrastructures))
        else:
            parts.append("public infrastructure")

        if metrics:
            parts.append(f"with key metrics: {', '.join(metrics)}")

        statement = " ".join(parts)
        if not statement.endswith("."):
            statement += "."
        return statement

    @staticmethod
    def refine_domains_semantic(
        sentences: list[str],
        current_domains: list[str],
        embedder: Any = None,
        min_sim: float = 0.19,
        margin: float = 0.005,
    ) -> list[str]:
        """
        Use SBERT semantic prototypes on remaining General Urban Planning (DOM-01)
        items so domain routing goes beyond exact keyword triggers without extra VRAM.
        """
        fallback_indices = [
            i for i, d in enumerate(current_domains) if d == "General Urban Planning"
        ]
        if not fallback_indices:
            return list(current_domains)

        if embedder is None:
            from clustering.embeddings import SentenceEmbedder
            embedder = SentenceEmbedder()

        import numpy as np

        prototypes = {
            "General Urban Planning": (
                "General municipal administration, financial market regulation, company compliance, "
                "reporting obligations, legal definitions, cross-sector governance, and procedural timelines."
            ),
            "Environmental": (
                "Environmental conservation, rivers, flood risk, water quality, biodiversity loss, "
                "pollinators, soil protection, forestry, marine habitats, air pollution, and climate action."
            ),
            "Public Health": (
                "Human health safety, hospitals, clinical safety, toxic chemicals, pesticides, "
                "endocrine disruptors, food contamination, sanitation, and public hazard prevention."
            ),
            "Transportation & Mobility": (
                "Railways, roads, highways, bridges, airports, airlines, public transit buses, "
                "freight logistics, ports, maritime shipping, vehicles, and passenger mobility."
            ),
            "Sustainability": (
                "Renewable solar and wind energy, electricity grid efficiency, circular economy, "
                "plastic recycling, waste reduction, clean hydrogen, and long-term resource sustainability."
            ),
        }

        proto_labels = list(prototypes.keys())
        proto_embs = embedder.encode([prototypes[k] for k in proto_labels])
        proto_embs = proto_embs / np.maximum(np.linalg.norm(proto_embs, axis=1, keepdims=True), 1e-12)

        sub_sents = [sentences[i] for i in fallback_indices]
        sub_embs = embedder.encode(sub_sents)
        sub_embs = sub_embs / np.maximum(np.linalg.norm(sub_embs, axis=1, keepdims=True), 1e-12)

        sims = sub_embs @ proto_embs.T
        updated = list(current_domains)
        gen_idx = 0
        for row_idx, orig_idx in enumerate(fallback_indices):
            row_scores = sims[row_idx]
            best_idx = int(np.argmax(row_scores))
            if best_idx != gen_idx and row_scores[best_idx] >= min_sim and (row_scores[best_idx] - row_scores[gen_idx]) >= margin:
                updated[orig_idx] = proto_labels[best_idx]
        return updated
