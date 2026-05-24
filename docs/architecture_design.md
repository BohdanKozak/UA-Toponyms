# System Architecture & Topology

## 1. Cascade Pipeline

Запит проходить через рівні складності:
fast → fuzzy → semantic → LLM fallback

---

## 2. Компоненти системи

### Orchestrator
Керує станом pipeline.

### Lexical Engines
- ExactMatcher (O(1))
- TF-IDF + KNN fuzzy search

### Semantic Engines
- FastText embeddings
- cosine similarity

### NLP Layer
- spaCy
- EntityRuler

### Agentic Layer
- LLM Crew (Triager → Extractor → Reviewer)
- Tool-grounded reasoning

---

## 3. Data Flow

Raw Text → NER → Surface Forms → Orchestrator →

- exact hit → return GeoJSON  
- fuzzy hit → return GeoJSON  
- semantic hit → return GeoJSON  
- else → LLM agent pipeline