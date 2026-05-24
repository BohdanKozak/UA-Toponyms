# ML Evaluation & Metrics Methodology

## 1. Підхід до тестування

Використовується test_queries.csv:
- clean queries
- noisy queries
- hard cases

---

## 2. Метрики

### Exact Match Accuracy
O(1) dictionary success rate.

### Fuzzy Precision@1
Якість KNN retrieval.

### Threshold Tuning
- range: 0.2 – 0.8
- optimal: ~0.4–0.5

Баланс між recall і false positives.

---

## 3. Agentic Evaluation

### Tool Selection Accuracy
Чи правильний інструмент обрав агент.

### Hallucination Catch Rate
Скільки помилок LLM зловив Reviewer.

---

## 4. Observability

- tool_logs → поведінка агента
- crew_logs → якість LLM взаємодії

Гарантує стабільність системи навіть з генеративними компонентами.