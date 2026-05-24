# 🇺🇦 UA Toponyms: Entity Resolution & Normalization Pipeline

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![NLP](https://img.shields.io/badge/NLP-Entity_Resolution-orange.svg)
![Machine Learning](https://img.shields.io/badge/ML-FastText%20%7C%20TF--IDF%20%7C%20KNN-success.svg)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)

**UA Toponyms** — це високонавантажений, багатошаровий інженерний конвеєр (Pipeline) для нормалізації українських географічних назв. 

Система здатна приймати сирий неструктурований текст, знаходити в ньому згадки локацій (NER), розпізнавати друкарські помилки, обробляти історичні назви (суржик, декомунізація) та мапити їх на канонічні ідентифікатори з міжнародної бази **GeoNames** (`geonameid`).

## 🎯 Проблема, яку ми вирішуємо
Користувачі, анкети та тексти новин рідко використовують еталонні географічні назви. Ми стикаємося з:
1. **Друкарськими помилками:** *"Ммколаїв"*, *"Тернопіііль"*, *"харкв"*.
2. **Транслітерацією:** *"Kyiv"*, *"Lvov"*, *"Kyyiv"*.
3. **Історичними назвами / Суржиком:** *"Кіровоград"* (Кропивницький), *"Дніпродзержинськ"* (Кам'янське), *"Франик"* (Івано-Франківськ).
4. **Неоднозначністю (Колізіями):** В Україні існують десятки сіл з назвою *"Іванівка"*. Яке саме мається на увазі?

Цей проєкт розв'язує всі ці проблеми за допомогою багаторівневого каскадного пошуку (від швидких хеш-таблиць O(1) до глибокої векторної семантики та агентурних LLM-систем).

---

## 🏗 Архітектура проєкту (14 Етапів Розробки)

Проєкт побудований за принципом поступового ускладнення (від Data Lake до LLM Orchestration).

### Phase 1: Data Engineering & Preprocessing
* **Етап 1: Ingestion.** Автоматизоване стрімінгове завантаження дампів GeoNames (Raw Data Lake).
* **Етап 2: Cleaning Pipeline.** Фільтрація гідронімів, уніфікація апострофів, нормалізація регістру.
* **Етап 3: Linguistic Expansion.** Генерація сотень тисяч синтетичних *surface forms* (трансліт, друкарські помилки) для розширення словника.

### Phase 2: Lexical Retrieval 
* **Етап 4: O(1) Exact Match.** Надшвидкий словниковий рушій для миттєвого пошуку ідеальних збігів.
* **Етап 5: Dataset Splits.** Генерація `train/val/test` сплітів із гарантією відсутності Data Leakage для тестування ML-моделей.
* **Етап 6: TF-IDF Baseline.** Векторизація символьних n-грамів для базового нечіткого пошуку (Fuzzy Match).
* **Етап 7: Vector KNN Scaling.** Масштабування нечіткого пошуку через `NearestNeighbors` + аналіз порогу відсікання (Threshold Tuning).

### Phase 3: Advanced Disambiguation & Semantics
* **Етап 8: Spatial Blocking.** Вирішення колізій ("Іванівки") за допомогою ієрархічної фільтрації по адміністративних областях.
* **Етап 9: FastText Semantics.** Використання дистрибутивної семантики (Word Embeddings) для розпізнавання перейменувань та народних назв без лексичного збігу.
* **Етап 10: Hybrid NER.** Інтеграція `spaCy` та словникових правил (EntityRuler) для витягування сутностей із неструктурованого тексту.

### Phase 4: LLM Agents & Orchestration
* **Етап 11: LLM Resolution.** Використання генеративного ШІ (Schema-first + Repair Loop) для розв'язання надскладних та неявних контекстів (наприклад: *"столиця Галичини"* -> Львів).
* **Етап 12: Tool-grounded Agent.** Створення LLM-агента, який має доступ до наших векторних індексів, щоб "гуглити" факти і не галюцинувати.
* **Етап 13: Multi-agent Crew.** Розподіл ролей (Triager -> Extractor -> Reviewer) для гарантії достовірності даних та обробки Fallback-сценаріїв.
* **Етап 14: Stateful Flow.** Фінальний монолітний мікросервіс (Оркестратор), який об'єднує всі компоненти в єдиний керований конвеєр.

---

## 📂 Структура репозиторію

```text
project_root/
├── data/
│   ├── raw/                 # Сирі архіви з GeoNames
│   ├── processed_v2/        # Очищені та розширені словники
│   ├── splits/              # Набори для тестування (Train/Test)
│   └── logs/                # Логи виконання Агентів та Flow
├── models/                  # Директорія для NLP моделей (напр., cc.uk.300.bin)
├── src/                     # Source-код ядра системи
│   ├── ingestion.py
│   ├── cleaner.py
│   ├── linguistics.py
│   ├── exact_matcher.py
│   ├── vector_indexer.py
│   ├── semantic_matcher.py
│   ├── ner_extractor.py
│   ├── llm_resolver.py
│   ├── agent.py
│   ├── crew.py
│   └── flow_orchestrator.py
├── notebooks/               # Jupyter-ноутбуки з демонстрацією кожного з 14 етапів
├── requirements.txt         # Залежності
└── README.md
```
## 🚀 Встановлення та запуск

### 1. Клонування репозиторію та створення віртуального середовища

```bash
git clone https://github.com/your-username/ua-toponyms-resolution.git
cd ua-toponyms-resolution

python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2. Встановлення залежностей

```bash
pip install -r requirements.txt

python -m spacy download uk_core_news_sm
```

### 3. Завантаження моделі FastText (для Етапу 9)

Для роботи семантичного рушія необхідно завантажити українську модель `cc.uk.300.bin`
(через скрипт у `notebooks/09_fasttext_semantics.ipynb` або вручну з сайту FastText)
і помістити її в папку `models/`.

### 4. Запуск пайплайну

Найкращий спосіб ознайомитись із проєктом — послідовно запускати ноутбуки
в папці `notebooks/`, починаючи з:

```text
01_data_ingestion.ipynb
```

---

## 🛠 Приклад використання (The Ultimate Flow)

Фінальний оркестратор (Етап 14) дозволяє обробляти складні запити
в кілька рядків коду:

```python
from src.exact_matcher import ExactMatcher
from src.vector_indexer import FastVectorIndexer
from src.agent import ToponymAgent
from src.flow_orchestrator import ToponymFlow

# 1. Ініціалізація індексів
exact_matcher = ExactMatcher(
    "data/processed_v2/surface_forms_dataset.csv",
    "data/processed_v2/canonical_toponyms.csv"
)

vector_indexer = FastVectorIndexer(
    "data/processed_v2/surface_forms_dataset.csv",
    "data/processed_v2/canonical_toponyms.csv"
)

agent = ToponymAgent(exact_matcher, vector_indexer)

# 2. Запуск Orchestrator Flow
flow = ToponymFlow(exact_matcher, vector_indexer, agent)

# Тестуємо складний одрук
result = flow.run("Кроппивницьий")

print(result)

# Output:
# {
#     'success': True,
#     'query': 'Кроппивницьий',
#     'canonical_name': 'Кропивницький',
#     'geonameid': 705135,
#     'resolved_by': 'vector_match_success'
# }
```

---

## 📊 Джерела даних

- GeoNames Database — відкрита міжнародна географічна база даних
  (`UA.txt`, `alternateNames.txt`).

## ✍️ Автор

Проєкт розроблено в рамках дослідження сучасних методів
Entity Resolution, NLP та розробки Multi-agent систем.