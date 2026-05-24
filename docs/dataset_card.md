# Dataset Card: UA Toponyms Normalized

## 1. Загальна інформація (Dataset Overview)

Цей набір даних є еволюційним продуктом пайплайну нормалізації українських географічних назв. Базовим джерелом є міжнародна база просторових даних GeoNames, проте сирі дані пройшли глибоку фільтрацію, очищення та масштабне синтетичне розширення.

Датасет оптимізовано для задач Entity Resolution, Named Entity Recognition (NER) та навчання векторних моделей (Embeddings).

---

## 2. Еволюція даних по етапах пайплайну

### Етап 1 (Raw Ingestion)
Завантаження сирих дампів UA.txt та alternateNames.txt. Об'єм: понад 400 000 записів.

### Етап 2 (Cleaning & Filtering)
- Видалення нерелевантних класів
- Залишено лише P (населені пункти) та A (адміністративні одиниці)
- Уніфікація апострофів

### Етап 3 (Linguistic Expansion)
Синтетична генерація surface_forms:
- друкарські помилки
- суржик
- абревіатури
- історичні назви

### Етап 5 (Train/Val/Test Splits)
Stratified Split по geonameid для уникнення data leakage.

### Етап 8 (Hierarchical Context)
Додавання admin1_code для disambiguation.

---

## 3. Структура фінальних даних (processed_v2)

- canonical_toponyms.csv:
  - geonameid
  - canonical_name
  - latitude
  - longitude
  - feature_class
  - admin1_code

- surface_forms_dataset.csv:
  - surface_form → geonameid (N:1 mapping)

---

## 4. Обмеження

FastText має bias у бік великих міст через Wikipedia corpus.
Малі села представлені менш точно.