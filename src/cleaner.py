import pandas as pd
import re
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymCleaner:
    """
    Пайплайн очищення та нормалізації бази топонімів.
    """
    def __init__(self):
        # Патерн для уніфікації українських та типографських апострофів
        self.apostrophe_pattern = re.compile(r"['`’‘]")
        # Патерн для видалення множинних пробілів
        self.spaces_pattern = re.compile(r"\s+")

    def normalize_text(self, text: str) -> str:
        """Базова нормалізація тексту для співставлення (O(1) Exact Match)."""
        if pd.isna(text):
            return ""
        text = str(text)
        text = self.apostrophe_pattern.sub("'", text) # Уніфікуємо апостроф
        text = self.spaces_pattern.sub(" ", text).strip() # Забираємо зайві пробіли
        return text.lower() # Приводимо до нижнього регістру для пошуку

    def clean_canonical_toponyms(self, ua_df: pd.DataFrame) -> pd.DataFrame:
        """Фільтрація головної бази (відкидаємо річки, зупинки тощо)."""
        logger.info(f"Початковий розмір бази: {len(ua_df)}")
        
        # P = Populated Places (міста, села), A = Administrative (області, райони)
        valid_classes = ['P', 'A']
        filtered_df = ua_df[ua_df['feature_class'].isin(valid_classes)].copy()
        
        # Створюємо колонку для пошуку (оригінальну 'name' лишаємо для красивого виводу)
        filtered_df['normalized_name'] = filtered_df['name'].apply(self.normalize_text)
        
        logger.info(f"Розмір після залишення лише міст/сіл/областей (P, A): {len(filtered_df)}")
        return filtered_df

    def clean_alternate_names(self, alt_df: pd.DataFrame, valid_geoname_ids: set) -> pd.DataFrame:
        """Очистка альтернативних назв (відкидаємо Вікідані та технічні лінки)."""
        logger.info(f"Початковий розмір альтернативних назв: {len(alt_df)}")
        
        # 1. Залишаємо лише ті ID, які пройшли фільтр (P, A)
        filtered_alt = alt_df[alt_df['geonameid'].isin(valid_geoname_ids)].copy()
        
        # 2. Відкидаємо нерелевантні технічні типи (посилання, поштові індекси)
        invalid_langs = ['wkdt', 'link', 'post', 'faac']
        filtered_alt = filtered_alt[~filtered_alt['isolanguage'].isin(invalid_langs)]
        
        # 3. Нормалізуємо текст
        filtered_alt['normalized_alt_name'] = filtered_alt['alternate_name'].apply(self.normalize_text)
        
        # 4. Відкидаємо порожні
        filtered_alt = filtered_alt[filtered_alt['normalized_alt_name'] != ""]
        
        logger.info(f"Розмір після очистки 'сміттєвих' типів та сиріт: {len(filtered_alt)}")
        return filtered_alt