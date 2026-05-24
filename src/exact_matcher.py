import pandas as pd
import logging
from typing import Optional, Dict, Any
from src.cleaner import ToponymCleaner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ExactMatcher:
    """
    O(1) Пошуковий рушій для нормалізації топонімів.
    Використовує хеш-таблиці для миттєвого мапінгу Surface Form -> Canonical Metadata.
    """
    def __init__(self, surface_forms_path: str, canonical_path: str):
        self.cleaner = ToponymCleaner()
        self._load_data(surface_forms_path, canonical_path)
        
    def _load_data(self, surface_forms_path: str, canonical_path: str):
        logger.info("Завантаження словників у пам'ять (RAM)")
        
        # 1. Завантажуємо мапінг (Surface Form -> ID)
        sf_df = pd.read_csv(surface_forms_path, dtype={'geonameid': 'Int64'})
        # У разі повних дублікатів імен (колізій) поки що залишаємо перше входження. 
        # (Проблему колізій вирішуватимемо на етапі 8 - Disambiguation)
        sf_df = sf_df.drop_duplicates(subset=['surface_form']) 
        
        # Будуємо O(1) словник: {'київ': 703448, 'kiev': 703448, ...}
        self.mapping = dict(zip(sf_df['surface_form'].astype(str), sf_df['geonameid']))
        
        # 2. Завантажуємо канонічну базу для видачі метаданих (ID -> Metadata)
        can_df = pd.read_csv(canonical_path, dtype={'geonameid': 'Int64'})
        can_df = can_df.set_index('geonameid')
        self.canonical_db = can_df.to_dict(orient='index')
        
        logger.info(f"Завантажено {len(self.mapping)} поверхневих форм та {len(self.canonical_db)} канонічних об'єктів.")

    def match(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Шукає топонім. Повертає канонічні дані, якщо знайдено, або None.
        """
        # 1. Нормалізуємо запит користувача тим самим пайплайном, що й базу
        normalized_query = self.cleaner.normalize_text(query)
        
        if not normalized_query:
            return None
            
        # 2. O(1) пошук у словнику
        geonameid = self.mapping.get(normalized_query)
        
        if geonameid:
            # 3. Витягуємо еталонні дані (Canonical Metadata)
            meta = self.canonical_db.get(geonameid, {})
            return {
                "match_type": "exact",
                "original_query": query,
                "normalized_query": normalized_query,
                "geonameid": geonameid,
                "canonical_name": meta.get("name"),
                "latitude": meta.get("latitude"),
                "longitude": meta.get("longitude"),
                "feature_class": meta.get("feature_class"),
                "population": meta.get("population")
            }
            
        # Якщо нічого не знайдено — повертаємо None (перехід до наступних етапів)
        return None