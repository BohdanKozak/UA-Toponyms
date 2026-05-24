import random
import logging
import pandas as pd
from typing import List, Set

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymExpander:
    """
    Генератор синтетичних варіантів написання топонімів (Surface Forms).
    """
    def __init__(self):
        # Кастомна мапа для генерації популярних варіантів транслітерації (зокрема російсько-англійських)
        self.translit_map = {
            'а': ['a'], 'б': ['b'], 'в': ['v', 'w'], 'г': ['h', 'g'], 'ґ': ['g'],
            'д': ['d'], 'е': ['e'], 'є': ['ye', 'ie', 'e'], 'ж': ['zh', 'j'],
            'з': ['z'], 'и': ['y', 'i'], 'і': ['i'], 'ї': ['yi', 'i'], 'й': ['y', 'i', 'j'],
            'к': ['k', 'c'], 'л': ['l'], 'м': ['m'], 'н': ['n'], 'о': ['o'],
            'п': ['p'], 'р': ['r'], 'с': ['s'], 'т': ['t'], 'у': ['u'],
            'ф': ['f'], 'х': ['kh', 'h'], 'ц': ['ts', 'c', 'z'], 'ч': ['ch'],
            'ш': ['sh'], 'щ': ['shch', 'sch'], 'ь': ['', 'soft'], 'ю': ['yu', 'iu'],
            'я': ['ya', 'ia'], "'": ['']
        }
        
    def generate_translit_variants(self, text: str) -> Set[str]:
        """Генерує базові варіанти транслітерації (латиницею) для українського слова."""
        variants = {""}
        for char in text.lower():
            if char in self.translit_map:
                new_variants = set()
                for v in variants:
                    for trans_char in self.translit_map[char]:
                        new_variants.add(v + trans_char)
                variants = new_variants
            elif char.isspace() or char == '-':
                variants = {v + char for v in variants}
        
        # Залишаємо максимум 5 найімовірніших варіантів, щоб не роздувати базу
        return set(list(variants)[:5]) if variants != {""} else set()

    def generate_typos(self, text: str) -> Set[str]:
        """Генерує 1-2 популярні друкарські помилки (видалення літери, перестановка сусідніх)."""
        if len(text) < 5:
            return set()
            
        typos = set()
        text = text.lower()
        
        # 1. Пропуск випадкової літери всередині слова
        drop_idx = random.randint(1, len(text) - 2)
        typos.add(text[:drop_idx] + text[drop_idx+1:])
        
        # 2. Перестановка сусідніх літер
        swap_idx = random.randint(1, len(text) - 3)
        typos.add(text[:swap_idx] + text[swap_idx+1] + text[swap_idx] + text[swap_idx+2:])
        
        return typos

    def build_expanded_dataset(self, canonical_df: pd.DataFrame, alt_df: pd.DataFrame) -> pd.DataFrame:
        """
        Об'єднує канонічні назви, альтернативні назви та згенеровані синтетичні варіанти 
        в єдиний словник (Surface Form -> Canonical ID).
        """
        logger.info("Будуємо розширений словник")
        records = []
        
        # 1. Додаємо канонічні назви
        for _, row in canonical_df.iterrows():
            geo_id = row['geonameid']
            name = row['normalized_name']
            
            records.append({'surface_form': name, 'geonameid': geo_id, 'source': 'canonical'})
            
            # Генеруємо трансліт
            for t_var in self.generate_translit_variants(name):
                if t_var and t_var != name:
                    records.append({'surface_form': t_var, 'geonameid': geo_id, 'source': 'synthetic_translit'})
                    
            # Генеруємо одруки для міст (щоб не роздувати базу, робимо тільки для великих НП)
            if row['feature_code'] in ['PPLA', 'PPLC', 'PPLA2']: # Обласні, районні центри
                for typo in self.generate_typos(name):
                    records.append({'surface_form': typo, 'geonameid': geo_id, 'source': 'synthetic_typo'})

        # 2. Додаємо альтернативні назви з GeoNames
        for _, row in alt_df.iterrows():
            geo_id = row['geonameid']
            name = row['normalized_alt_name']
            records.append({'surface_form': name, 'geonameid': geo_id, 'source': 'geonames_alt'})
            
        # Формуємо DataFrame і видаляємо повні дублікати
        expanded_df = pd.DataFrame(records)
        expanded_df = expanded_df.drop_duplicates(subset=['surface_form', 'geonameid'])
        
        logger.info(f"Розширений словник створено. Кількість пар: {len(expanded_df)}")
        return expanded_df