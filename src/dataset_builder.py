import pandas as pd
import numpy as np
import logging
import random
from sklearn.model_selection import GroupShuffleSplit

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymDatasetBuilder:
    """
    Генератор ML-датасетів для навчання та тестування.
    Забезпечує Group Split (за geonameid) для уникнення Data Leakage.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        random.seed(random_state)
        np.random.seed(random_state)

    def _inject_hardcore_noise(self, text: str) -> str:
        """
        Генерує складні одруки для тестового датасету (емуляція реальних користувачів).
        """
        if len(text) < 4:
            return text
            
        text = text.lower()
        noise_type = random.choice(['drop_vowel', 'keyboard_typo', 'double_char'])
        
        if noise_type == 'drop_vowel':
            # Видаляємо випадкову голосну (Харків -> Харкв)
            vowels = [i for i, c in enumerate(text) if c in 'аеєиіїоуюяaeiou']
            if vowels:
                idx = random.choice(vowels)
                return text[:idx] + text[idx+1:]
                
        elif noise_type == 'keyboard_typo':
            # Заміна на сусідню клавішу (ЙЦУКЕН) - спрощена логіка
            typo_map = {'о': 'п', 'а': 'п', 'і': 'в', 'к': 'е', 'м': 'и', 'e': 'r', 'a': 's'}
            chars = list(text)
            for i, c in enumerate(chars):
                if c in typo_map and random.random() > 0.5:
                    chars[i] = typo_map[c]
                    break
            return "".join(chars)
            
        elif noise_type == 'double_char':
            # Подвоєння випадкової літери (Одеса -> Одесса)
            idx = random.randint(0, len(text) - 1)
            return text[:idx] + text[idx] + text[idx:]
            
        return text

    def create_splits(self, df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15) -> tuple:
        """
        Розбиває датасет на Train/Val/Test за geonameid.
        """
        logger.info("Починаємо Group Split за geonameid...")
        
        # 1. Відділяємо Test
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=self.random_state)
        train_val_idx, test_idx = next(gss_test.split(df, groups=df['geonameid']))
        
        train_val_df = df.iloc[train_val_idx].copy()
        test_df = df.iloc[test_idx].copy()
        
        # 2. З того, що лишилося (Train+Val), відділяємо Val
        # Перераховуємо відсоток для Val (наприклад, 15% від 100% це ~17.6% від 85%)
        adjusted_val_size = val_size / (1.0 - test_size)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val_size, random_state=self.random_state)
        
        train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df['geonameid']))
        
        train_df = train_val_df.iloc[train_idx].copy()
        val_df = train_val_df.iloc[val_idx].copy()
        
        logger.info(f"Розміри: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        return train_df, val_df, test_df

    def prepare_test_queries(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Бере тестовий набір і генерує "брудні" запити для перевірки моделей.
        """
        logger.info("Генерація хардкорного шуму для Test set...")
        # Залишаємо лише канонічні та альтернативні назви як базу для створення помилок
        base_test = test_df[test_df['source'].isin(['canonical', 'geonames_alt'])].copy()
        
        queries = []
        for _, row in base_test.iterrows():
            clean_name = row['surface_form']
            geo_id = row['geonameid']
            
            # Додаємо оригінал
            queries.append({"query": clean_name, "expected_id": geo_id, "difficulty": "easy"})
            
            # Додаємо шумну версію
            noisy_name = self._inject_hardcore_noise(clean_name)
            if noisy_name != clean_name:
                queries.append({"query": noisy_name, "expected_id": geo_id, "difficulty": "hard"})
                
        test_queries_df = pd.DataFrame(queries).drop_duplicates(subset=['query', 'expected_id'])
        logger.info(f"Згенеровано {len(test_queries_df)} тестових запитів (Queries).")
        return test_queries_df