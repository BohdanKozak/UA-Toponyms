import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict, Any, List
import gensim
from gensim.models.fasttext import load_facebook_model
from sklearn.metrics.pairwise import cosine_similarity
from src.cleaner import ToponymCleaner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SemanticToponymMatcher:
    """
    Семантичний пошук топонімів за допомогою векторів FastText.
    Вирішує проблеми перейменувань (декомунізація) та народних назв.
    """
    def __init__(self, canonical_path: str, fasttext_model_path: str):
        self.cleaner = ToponymCleaner()
        
        logger.info("Завантаження FastText моделі")
        # У Production ми використовуємо стиснені (quantized) моделі або вивантажуємо вектори у FAISS
        try:
            self.model = load_facebook_model(fasttext_model_path)
            logger.info("FastText модель успішно завантажено.")
        except Exception as e:
            logger.error(f"Помилка завантаження моделі: {e}. Переконайтеся, що файл існує.")
            self.model = None

        logger.info("Підготовка канонічної бази векторів")
        can_df = pd.read_csv(canonical_path, dtype={'geonameid': 'Int64'})
        # Беремо лише великі міста для оптимізації (сільські назви FastText знає гірше)
        self.can_df = can_df[can_df['feature_code'].isin(['PPLC', 'PPLA', 'PPLA2', 'PPLA3'])].reset_index(drop=True)
        
        self.canonical_db = self.can_df.set_index('geonameid').to_dict(orient='index')
        
        # Обчислюємо ембединги для всіх канонічних назв
        if self.model:
            self.canonical_vectors = np.array([
                self._get_word_vector(name) for name in self.can_df['normalized_name']
            ])
            logger.info(f"Створено матрицю семантичних векторів розміром: {self.canonical_vectors.shape}")

    def _get_word_vector(self, text: str) -> np.ndarray:
        """Отримує вектор тексту. Якщо слів декілька — усереднює їх."""
        words = text.split()
        if not words:
            return np.zeros(self.model.vector_size)
        
        vectors = [self.model.wv[w] for w in words if w in self.model.wv.key_to_index]
        if not vectors:
            # FastText може генерувати вектори для OOV (Out of Vocabulary) слів через n-grams
            vectors = [self.model.wv.get_vector(w) for w in words]
            
        return np.mean(vectors, axis=0)

    def match(self, query: str, top_k: int = 1, threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Шукає канонічну назву за семантичною близькістю."""
        if not self.model:
            return []
            
        normalized_query = self.cleaner.normalize_text(query)
        if not normalized_query:
            return []
            
        query_vec = self._get_word_vector(normalized_query).reshape(1, -1)
        
        # Порівнюємо семантику запиту з семантикою канонічних міст
        similarities = cosine_similarity(query_vec, self.canonical_vectors).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score < threshold:
                continue
                
            geonameid = self.can_df.iloc[idx]['geonameid']
            meta = self.canonical_db.get(geonameid, {})
            
            results.append({
                "match_type": "semantic_fasttext",
                "similarity_score": round(score, 3),
                "original_query": query,
                "geonameid": geonameid,
                "canonical_name": meta.get("name"),
                "admin1_code": meta.get("admin1_code")
            })
            
        return results