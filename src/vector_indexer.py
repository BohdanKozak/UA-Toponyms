import pandas as pd
import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from typing import Optional, Dict, Any, List
from src.cleaner import ToponymCleaner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FastVectorIndexer:
    """
    Масштабований векторний пошук для топонімів.
    Використовує NearestNeighbors для швидкого знаходження найближчих TF-IDF векторів.
    """
    def __init__(self, surface_forms_path: str, canonical_path: str):
        self.cleaner = ToponymCleaner()
        
        logger.info("Ініціалізація Fast Vector Indexer")
        self.sf_df = pd.read_csv(surface_forms_path, dtype={'geonameid': 'Int64'})
        self.sf_df = self.sf_df.drop_duplicates(subset=['surface_form']).reset_index(drop=True)
        
        can_df = pd.read_csv(canonical_path, dtype={'geonameid': 'Int64'}).set_index('geonameid')
        self.canonical_db = can_df.to_dict(orient='index')
        
        # 1. Створюємо TF-IDF матрицю (Char N-grams 2-4)
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), lowercase=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.sf_df['surface_form'].astype(str))
        
        # 2. Навчаємо KNN-індекс для миттєвого пошуку
        # metric='cosine' гарантує, що ми шукаємо за косинусною подібністю
        # n_jobs=-1 дозволяє використовувати всі ядра процесора
        logger.info("Будуємо NearestNeighbors індекс")
        self.index = NearestNeighbors(n_neighbors=5, metric='cosine', n_jobs=-1)
        self.index.fit(self.tfidf_matrix)
        logger.info("Індекс готовий до роботи.")

    def match(self, query: str, top_k: int = 1, threshold_distance: float = 0.5) -> List[Dict[str, Any]]:
        """
        Знаходить top_k найближчих топонімів.
        threshold_distance: максимально допустима косинусна відстань (чим менше, тим суворіше).
        """
        normalized_query = self.cleaner.normalize_text(query)
        if not normalized_query:
            return []
            
        # Векторизація запиту
        query_vec = self.vectorizer.transform([normalized_query])
        
        # Швидкий пошук по індексу
        # kneighbors повертає ВІДСТАНЬ (1 - cosine_similarity), тому менше = краще
        distances, indices = self.index.kneighbors(query_vec, n_neighbors=top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if dist > threshold_distance:
                continue # Відкидаємо результати, які занадто далекі від запиту
                
            matched_form = self.sf_df.iloc[idx]['surface_form']
            geonameid = self.sf_df.iloc[idx]['geonameid']
            meta = self.canonical_db.get(geonameid, {})
            
            # Переводимо distance назад у similarity (0-100%)
            similarity_score = 1.0 - dist
            
            results.append({
                "match_type": "vector_knn",
                "similarity_score": round(similarity_score, 3),
                "distance": round(dist, 3),
                "original_query": query,
                "matched_form": matched_form,
                "geonameid": geonameid,
                "canonical_name": meta.get("name"),
                "feature_class": meta.get("feature_class"),
                "admin1_code": meta.get("admin1_code")
            })
            
        return results