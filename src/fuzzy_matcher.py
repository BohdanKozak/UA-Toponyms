import pandas as pd
import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional, Dict, Any, List
from src.cleaner import ToponymCleaner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TfidfFuzzyMatcher:
    """
    Нечіткий пошук топонімів за допомогою TF-IDF на символьних n-грамах.
    Використовується як Baseline/Fallback, коли Exact Match не дає результату.
    """
    def __init__(self, surface_forms_path: str, canonical_path: str):
        self.cleaner = ToponymCleaner()
        
        logger.info("Ініціалізація TF-IDF Matcher...")
        # Завантажуємо дані
        self.sf_df = pd.read_csv(surface_forms_path, dtype={'geonameid': 'Int64'})
        self.sf_df = self.sf_df.drop_duplicates(subset=['surface_form']).reset_index(drop=True)
        
        can_df = pd.read_csv(canonical_path, dtype={'geonameid': 'Int64'}).set_index('geonameid')
        self.canonical_db = can_df.to_dict(orient='index')
        
        # Налаштовуємо TF-IDF (символьні n-грами від 2 до 4 літер)
        # char_wb гарантує, що n-грами не перетинають межі слів
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), lowercase=True)
        
        logger.info("Векторизація словника")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.sf_df['surface_form'].astype(str))
        logger.info(f"Матриця готова. Розмірність: {self.tfidf_matrix.shape}")

    def match(self, query: str, top_k: int = 1, threshold: float = 0.4) -> List[Dict[str, Any]]:
        """
        Знаходить top_k найбільш схожих топонімів.
        Якщо схожість менша за threshold, вважаємо, що збігів немає.
        """
        normalized_query = self.cleaner.normalize_text(query)
        if not normalized_query:
            return []
            
        # Векторизуємо запит
        query_vec = self.vectorizer.transform([normalized_query])
        
        # Обчислюємо косинусну відстань між запитом та всією базою
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Знаходимо індекси найкращих збігів
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score < threshold:
                continue
                
            matched_surface_form = self.sf_df.iloc[idx]['surface_form']
            geonameid = self.sf_df.iloc[idx]['geonameid']
            meta = self.canonical_db.get(geonameid, {})
            
            results.append({
                "match_type": "fuzzy_tfidf",
                "similarity_score": round(score, 3),
                "original_query": query,
                "matched_form": matched_surface_form,
                "geonameid": geonameid,
                "canonical_name": meta.get("name"),
                "latitude": meta.get("latitude"),
                "longitude": meta.get("longitude"),
                "feature_class": meta.get("feature_class")
            })
            
        return results