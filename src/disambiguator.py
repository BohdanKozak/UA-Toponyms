import logging
from typing import Optional, Dict, Any, List
from src.vector_indexer import FastVectorIndexer
from src.cleaner import ToponymCleaner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymDisambiguator:
    """
    Вирішувач неоднозначностей (Disambiguator).
    Використовує контекст (наприклад, область) для фільтрації кандидатів.
    """
    def __init__(self, indexer: FastVectorIndexer):
        self.indexer = indexer
        self.cleaner = ToponymCleaner()
        
        # Спрощений мапінг GeoNames admin1_code для областей України
        # У реальному Production цей словник також генерується автоматично з бази
        self.admin1_map = {
            '01': 'черкаська', '02': 'чернігівська', '03': 'чернівецька', 
            '04': 'дніпропетровська', '05': 'донецька', '06': 'івано-франківська',
            '07': 'харківська', '08': 'херсонська', '09': 'хмельницька',
            '10': 'кіровоградська', '11': 'київ', '12': 'київська',
            '13': 'луганська', '14': 'львівська', '15': 'миколаївська',
            '16': 'одеська', '17': 'полтавська', '18': 'рівненська',
            '19': 'севастополь', '20': 'сумська', '21': 'тернопільська',
            '22': 'закарпатська', '23': 'вінницька', '24': 'волинська',
            '25': 'запорізька', '26': 'житомирська', '43': 'крим'
        }

    def resolve(self, query: str, context_region: Optional[str] = None, top_k_candidates: int = 50) -> List[Dict[str, Any]]:
        """
        Знаходить топонім з урахуванням регіонального контексту.
        """
        # 1. Отримуємо розширений пул кандидатів (щоб захопити всі "Іванівки")
        candidates = self.indexer.match(query, top_k=top_k_candidates, threshold_distance=0.4)
        
        if not candidates:
            return []

        # Якщо контекст не передано, повертаємо найкращий збіг (сортування за населенням або просто Score)
        if not context_region:
            return [candidates[0]]

        # 2. Нормалізуємо контекст (наприклад, "Львівська обл." -> "львівська")
        clean_context = self.cleaner.normalize_text(context_region)
        
        # 3. Фільтруємо кандидатів (Spatial / Hierarchical Blocking)
        filtered_candidates = []
        for cand in candidates:
            admin_code = cand.get('admin1_code')
            if not admin_code:
                continue
                
            region_name = self.admin1_map.get(admin_code, "")
            
            # Якщо нормалізований контекст міститься в назві області (або навпаки)
            if clean_context in region_name or region_name in clean_context:
                filtered_candidates.append(cand)

        # 4. Повертаємо відфільтровані результати або оригінальні, якщо фільтр відсіяв усе
        if filtered_candidates:
            # Сортуємо за score, хоча вони вже мають бути відсортовані
            return sorted(filtered_candidates, key=lambda x: x['similarity_score'], reverse=True)
        else:
            logger.warning(f"Контекст '{context_region}' не допоміг. Повертаємо default match.")
            return candidates[:1]