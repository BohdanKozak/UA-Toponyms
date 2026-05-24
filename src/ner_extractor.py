import spacy
from spacy.pipeline import EntityRuler
import pandas as pd
import logging
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HybridToponymExtractor:
    """
    Гібридний NER пайплайн для витягування топонімів з довільного тексту.
    Поєднує статистичну модель spaCy та словникові правила EntityRuler.
    """
    def __init__(self, surface_forms_path: str):
        logger.info("Завантаження базової моделі spaCy для української мови")
        # Використовуємо офіційну українську модель (її потрібно встановити: pip install uk_core_news_sm)
        try:
            self.nlp = spacy.load("uk_core_news_sm")
        except IOError:
            logger.warning("Модель uk_core_news_sm не знайдена. Завантажуємо англійську як заглушку для структури.")
            self.nlp = spacy.blank("uk")

        logger.info("Завантаження Master-словника для побудови EntityRuler")
        sf_df = pd.read_csv(surface_forms_path)
        
        # Відбираємо унікальні поверхневі форми міст/областей
        # Щоб не перевантажувати spaCy, беремо форми, які мають довжину > 3 символів
        unique_forms = sf_df[sf_df['surface_form'].astype(str).str.len() > 3]['surface_form'].dropna().unique()

        # Створюємо компонент EntityRuler перед основним NER, щоб наші правила мали пріоритет (overwrite_ents=True)
        self.ruler = self.nlp.add_pipe("entity_ruler", before="ner")
        
        logger.info("Генерація патернів для точних збігів")
        patterns = []
        for form in unique_forms:
            # Мапимо форму як токен на сутність "UA_TOPONYM"
            patterns.append({"label": "UA_TOPONYM", "pattern": str(form)})
            
        self.ruler.add_patterns(patterns)
        logger.info(f"Додано {len(patterns)} словникових патернів у NER конвеєр.")

    def extract_toponyms(self, text: str) -> List[Dict[str, Any]]:
        """
        Аналізує текст та витягує знайдені локації з їхніми позиціями в реченні.
        """
        if not text or not text.strip():
            return []
            
        doc = self.nlp(text)
        extracted_entities = []
        
        for ent in doc.ents:
            # Забираємо як наші кастомні UA_TOPONYM, так і стандартні LOC/GPE від spaCy
            if ent.label_ in ["UA_TOPONYM", "LOC", "GPE"]:
                extracted_entities.append({
                    "text": ent.text,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "label": ent.label_
                })
                
        return extracted_entities