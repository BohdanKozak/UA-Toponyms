import json
import logging
from typing import Optional, Dict, Any, Callable

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymAgent:
    """
    Агент, який використовує зовнішні інструменти (Tools) для пошуку гео-даних.
    Містить систему логування викликів інструментів.
    """
    def __init__(self, exact_matcher, vector_indexer):
        self.exact_matcher = exact_matcher
        self.vector_indexer = vector_indexer
        self.tool_logs = []
        
        # Реєструємо доступні інструменти
        self.tools = {
            "exact_search": self._tool_exact_search,
            "vector_search": self._tool_vector_search
        }

    def _tool_exact_search(self, query: str) -> str:
        """Шукає точний збіг у базі O(1)."""
        self.tool_logs.append({"tool": "exact_search", "query": query})
        res = self.exact_matcher.match(query)
        return json.dumps(res, ensure_ascii=False) if res else "Not found in exact database."

    def _tool_vector_search(self, query: str) -> str:
        """Шукає схожі назви за допомогою KNN."""
        self.tool_logs.append({"tool": "vector_search", "query": query})
        res = self.vector_indexer.match(query, top_k=3, threshold_distance=0.5)
        return json.dumps(res, ensure_ascii=False) if res else "No similar locations found."

    def _simulate_llm_reasoning(self, text_context: str) -> Dict[str, Any]:
        """
        Симулює мислення LLM, яка вирішує викликати інструмент.
        У реальному коді тут буде виклик OpenAI API з functions/tools parameter.
        """
        logger.info("Агент аналізує текст і вирішує викликати інструмент...")
        
        # Симуляція: Агент бачить слово "Дніпродзержинськ" і вирішує перевірити його через vector_search
        tool_to_call = "vector_search"
        tool_argument = "Кам'янське" # Модель здогадалась про декомунізацію, але хоче перевірити базу
        
        logger.info(f"Агент викликає інструмент: {tool_to_call}('{tool_argument}')")
        
        # Виконання інструменту
        tool_result_str = self.tools[tool_to_call](tool_argument)
        tool_result = json.loads(tool_result_str)
        
        # Формування фінальної відповіді на основі інструменту
        if tool_result and isinstance(tool_result, list):
            best_match = tool_result[0]
            return {
                "surface_form": "Дніпродзержинськ",
                "canonical_name": best_match["canonical_name"],
                "geonameid": best_match["geonameid"],
                "reasoning": "Знайдено в базі через vector_search після розпізнавання історичної назви.",
                "confidence": 0.95
            }
        
        return {"error": "Агент не зміг знайти дані за допомогою інструментів."}

    def execute(self, text_context: str) -> Dict[str, Any]:
        self.tool_logs = [] # Очищаємо логи перед новим завданням
        
        logger.info(f"Завдання для Агента: '{text_context}'")
        final_answer = self._simulate_llm_reasoning(text_context)
        
        # Логуємо весь процес виконання
        execution_record = {
            "input": text_context,
            "tool_calls": self.tool_logs,
            "final_answer": final_answer
        }
        
        return execution_record