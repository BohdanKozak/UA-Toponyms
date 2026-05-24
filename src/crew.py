import json
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymCrew:
    """
    Multi-agent система для резолвінгу топонімів: Triager -> Extractor -> Reviewer.
    """
    def __init__(self):
        self.crew_logs = []

    def _triager_agent(self, text: str) -> str:
        """Оцінює, чи є в тексті географічний зміст."""
        logger.info("[Triager] Аналізую вхідний текст...")
        if len(text.strip().split()) < 2 or "дякую" in text.lower():
            return "junk"
        return "process"

    def _extractor_agent(self, text: str) -> Dict[str, Any]:
        """Симуляція Агента-Екстрактора (який під капотом юзає Tools з Етапу 12)."""
        logger.info("[Extractor] Витягую топоніми...")
        # Симулюємо помилку Екстрактора для демонстрації роботи Reviewer'a
        if "Франківськ" in text:
            # Екстрактор витягнув правильне місто, але згалюцинував область (Київська замість Івано-Франківської)
            return {
                "surface_form": "Франківськ", 
                "canonical_name": "Івано-Франківськ", 
                "region": "Київська область" 
            }
        return {"surface_form": "Unknown"}

    def _reviewer_agent(self, original_text: str, extracted_data: Dict[str, Any]) -> str:
        """Перевіряє результат Екстрактора на логіку та галюцинації."""
        logger.info("[Reviewer] Перевіряю узгодженість...")
        
        # Жорстке правило Reviewer'a: Івано-Франківськ не може бути в Київській області
        if extracted_data.get("canonical_name") == "Івано-Франківськ" and "Київська" in extracted_data.get("region", ""):
            logger.warning("[Reviewer] Знайдено галюцинацію! Невідповідність міста та області.")
            return "repair_needed"
            
        return "valid"

    def process_task(self, task_id: str, text: str) -> Dict[str, Any]:
        """Головний Workflow (Flow) нашої команди."""
        logger.info(f"Запуск Crew для Task ID: {task_id} ---")
        
        # 1. Triage
        route = self._triager_agent(text)
        if route == "junk":
            result = {"status": "skipped", "reason": "Triager marked as junk"}
            self._log_execution(task_id, text, route, None, None, result)
            return result

        # 2. Extraction
        extracted_data = self._extractor_agent(text)

        # 3. Review
        verdict = self._reviewer_agent(text, extracted_data)

        # 4. Fallback Logic
        if verdict == "repair_needed":
            logger.error("[Fallback] Активовано Fallback. Відправка на ручну перевірку.")
            result = {
                "status": "fallback", 
                "needs_manual_review": True, 
                "partial_data": extracted_data
            }
        else:
            logger.info("[Workflow] Успішно завершено.")
            result = {"status": "success", "data": extracted_data}

        self._log_execution(task_id, text, route, extracted_data, verdict, result)
        return result
        
    def _log_execution(self, task_id, text, route, ext_data, verdict, final_res):
        """Зберігає логи роботи всіх агентів."""
        log_entry = {
            "case_id": task_id,
            "input": text,
            "triager_route": route,
            "extractor_output": ext_data,
            "reviewer_verdict": verdict,
            "final_output": final_res
        }
        self.crew_logs.append(log_entry)