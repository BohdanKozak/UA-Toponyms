import json
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ToponymFlow:
    """
    Stateful Flow для оркестрації всього пайплайну нормалізації топонімів.
    """
    def __init__(self, exact_matcher, vector_indexer, agent):
        self.exact_matcher = exact_matcher
        self.vector_indexer = vector_indexer
        self.agent = agent
        self.flow_logs = []

    def ingest(self, text: str) -> Dict[str, Any]:
        """Крок 1: Прийом даних та ініціалізація стану (state)."""
        return {
            "original_text": text,
            "status": "ingested",
            "history": [],
            "result": None
        }
    
    def route(self, state: Dict[str, Any]) -> str:
        """Крок 2: Маршрутизація. Відсіюємо сміття на старті."""
        text = state["original_text"].strip()
        if len(text) < 2:
            return "junk"
        return "process"

    def execute(self, state: Dict[str, Any]):
        """Крок 3: Виконання. Каскадний виклик рушіїв від найшвидшого до найрозумнішого."""
        text = state["original_text"]
        
        # Спроба 1: O(1) Exact Match (Етап 4)
        exact_res = self.exact_matcher.match(text)
        if exact_res:
            state["result"] = exact_res
            state["history"].append("exact_match_success")
            return
        
        # Спроба 2: KNN Vector Match для одруків (Етап 7)
        vector_res = self.vector_indexer.match(text, top_k=1, threshold_distance=0.4)
        if vector_res:
            state["result"] = vector_res[0]
            state["history"].append("vector_match_success")
            return
        
        # Спроба 3: LLM Agent для складного контексту (Етап 12)
        agent_res = self.agent.execute(text)
        if "geonameid" in agent_res.get("final_answer", {}):
            state["result"] = agent_res["final_answer"]
            state["history"].append("llm_agent_success")
        else:
            state["history"].append("all_engines_failed")

    def validate(self, state: Dict[str, Any]) -> str:
        """Крок 4: Перевірка результату. Чи дійсно ми знайшли топонім?"""
        if not state.get("result") or "geonameid" not in state["result"]:
            logger.warning(f"Validation failed for: {state['original_text']}")
            return "fallback_needed"
        return "valid"

    def export(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Крок 5: Формування стандартизованого GeoJSON-like виходу."""
        if state.get("status") == "fallback_needed" or state.get("status") == "junk":
            return {
                "success": False, 
                "query": state["original_text"], 
                "error": "Manual review needed or junk input."
            }
        
        res = state["result"]
        return {
            "success": True,
            "query": state["original_text"],
            "canonical_name": res.get("canonical_name"),
            "geonameid": res.get("geonameid"),
            "resolved_by": state["history"][-1]
        }

    def run(self, text: str) -> Dict[str, Any]:
        """Головний метод, який запускає весь життєвий цикл (Flow)."""
        logger.info(f"Стартує Flow для: '{text}'")
        
        state = self.ingest(text)
        
        route_decision = self.route(state)
        if route_decision == "junk":
            state["status"] = "junk"
        else:
            self.execute(state)
            state["status"] = self.validate(state)
        
        final_output = self.export(state)
        state["final_output"] = final_output
        
        self.flow_logs.append(state)
        return final_output