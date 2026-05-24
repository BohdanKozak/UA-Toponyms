import json
import re
from typing import Any, Dict, Optional


class LLMContextResolver:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.required_fields = {"surface_form", "canonical_name", "reasoning", "confidence"}

    def _call_llm(self, prompt: str) -> str:
        if "REPAIR" not in prompt:
            return (
                '{"surface_form": "місто Лева", '
                '"canonical_name": "Львів", '
                '"reasoning": "Історична назва"}'
            )

        return (
            '{"surface_form": "місто Лева", '
            '"canonical_name": "Львів", '
            '"reasoning": "Виправлено після помилки", '
            '"confidence": 0.99}'
        )

    def _validate_json(self, response_text: str) -> Dict[str, Any]:
        clean_text = re.sub(r"```json\s*", "", response_text)
        clean_text = re.sub(r"```\s*", "", clean_text).strip()

        parsed = json.loads(clean_text)

        missing_fields = self.required_fields - set(parsed.keys())
        if missing_fields:
            raise ValueError(f"Missing fields: {missing_fields}")

        return parsed

    def resolve(self, text_context: str, max_retries: int = 2) -> Optional[Dict[str, Any]]:
        prompt = (
            "You are a Ukrainian Geography Expert. Extract the implicit location from the text "
            "and return its canonical modern Ukrainian name.\n"
            f"Text: '{text_context}'\n"
            "Respond STRICTLY in JSON format: "
            '{"surface_form": "...", "canonical_name": "...", "reasoning": "...", "confidence": 0.99}'
        )

        attempt = 0
        current_prompt = prompt

        while attempt <= max_retries:
            raw_response = self._call_llm(current_prompt)

            try:
                return self._validate_json(raw_response)
            except (json.JSONDecodeError, ValueError) as e:
                current_prompt = (
                    prompt
                    + f"\n\n[REPAIR]\nYour previous output failed: {e}. Output ONLY valid JSON."
                )
                attempt += 1
        return None