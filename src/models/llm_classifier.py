"""LLM-based classifier using Claude API for zero-shot and few-shot classification."""

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import anthropic

from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a fact-checking classifier. Your job is to assess the veracity of claims or news articles.

Classify the given text into one of these categories:
- true: The claim is accurate and well-supported by evidence
- mostly_true: The claim is largely accurate but may omit context or minor details
- mixed: The claim contains a mix of accurate and inaccurate elements
- mostly_false: The claim is largely inaccurate with only minor true elements
- false: The claim is demonstrably false or fabricated

Respond with ONLY a JSON object in this format:
{"label": "<category>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}"""

FEW_SHOT_EXAMPLES = [
    {
        "text": "The Earth is approximately 4.5 billion years old.",
        "response": '{"label": "true", "confidence": 0.95, "reasoning": "This is consistent with scientific consensus based on radiometric dating."}',
    },
    {
        "text": "COVID-19 vaccines contain microchips for tracking people.",
        "response": '{"label": "false", "confidence": 0.99, "reasoning": "No evidence supports this claim. Vaccines contain mRNA or viral vector components, not electronic devices."}',
    },
    {
        "text": "Global temperatures have risen about 1 degree Celsius since pre-industrial times, mainly due to solar activity.",
        "response": '{"label": "mostly_false", "confidence": 0.85, "reasoning": "The temperature figure is roughly correct, but attributing it mainly to solar activity contradicts scientific consensus that human greenhouse gas emissions are the primary driver."}',
    },
]


class LLMClassifier(BaseClassifier):
    """Claude API-based classifier with caching and cost tracking."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 500,
        temperature: float = 0.0,
        few_shot: bool = True,
        cache_path: str = "data/llm_cache.json",
        rate_limit_delay: float = 1.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.few_shot = few_shot
        self.cache_path = Path(cache_path)
        self.rate_limit_delay = rate_limit_delay
        self._cache = self._load_cache()
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._client = anthropic.Anthropic()

    @property
    def name(self) -> str:
        mode = "fewshot" if self.few_shot else "zeroshot"
        return f"llm_{self.model.split('-')[1]}_{mode}"

    def _load_cache(self) -> dict:
        if self.cache_path.exists():
            with open(self.cache_path) as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump(self._cache, f)

    def _cache_key(self, text: str) -> str:
        content = f"{self.model}:{self.few_shot}:{text}"
        return hashlib.md5(content.encode()).hexdigest()

    def _build_messages(self, text: str) -> list[dict]:
        messages = []

        if self.few_shot:
            for ex in FEW_SHOT_EXAMPLES:
                messages.append({"role": "user", "content": f"Classify this text:\n\n{ex['text']}"})
                messages.append({"role": "assistant", "content": ex["response"]})

        messages.append({"role": "user", "content": f"Classify this text:\n\n{text[:3000]}"})
        return messages

    def _classify_single(self, text: str) -> dict:
        """Classify a single text, using cache if available."""
        key = self._cache_key(text)
        if key in self._cache:
            return self._cache[key]

        messages = self._build_messages(text)

        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=SYSTEM_PROMPT,
                messages=messages,
            )

            self._total_input_tokens += response.usage.input_tokens
            self._total_output_tokens += response.usage.output_tokens

            response_text = response.content[0].text.strip()

            # Parse JSON response
            result = json.loads(response_text)
            if "label" not in result:
                result = {"label": "mixed", "confidence": 0.5, "reasoning": "Parse error"}

            # Cache the result
            self._cache[key] = result
            self._save_cache()

            time.sleep(self.rate_limit_delay)
            return result

        except json.JSONDecodeError:
            logger.warning(f"Failed to parse LLM response as JSON: {response_text[:200]}")
            return {"label": "mixed", "confidence": 0.0, "reasoning": "JSON parse error"}
        except anthropic.APIError as e:
            logger.error(f"API error: {e}")
            return {"label": "mixed", "confidence": 0.0, "reasoning": f"API error: {e}"}

    def train(self, texts: list[str], labels: list[str], val_texts=None, val_labels=None):
        """LLM classifiers don't need training. This is a no-op.

        For few-shot, the examples are hardcoded. For a more sophisticated approach,
        you could select the best few-shot examples from the training set.
        """
        logger.info(f"{self.name}: No training needed (API-based classifier)")

    def predict(self, texts: list[str]) -> list[dict]:
        results = []
        for i, text in enumerate(texts):
            if (i + 1) % 10 == 0:
                logger.info(f"LLM classification: {i + 1}/{len(texts)}")
            result = self._classify_single(text)
            results.append({"label": result["label"], "confidence": result.get("confidence", 0.5)})
        return results

    def save(self, path: str):
        """Save cache and cost stats."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        self._save_cache()
        stats = {
            "model": self.model,
            "few_shot": self.few_shot,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "cached_responses": len(self._cache),
        }
        with open(save_path / f"{self.name}_stats.json", "w") as f:
            json.dump(stats, f, indent=2)

    def load(self, path: str):
        """Load cache."""
        self._cache = self._load_cache()

    def get_cost_estimate(self) -> dict:
        """Return estimated cost based on token usage.

        Approximate pricing (Claude Sonnet):
        - Input: $3 per 1M tokens
        - Output: $15 per 1M tokens
        """
        input_cost = (self._total_input_tokens / 1_000_000) * 3.0
        output_cost = (self._total_output_tokens / 1_000_000) * 15.0
        return {
            "input_tokens": self._total_input_tokens,
            "output_tokens": self._total_output_tokens,
            "estimated_cost_usd": round(input_cost + output_cost, 4),
            "cost_per_classification": (
                round((input_cost + output_cost) / max(len(self._cache), 1), 6)
            ),
        }
