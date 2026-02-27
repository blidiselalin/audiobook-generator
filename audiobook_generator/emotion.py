"""
Emotion detection for expressive TTS.
"""

from __future__ import annotations

import logging
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


class EmotionDetector:
    """
    Detect emotion in text for expressive speech synthesis.
    
    Uses the j-hartmann/emotion-english-distilroberta-base model
    from Hugging Face for emotion classification.
    
    Detected emotions:
    - joy
    - sadness
    - anger
    - fear
    - surprise
    - neutral
    """
    
    MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
    MAX_LENGTH = 512
    
    def __init__(self):
        self._classifier = None
    
    def load(self) -> None:
        """Load emotion classifier from Hugging Face."""
        if self._classifier is not None:
            return
        
        from transformers import pipeline
        
        logger.info("Loading emotion classifier...")
        self._classifier = pipeline(
            "text-classification",
            model=self.MODEL_NAME,
            top_k=None,
        )
        logger.info("Emotion classifier loaded")
    
    def detect(self, text: str) -> str:
        """
        Detect primary emotion in text.
        
        Args:
            text: Text to analyze.
            
        Returns:
            Emotion label (joy, sadness, anger, fear, surprise, neutral).
        """
        self.load()
        
        # Truncate to model's max length
        text = text[:self.MAX_LENGTH]
        
        results = self._classifier(text)
        
        # Get top emotion
        if isinstance(results, list) and len(results) > 0:
            if isinstance(results[0], list):
                results = results[0]
            top_result = max(results, key=lambda x: x["score"])
            return top_result["label"].lower()
        
        return "neutral"
    
    def detect_all(self, text: str) -> List[Dict[str, Any]]:
        """
        Get all emotion scores for text.
        
        Args:
            text: Text to analyze.
            
        Returns:
            List of dicts with 'label' and 'score' keys.
        """
        self.load()
        
        text = text[:self.MAX_LENGTH]
        results = self._classifier(text)
        
        if isinstance(results, list) and len(results) > 0:
            if isinstance(results[0], list):
                results = results[0]
            return [{"label": r["label"].lower(), "score": r["score"]} for r in results]
        
        return [{"label": "neutral", "score": 1.0}]
    
    def detect_batch(self, texts: List[str]) -> List[str]:
        """
        Detect emotions for multiple texts.
        
        Args:
            texts: List of texts to analyze.
            
        Returns:
            List of emotion labels.
        """
        self.load()
        
        truncated = [t[:self.MAX_LENGTH] for t in texts]
        all_results = self._classifier(truncated)
        
        emotions = []
        for results in all_results:
            if isinstance(results, list) and len(results) > 0:
                top = max(results, key=lambda x: x["score"])
                emotions.append(top["label"].lower())
            else:
                emotions.append("neutral")
        
        return emotions


# Singleton instance for convenience
_detector: Optional[EmotionDetector] = None


def detect_emotion(text: str) -> str:
    """
    Convenience function to detect emotion.
    
    Args:
        text: Text to analyze.
        
    Returns:
        Emotion label.
    """
    global _detector
    if _detector is None:
        _detector = EmotionDetector()
    return _detector.detect(text)
