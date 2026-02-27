"""
Suno Bark TTS model.

Expressive text-to-speech with emotion and style support.
Model: suno/bark or suno/bark-small
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseTTS
from ..config import VoicePreset, VOICE_PRESETS, EMOTION_MARKERS

logger = logging.getLogger(__name__)


class BarkTTS(BaseTTS):
    """
    Suno Bark - Expressive TTS with emotion support.
    
    Pros:
    - Very expressive output
    - Supports emotion markers
    - Multiple voice presets
    - Can generate laughter, sighs, etc.
    
    Cons:
    - Slower than other models
    - Higher memory usage
    - Can be unstable for long texts
    """
    
    SAMPLE_RATE = 24000
    
    def __init__(
        self,
        model: str = "suno/bark-small",
        device: str = "auto",
    ):
        """
        Initialize Bark.
        
        Args:
            model: Model name ('suno/bark' or 'suno/bark-small').
            device: Device to run on.
        """
        super().__init__(device)
        self.model_name = model
        self._model = None
        self._processor = None
    
    def load(self) -> None:
        """Load model from Hugging Face."""
        if self._loaded:
            return
        
        from transformers import AutoProcessor, BarkModel
        
        logger.info(f"Loading Bark: {self.model_name}")
        
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = BarkModel.from_pretrained(self.model_name).to(self.device)
        
        # Enable optimizations on GPU
        if self.device == "cuda":
            try:
                self._model = self._model.to_bettertransformer()
                logger.info("BetterTransformer optimization enabled")
            except Exception as e:
                logger.debug(f"BetterTransformer not available: {e}")
        
        self._loaded = True
        logger.info("Bark ready")
    
    def generate(
        self,
        text: str,
        output_path: str,
        voice: Optional[str] = None,
        voice_preset: Optional[VoicePreset] = None,
        emotion: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Generate speech with optional emotion.
        
        Args:
            text: Text to speak.
            output_path: Output WAV path.
            voice: Voice preset name (e.g., 'narrator', 'dramatic').
            voice_preset: VoicePreset enum value.
            emotion: Emotion to express (joy, sadness, anger, fear, surprise).
            
        Returns:
            Path to generated audio.
        """
        import torch
        import scipy.io.wavfile as wavfile
        
        self.load()
        
        # Add emotion marker
        if emotion and emotion.lower() in EMOTION_MARKERS:
            marker = EMOTION_MARKERS[emotion.lower()]
            if marker:
                text = f"{marker} {text}"
        
        # Resolve voice preset
        if voice_preset:
            preset = voice_preset.value
        elif voice and voice in VOICE_PRESETS:
            preset = VOICE_PRESETS[voice].value
        else:
            preset = VoicePreset.NARRATOR_MALE.value
        
        inputs = self._processor(text, voice_preset=preset).to(self.device)
        
        with torch.no_grad():
            audio = self._model.generate(**inputs)
        
        audio = audio.cpu().numpy().squeeze()
        wavfile.write(output_path, rate=self.SAMPLE_RATE, data=audio)
        return output_path
    
    @staticmethod
    def available_voices() -> list:
        """Get list of available voice presets."""
        return list(VOICE_PRESETS.keys())
    
    @staticmethod
    def available_emotions() -> list:
        """Get list of supported emotions."""
        return list(EMOTION_MARKERS.keys())
