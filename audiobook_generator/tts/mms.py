"""
Facebook MMS-TTS model.

Multilingual text-to-speech supporting 1000+ languages.
Model: facebook/mms-tts-{language_code}
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseTTS

logger = logging.getLogger(__name__)


# Common language codes
LANGUAGE_CODES = {
    "english": "eng",
    "french": "fra",
    "german": "deu",
    "spanish": "spa",
    "italian": "ita",
    "portuguese": "por",
    "russian": "rus",
    "chinese": "cmn",
    "japanese": "jpn",
    "korean": "kor",
    "arabic": "ara",
    "hindi": "hin",
    "dutch": "nld",
    "polish": "pol",
    "turkish": "tur",
    "vietnamese": "vie",
    "thai": "tha",
    "indonesian": "ind",
    "romanian": "ron",
    "czech": "ces",
}


class MMSTTS(BaseTTS):
    """
    Facebook MMS-TTS - Multilingual TTS.
    
    Supports 1000+ languages. Use language codes from:
    https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html
    
    Pros:
    - Massive language support (1000+)
    - Good quality for most languages
    - Fast inference
    
    Cons:
    - Single voice per language
    - No emotion/style control
    - Some languages better than others
    """
    
    SAMPLE_RATE = 16000
    
    def __init__(
        self,
        language: str = "eng",
        device: str = "auto",
    ):
        """
        Initialize MMS-TTS.
        
        Args:
            language: Language code (e.g., 'eng', 'fra', 'deu').
            device: Device to run on.
        """
        super().__init__(device)
        
        # Resolve full language names to codes
        self.language = LANGUAGE_CODES.get(language.lower(), language)
        self._model = None
        self._tokenizer = None
    
    @property
    def model_name(self) -> str:
        """Get full model name."""
        return f"facebook/mms-tts-{self.language}"
    
    def load(self) -> None:
        """Load model from Hugging Face."""
        if self._loaded:
            return
        
        from transformers import VitsModel, AutoTokenizer
        
        logger.info(f"Loading MMS-TTS: {self.model_name}")
        
        self._model = VitsModel.from_pretrained(self.model_name).to(self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        self._loaded = True
        logger.info("MMS-TTS ready")
    
    def generate(
        self,
        text: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """
        Generate speech from text.
        
        Args:
            text: Text to convert.
            output_path: Output WAV file path.
            
        Returns:
            Path to generated audio.
        """
        import torch
        import scipy.io.wavfile as wavfile
        
        self.load()
        
        inputs = self._tokenizer(text=text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            output = self._model(**inputs).waveform
        
        audio = output.squeeze().cpu().numpy()
        wavfile.write(output_path, rate=self.SAMPLE_RATE, data=audio)
        return output_path
    
    def change_language(self, language: str) -> None:
        """
        Change language (requires reloading model).
        
        Args:
            language: New language code.
        """
        new_lang = LANGUAGE_CODES.get(language.lower(), language)
        if new_lang != self.language:
            self.language = new_lang
            self._loaded = False
            self._model = None
            self._tokenizer = None
    
    @staticmethod
    def common_languages() -> dict:
        """Get dictionary of common language names to codes."""
        return LANGUAGE_CODES.copy()
