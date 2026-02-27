"""
Microsoft SpeechT5 TTS model.

Fast, good quality English text-to-speech.
Model: microsoft/speecht5_tts
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseTTS

logger = logging.getLogger(__name__)


class SpeechT5TTS(BaseTTS):
    """
    Microsoft SpeechT5 - Fast, good quality English TTS.
    
    Pros:
    - Fast inference
    - Good quality output
    - Lightweight
    
    Cons:
    - English only
    - Single voice (can use different speaker embeddings)
    - No emotion/style control
    """
    
    MODEL_NAME = "microsoft/speecht5_tts"
    VOCODER_NAME = "microsoft/speecht5_hifigan"
    EMBEDDINGS_DATASET = "Matthijs/cmu-arctic-xvectors"
    SAMPLE_RATE = 16000
    
    def __init__(self, device: str = "auto", speaker_id: int = 7306):
        """
        Initialize SpeechT5.
        
        Args:
            device: Device to run on ('auto', 'cpu', 'cuda').
            speaker_id: Speaker embedding ID from CMU Arctic dataset.
        """
        super().__init__(device)
        self.speaker_id = speaker_id
        self._model = None
        self._processor = None
        self._vocoder = None
        self._speaker = None
    
    def load(self) -> None:
        """Load model from Hugging Face."""
        if self._loaded:
            return
        
        from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
        from datasets import load_dataset
        import torch
        
        logger.info("Loading SpeechT5...")
        
        self._processor = SpeechT5Processor.from_pretrained(self.MODEL_NAME)
        self._model = SpeechT5ForTextToSpeech.from_pretrained(self.MODEL_NAME).to(self.device)
        self._vocoder = SpeechT5HifiGan.from_pretrained(self.VOCODER_NAME).to(self.device)
        
        # Load speaker embeddings
        embeddings = load_dataset(self.EMBEDDINGS_DATASET, split="validation")
        self._speaker = torch.tensor(embeddings[self.speaker_id]["xvector"]).unsqueeze(0).to(self.device)
        
        self._loaded = True
        logger.info("SpeechT5 ready")
    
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
        
        inputs = self._processor(text=text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            speech = self._model.generate_speech(
                inputs["input_ids"],
                self._speaker,
                vocoder=self._vocoder
            )
        
        wavfile.write(output_path, rate=self.SAMPLE_RATE, data=speech.cpu().numpy())
        return output_path
    
    def set_speaker(self, speaker_id: int) -> None:
        """
        Change speaker embedding.
        
        Args:
            speaker_id: New speaker ID from CMU Arctic dataset.
        """
        if not self._loaded:
            self.speaker_id = speaker_id
            return
        
        from datasets import load_dataset
        import torch
        
        embeddings = load_dataset(self.EMBEDDINGS_DATASET, split="validation")
        self._speaker = torch.tensor(embeddings[speaker_id]["xvector"]).unsqueeze(0).to(self.device)
        self.speaker_id = speaker_id
