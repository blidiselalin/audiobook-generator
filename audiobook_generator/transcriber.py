"""
Audio transcription using OpenAI Whisper.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    """Represents a transcribed audio segment."""
    start: float
    end: float
    text: str
    translated_text: Optional[str] = None
    emotion: Optional[str] = None
    tts_path: Optional[str] = None
    
    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return self.end - self.start


class Transcriber:
    """
    Transcribe audio using OpenAI Whisper.
    
    Supports multiple model sizes:
    - tiny: Fastest, least accurate
    - base: Fast, basic accuracy
    - small: Good balance
    - medium: Good accuracy (recommended)
    - large: Best accuracy, slowest
    """
    
    def __init__(self, model_name: str = "medium"):
        """
        Initialize transcriber.
        
        Args:
            model_name: Whisper model size.
        """
        self.model_name = model_name
        self._model = None
    
    def load(self) -> None:
        """Load Whisper model."""
        if self._model is not None:
            return
        
        import whisper
        
        logger.info(f"Loading Whisper model: {self.model_name}")
        self._model = whisper.load_model(self.model_name)
        logger.info("Whisper model loaded")
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> List[Segment]:
        """
        Transcribe audio file to text segments.
        
        Args:
            audio_path: Path to audio file (WAV recommended).
            language: Optional language code (auto-detect if None).
            
        Returns:
            List of Segment objects with timestamps and text.
        """
        self.load()
        
        logger.info(f"Transcribing: {audio_path}")
        
        options = {
            "word_timestamps": False,
            "verbose": False,
        }
        if language:
            options["language"] = language
        
        result = self._model.transcribe(audio_path, **options)
        
        segments = []
        for seg in result["segments"]:
            segments.append(Segment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=seg["text"].strip(),
            ))
        
        logger.info(f"Transcribed {len(segments)} segments")
        return segments
    
    def detect_language(self, audio_path: str) -> str:
        """
        Detect language of audio file.
        
        Args:
            audio_path: Path to audio file.
            
        Returns:
            Detected language code.
        """
        self.load()
        
        import whisper
        
        # Load audio and pad/trim to 30 seconds
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        
        # Make log-Mel spectrogram
        mel = whisper.log_mel_spectrogram(audio).to(self._model.device)
        
        # Detect language
        _, probs = self._model.detect_language(mel)
        detected = max(probs, key=probs.get)
        
        logger.info(f"Detected language: {detected}")
        return detected
