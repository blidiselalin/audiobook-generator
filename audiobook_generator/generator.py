"""
Main AudiobookGenerator class.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional, Callable, List

from .config import AudiobookConfig, TTSModel, VoicePreset
from .transcriber import Transcriber, Segment
from .emotion import EmotionDetector
from .converter import to_wav, concatenate
from .tts import SpeechT5TTS, BarkTTS, MMSTTS

logger = logging.getLogger(__name__)


class AudiobookGenerator:
    """
    Main class for generating audiobooks.
    
    Features:
    - Transcription with Whisper
    - TTS with Hugging Face models (SpeechT5, Bark, MMS-TTS)
    - Emotion detection for expressive speech
    - AAC/M4A output for quality/size balance
    
    Example:
        generator = AudiobookGenerator()
        generator.generate("input.mp3", "output.aac")
        
        # With custom config
        config = AudiobookConfig(
            tts_model=TTSModel.BARK,
            voice_preset=VoicePreset.NARRATOR_FEMALE,
        )
        generator = AudiobookGenerator(config)
        generator.generate("input.mp3", "output.aac")
    """
    
    def __init__(self, config: Optional[AudiobookConfig] = None):
        """
        Initialize generator.
        
        Args:
            config: Configuration options.
        """
        self.config = config or AudiobookConfig()
        self._transcriber: Optional[Transcriber] = None
        self._tts = None
        self._emotion: Optional[EmotionDetector] = None
        self._translator: Optional[Callable[[str], str]] = None
    
    def set_translator(self, translator: Callable[[str], str]) -> None:
        """
        Set a translation function.
        
        Args:
            translator: Function that takes text and returns translated text.
        """
        self._translator = translator
    
    def _get_transcriber(self) -> Transcriber:
        """Get or create transcriber."""
        if self._transcriber is None:
            self._transcriber = Transcriber(self.config.whisper_model)
        return self._transcriber
    
    def _get_tts(self):
        """Get or create TTS model."""
        if self._tts is not None:
            return self._tts
        
        model = self.config.tts_model
        
        if model == TTSModel.SPEECHT5:
            self._tts = SpeechT5TTS()
        elif model in (TTSModel.BARK, TTSModel.BARK_SMALL):
            self._tts = BarkTTS(model=model.value)
        elif model == TTSModel.MMS_TTS:
            self._tts = MMSTTS(language=self.config.target_language)
        else:
            raise ValueError(f"Unsupported TTS model: {model}")
        
        return self._tts
    
    def _get_emotion_detector(self) -> EmotionDetector:
        """Get or create emotion detector."""
        if self._emotion is None:
            self._emotion = EmotionDetector()
        return self._emotion
    
    def generate(
        self,
        input_audio: str,
        output_path: str,
        voice_preset: Optional[VoicePreset] = None,
    ) -> str:
        """
        Generate audiobook from input audio.
        
        Process:
        1. Convert input to WAV
        2. Transcribe with Whisper
        3. Optionally translate
        4. Detect emotion (optional)
        5. Generate TTS for each segment
        6. Concatenate and convert to output format
        
        Args:
            input_audio: Path to source audio file.
            output_path: Path for output audiobook.
            voice_preset: Override voice preset.
            
        Returns:
            Path to generated audiobook.
        """
        work_dir = Path(self.config.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Convert to WAV for Whisper
        wav_path = str(work_dir / "input.wav")
        logger.info("Converting input to WAV...")
        to_wav(input_audio, wav_path)
        
        # Step 2: Transcribe
        logger.info("Transcribing audio...")
        segments = self._get_transcriber().transcribe(wav_path)
        
        # Step 3-5: Process segments
        tts_files = self._process_segments(
            segments,
            work_dir,
            voice_preset or self.config.voice_preset,
        )
        
        # Step 6: Concatenate and convert
        logger.info(f"Creating final audiobook: {output_path}")
        concatenate(tts_files, output_path, self.config.output_format)
        
        logger.info(f"Audiobook generated: {output_path}")
        return output_path
    
    def _process_segments(
        self,
        segments: List[Segment],
        work_dir: Path,
        voice_preset: Optional[VoicePreset],
    ) -> List[str]:
        """Process segments: translate, detect emotion, generate TTS."""
        tts = self._get_tts()
        tts_files = []
        
        for i, seg in enumerate(segments):
            logger.info(f"Processing segment {i+1}/{len(segments)}")
            
            # Translate if translator is set
            text = seg.text
            if self._translator:
                text = self._translator(text)
                seg.translated_text = text
            
            # Detect emotion for Bark
            if self.config.use_emotion and isinstance(tts, BarkTTS):
                seg.emotion = self._get_emotion_detector().detect(text)
            
            # Generate TTS
            tts_path = str(work_dir / f"tts_{i:05d}.wav")
            
            if isinstance(tts, BarkTTS):
                tts.generate(
                    text=text,
                    output_path=tts_path,
                    voice_preset=voice_preset,
                    emotion=seg.emotion,
                )
            else:
                tts.generate(text=text, output_path=tts_path)
            
            seg.tts_path = tts_path
            tts_files.append(tts_path)
        
        return tts_files
    
    def generate_from_text(
        self,
        text: str,
        output_path: str,
        voice_preset: Optional[VoicePreset] = None,
    ) -> str:
        """
        Generate audio directly from text.
        
        Args:
            text: Text content to convert.
            output_path: Output audio path.
            voice_preset: Voice preset for TTS.
            
        Returns:
            Path to generated audio.
        """
        work_dir = Path(self.config.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        
        # Split text into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Create segments
        segments = [
            Segment(start=0, end=0, text=s)
            for s in sentences
        ]
        
        # Process segments
        tts_files = self._process_segments(
            segments,
            work_dir,
            voice_preset or self.config.voice_preset,
        )
        
        # Concatenate
        concatenate(tts_files, output_path, self.config.output_format)
        
        logger.info(f"Audio generated: {output_path}")
        return output_path
