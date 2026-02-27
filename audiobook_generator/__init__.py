"""
AudioBook Generator

Generate audiobooks and text-to-speech using free Hugging Face models.

Quick Start:
    from audiobook_generator import text_to_aac, create_audiobook
    
    # Text to speech
    text_to_aac("Hello world!", "hello.aac")
    
    # Audio to audiobook
    create_audiobook("podcast.mp3", "audiobook.aac")
"""

from .config import (
    AudiobookConfig,
    TTSModel,
    VoicePreset,
    VOICE_PRESETS,
    EMOTION_MARKERS,
)
from .generator import AudiobookGenerator
from .transcriber import Transcriber, Segment
from .emotion import EmotionDetector, detect_emotion
from .converter import to_wav, to_aac, to_m4a, to_mp3, concatenate
from .tts import SpeechT5TTS, BarkTTS, MMSTTS


def text_to_aac(
    text: str,
    output_path: str = "output.aac",
    model: str = "speecht5",
    voice: str = "narrator",
    language: str = "eng",
) -> str:
    """
    Convert text to AAC audio.
    
    Args:
        text: Text to convert to speech.
        output_path: Output file path.
        model: TTS model ('speecht5', 'bark', 'mms').
        voice: Voice preset for Bark model.
        language: Language code for MMS model.
        
    Returns:
        Path to generated audio.
        
    Example:
        text_to_aac("Hello world!", "hello.aac")
        text_to_aac("Dramatic reading!", "drama.aac", model="bark", voice="dramatic")
    """
    from pathlib import Path
    
    # Map model string to enum
    model_map = {
        "speecht5": TTSModel.SPEECHT5,
        "bark": TTSModel.BARK,
        "bark-small": TTSModel.BARK_SMALL,
        "mms": TTSModel.MMS_TTS,
    }
    
    tts_model = model_map.get(model.lower(), TTSModel.SPEECHT5)
    voice_preset = VOICE_PRESETS.get(voice) if voice else None
    
    config = AudiobookConfig(
        tts_model=tts_model,
        voice_preset=voice_preset,
        target_language=language,
        use_emotion=model == "bark",
    )
    
    generator = AudiobookGenerator(config)
    return generator.generate_from_text(text, output_path)


def create_audiobook(
    input_audio: str,
    output_path: str = "audiobook.aac",
    model: str = "speecht5",
    voice: str = "narrator",
    whisper_model: str = "medium",
    use_emotion: bool = True,
) -> str:
    """
    Create audiobook from audio file.
    
    Process: Transcribe → TTS → AAC
    
    Args:
        input_audio: Source audio file.
        output_path: Output audiobook path.
        model: TTS model ('speecht5', 'bark', 'mms').
        voice: Voice preset for Bark.
        whisper_model: Whisper model for transcription.
        use_emotion: Detect emotion for expressive speech.
        
    Returns:
        Path to generated audiobook.
        
    Example:
        create_audiobook("podcast.mp3", "audiobook.aac")
        create_audiobook("input.mp3", "output.aac", model="bark", use_emotion=True)
    """
    # Map model string to enum
    model_map = {
        "speecht5": TTSModel.SPEECHT5,
        "bark": TTSModel.BARK,
        "bark-small": TTSModel.BARK_SMALL,
        "mms": TTSModel.MMS_TTS,
    }
    
    tts_model = model_map.get(model.lower(), TTSModel.SPEECHT5)
    voice_preset = VOICE_PRESETS.get(voice) if voice else None
    
    config = AudiobookConfig(
        tts_model=tts_model,
        voice_preset=voice_preset,
        whisper_model=whisper_model,
        use_emotion=use_emotion,
    )
    
    generator = AudiobookGenerator(config)
    return generator.generate(input_audio, output_path)


__all__ = [
    # Main functions
    "text_to_aac",
    "create_audiobook",
    # Classes
    "AudiobookGenerator",
    "AudiobookConfig",
    "Transcriber",
    "Segment",
    "EmotionDetector",
    # TTS models
    "SpeechT5TTS",
    "BarkTTS",
    "MMSTTS",
    # Enums
    "TTSModel",
    "VoicePreset",
    # Utilities
    "to_wav",
    "to_aac",
    "to_m4a",
    "to_mp3",
    "concatenate",
    "detect_emotion",
    # Constants
    "VOICE_PRESETS",
    "EMOTION_MARKERS",
]
