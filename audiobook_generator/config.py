"""
Configuration classes and constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Literal


# Audio format constants
AAC_BITRATE = "192k"
SAMPLE_RATE_TTS = 22050
SAMPLE_RATE_WHISPER = 16000


class TTSModel(Enum):
    """Available TTS models from Hugging Face."""
    SPEECHT5 = "microsoft/speecht5_tts"
    BARK = "suno/bark"
    BARK_SMALL = "suno/bark-small"
    MMS_TTS = "facebook/mms-tts"
    COQUI_XTTS = "tts_models/multilingual/multi-dataset/xtts_v2"


class VoicePreset(Enum):
    """Bark voice presets for different styles."""
    NARRATOR_MALE = "v2/en_speaker_6"
    NARRATOR_FEMALE = "v2/en_speaker_9"
    DRAMATIC_MALE = "v2/en_speaker_1"
    DRAMATIC_FEMALE = "v2/en_speaker_0"
    CALM_MALE = "v2/en_speaker_7"
    CALM_FEMALE = "v2/en_speaker_8"


# Voice preset aliases for CLI
VOICE_PRESETS = {
    "narrator": VoicePreset.NARRATOR_MALE,
    "narrator_female": VoicePreset.NARRATOR_FEMALE,
    "dramatic": VoicePreset.DRAMATIC_MALE,
    "dramatic_female": VoicePreset.DRAMATIC_FEMALE,
    "calm": VoicePreset.CALM_MALE,
    "calm_female": VoicePreset.CALM_FEMALE,
}


# Emotion markers for Bark
EMOTION_MARKERS = {
    "joy": "[laughs]",
    "sadness": "[sighs]",
    "anger": "[angrily]",
    "fear": "[gasps]",
    "surprise": "[gasps]",
    "neutral": "",
}


@dataclass
class AudiobookConfig:
    """Configuration for audiobook generation."""
    output_format: Literal["aac", "m4a", "mp3", "wav"] = "aac"
    sample_rate: int = SAMPLE_RATE_TTS
    bitrate: str = AAC_BITRATE
    whisper_model: str = "medium"
    tts_model: TTSModel = TTSModel.SPEECHT5
    voice_preset: Optional[VoicePreset] = None
    target_language: str = "eng"
    use_emotion: bool = True
    work_dir: str = "audiobook_work"
