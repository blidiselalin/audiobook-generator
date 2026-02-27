# 🎧 AudioBook Generator

Generate audiobooks and text-to-speech using free Hugging Face models with high-quality AAC output.

## Features

- **Multiple TTS Models** (all free from Hugging Face):
  - **SpeechT5** - Fast, good quality English
  - **Bark** - Expressive with emotion & multiple voices
  - **MMS-TTS** - 1000+ languages supported
  - **Coqui XTTS** - Voice cloning capability

- **High-Quality Output**: AAC format (better quality/size than MP3)
- **Emotion Detection**: Automatic emotion-aware speech for Bark model
- **Transcription**: Whisper-powered audio transcription
- **Translation Ready**: Hook for translation functions

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd audiobook-generator

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For GPU acceleration (CUDA)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### System Requirements

- **FFmpeg** - Required for audio conversion
  ```bash
  # macOS
  brew install ffmpeg
  
  # Ubuntu/Debian
  sudo apt install ffmpeg
  
  # Windows
  choco install ffmpeg
  ```

## Quick Start

### Command Line

```bash
# Text to AAC speech
python -m audiobook_generator tts "Hello, this is a test." output.aac

# With expressive Bark model
python -m audiobook_generator tts "This is dramatic!" drama.aac --model bark --voice dramatic

# Convert audio to audiobook
python -m audiobook_generator convert podcast.mp3 audiobook.aac

# With emotion detection
python -m audiobook_generator convert input.mp3 output.aac --model bark --emotion
```

### Python API

```python
from audiobook_generator import text_to_aac, create_audiobook

# Simple text-to-speech
text_to_aac("Hello world!", "hello.aac")

# With different voice
text_to_aac("Dramatic reading", "drama.aac", model="bark", voice="dramatic")

# Full audiobook from audio file
create_audiobook("podcast.mp3", "audiobook.aac")

# With emotion detection
create_audiobook("input.mp3", "output.aac", model="bark", use_emotion=True)
```

### Advanced Usage

```python
from audiobook_generator import AudiobookGenerator, AudiobookConfig, TTSModel, VoicePreset

# Custom configuration
config = AudiobookConfig(
    tts_model=TTSModel.BARK,
    voice_preset=VoicePreset.NARRATOR_FEMALE,
    use_emotion=True,
    whisper_model="large",
    output_format="m4a",
)

generator = AudiobookGenerator(config)
generator.generate("source.mp3", "audiobook.m4a")

# With translation
def translate_to_spanish(text: str) -> str:
    # Your translation logic here
    return translated_text

generator.set_translator(translate_to_spanish)
generator.generate("english.mp3", "spanish.aac")
```

## Available Voice Presets (Bark)

| Preset | Description |
|--------|-------------|
| `narrator` | Standard male narrator |
| `narrator_female` | Female narrator |
| `dramatic` | Dramatic male voice |
| `dramatic_female` | Dramatic female voice |
| `calm` | Calm male voice |
| `calm_female` | Calm female voice |

## Supported Languages (MMS-TTS)

Facebook's MMS-TTS supports 1000+ languages. Use the language code:

```python
from audiobook_generator import MMSTTS

tts = MMSTTS(language="fra")  # French
tts.generate("Bonjour le monde!", "french.wav")
```

Common language codes: `eng`, `fra`, `deu`, `spa`, `ita`, `por`, `rus`, `zho`, `jpn`, `kor`

## Models Comparison

| Model | Speed | Quality | Emotion | Languages | Voice Cloning |
|-------|-------|---------|---------|-----------|---------------|
| SpeechT5 | ⚡ Fast | Good | ❌ | English | ❌ |
| Bark | 🐢 Slow | Excellent | ✅ | English | ❌ |
| MMS-TTS | ⚡ Fast | Good | ❌ | 1000+ | ❌ |
| Coqui XTTS | Medium | Excellent | ❌ | Multi | ✅ |

## Project Structure

```
audiobook-generator/
├── audiobook_generator/
│   ├── __init__.py
│   ├── __main__.py       # CLI entry point
│   ├── generator.py      # Main AudiobookGenerator class
│   ├── tts/
│   │   ├── __init__.py
│   │   ├── base.py       # Base TTS class
│   │   ├── speecht5.py   # Microsoft SpeechT5
│   │   ├── bark.py       # Suno Bark
│   │   ├── mms.py        # Facebook MMS-TTS
│   │   └── coqui.py      # Coqui XTTS
│   ├── transcriber.py    # Whisper transcription
│   ├── emotion.py        # Emotion detection
│   ├── converter.py      # Audio format conversion
│   └── config.py         # Configuration classes
├── requirements.txt
├── setup.py
└── README.md
```

## License

MIT License
