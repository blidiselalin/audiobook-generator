"""
CLI entry point for audiobook_generator.

Usage:
    python -m audiobook_generator tts "Hello world" output.aac
    python -m audiobook_generator convert input.mp3 output.aac
"""

import argparse
import logging
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="audiobook_generator",
        description="Generate audiobooks using free Hugging Face TTS models",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # TTS command
    tts_parser = subparsers.add_parser("tts", help="Convert text to speech")
    tts_parser.add_argument("text", help="Text to convert")
    tts_parser.add_argument("output", nargs="?", default="output.aac", help="Output file")
    tts_parser.add_argument(
        "--model", "-m",
        choices=["speecht5", "bark", "bark-small", "mms"],
        default="speecht5",
        help="TTS model to use",
    )
    tts_parser.add_argument(
        "--voice", "-v",
        default="narrator",
        help="Voice preset (for Bark): narrator, dramatic, calm, etc.",
    )
    tts_parser.add_argument(
        "--language", "-l",
        default="eng",
        help="Language code (for MMS): eng, fra, deu, etc.",
    )
    
    # Convert command
    convert_parser = subparsers.add_parser("convert", help="Convert audio to audiobook")
    convert_parser.add_argument("input", help="Input audio file")
    convert_parser.add_argument("output", nargs="?", default="audiobook.aac", help="Output file")
    convert_parser.add_argument(
        "--model", "-m",
        choices=["speecht5", "bark", "bark-small", "mms"],
        default="speecht5",
        help="TTS model to use",
    )
    convert_parser.add_argument(
        "--voice", "-v",
        default="narrator",
        help="Voice preset (for Bark)",
    )
    convert_parser.add_argument(
        "--whisper", "-w",
        default="medium",
        help="Whisper model: tiny, base, small, medium, large",
    )
    convert_parser.add_argument(
        "--emotion", "-e",
        action="store_true",
        help="Enable emotion detection (for Bark)",
    )
    
    # Voices command
    voices_parser = subparsers.add_parser("voices", help="List available voices")
    
    # Languages command
    langs_parser = subparsers.add_parser("languages", help="List common language codes")
    
    # Parse args
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    if args.command == "tts":
        from . import text_to_aac
        
        result = text_to_aac(
            text=args.text,
            output_path=args.output,
            model=args.model,
            voice=args.voice,
            language=args.language,
        )
        print(f"Generated: {result}")
        
    elif args.command == "convert":
        from . import create_audiobook
        
        result = create_audiobook(
            input_audio=args.input,
            output_path=args.output,
            model=args.model,
            voice=args.voice,
            whisper_model=args.whisper,
            use_emotion=args.emotion,
        )
        print(f"Generated: {result}")
        
    elif args.command == "voices":
        from .config import VOICE_PRESETS
        
        print("Available voice presets (for Bark model):")
        for name in VOICE_PRESETS:
            print(f"  - {name}")
        
    elif args.command == "languages":
        from .tts.mms import LANGUAGE_CODES
        
        print("Common language codes (for MMS model):")
        for name, code in sorted(LANGUAGE_CODES.items()):
            print(f"  {name}: {code}")
        print("\nFor full list: https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html")
        
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
