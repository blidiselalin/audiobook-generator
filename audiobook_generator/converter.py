"""
Audio format conversion utilities using FFmpeg.
"""

from __future__ import annotations

import os
import subprocess
from typing import List

from .config import AAC_BITRATE, SAMPLE_RATE_WHISPER


def to_wav(input_path: str, output_path: str, sample_rate: int = SAMPLE_RATE_WHISPER) -> str:
    """
    Convert any audio format to WAV.
    
    Args:
        input_path: Input audio file.
        output_path: Output WAV file.
        sample_rate: Target sample rate.
        
    Returns:
        Path to output file.
    """
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-ac", "1",
        "-ar", str(sample_rate),
        output_path
    ]
    subprocess.check_call(cmd)
    return output_path


def to_aac(input_path: str, output_path: str, bitrate: str = AAC_BITRATE) -> str:
    """
    Convert audio to AAC format.
    
    AAC provides better quality than MP3 at the same bitrate.
    
    Args:
        input_path: Input audio file.
        output_path: Output AAC file.
        bitrate: Target bitrate (e.g., "192k").
        
    Returns:
        Path to output file.
    """
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-c:a", "aac",
        "-b:a", bitrate,
        "-movflags", "+faststart",
        output_path
    ]
    subprocess.check_call(cmd)
    return output_path


def to_m4a(input_path: str, output_path: str, bitrate: str = AAC_BITRATE) -> str:
    """
    Convert audio to M4A (AAC in MP4 container).
    
    Args:
        input_path: Input audio file.
        output_path: Output M4A file.
        bitrate: Target bitrate.
        
    Returns:
        Path to output file.
    """
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-c:a", "aac",
        "-b:a", bitrate,
        "-f", "ipod",
        output_path
    ]
    subprocess.check_call(cmd)
    return output_path


def to_mp3(input_path: str, output_path: str, bitrate: str = "192k") -> str:
    """
    Convert audio to MP3 format.
    
    Args:
        input_path: Input audio file.
        output_path: Output MP3 file.
        bitrate: Target bitrate.
        
    Returns:
        Path to output file.
    """
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-c:a", "libmp3lame",
        "-b:a", bitrate,
        output_path
    ]
    subprocess.check_call(cmd)
    return output_path


def concatenate(input_files: List[str], output_path: str, output_format: str = "aac") -> str:
    """
    Concatenate multiple audio files into one.
    
    Args:
        input_files: List of audio file paths.
        output_path: Output file path.
        output_format: Output format (aac, m4a, mp3, wav).
        
    Returns:
        Path to output file.
    """
    from pydub import AudioSegment
    
    combined = AudioSegment.silent(duration=0)
    
    for file_path in input_files:
        if os.path.exists(file_path):
            piece = AudioSegment.from_file(file_path)
            combined += piece
    
    # Export to temp WAV first
    temp_wav = output_path + ".temp.wav"
    combined.export(temp_wav, format="wav")
    
    # Convert to final format
    try:
        if output_format in ("aac", "m4a"):
            to_aac(temp_wav, output_path)
        elif output_format == "mp3":
            to_mp3(temp_wav, output_path)
        else:
            os.rename(temp_wav, output_path)
            return output_path
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
    
    return output_path
