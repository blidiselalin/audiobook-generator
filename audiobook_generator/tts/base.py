"""
Base TTS class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class BaseTTS(ABC):
    """Abstract base class for TTS models."""
    
    def __init__(self, device: str = "auto"):
        self.device = self._resolve_device(device)
        self._loaded = False
    
    def _resolve_device(self, device: str) -> str:
        """Resolve 'auto' device to actual device."""
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device
    
    @abstractmethod
    def load(self) -> None:
        """Load the model."""
        pass
    
    @abstractmethod
    def generate(
        self,
        text: str,
        output_path: str,
        **kwargs,
    ) -> str:
        """
        Generate speech from text.
        
        Args:
            text: Text to convert to speech.
            output_path: Path to save audio file.
            **kwargs: Model-specific options.
            
        Returns:
            Path to generated audio file.
        """
        pass
    
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
