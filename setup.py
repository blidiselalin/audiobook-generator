"""
Setup script for audiobook_generator package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="audiobook-generator",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Generate audiobooks using free Hugging Face TTS models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/audiobook-generator",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "transformers>=4.36.0",
        "openai-whisper>=20231117",
        "datasets>=2.16.0",
        "scipy>=1.11.0",
        "pydub>=0.25.1",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "black>=24.0.0",
            "mypy>=1.8.0",
        ],
        "coqui": [
            "TTS>=0.22.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "audiobook=audiobook_generator.__main__:main",
        ],
    },
)
