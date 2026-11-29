
"""
embeddings.py
-------------
HuggingFace sentence-transformers wrapper.
Default model: all-MiniLM-L6-v2 (384-dimensional embeddings).
"""

import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger


def get_embedding_model(
    model_name: str = None,
    device: str = None,
    normalize: bool = True,
) -> HuggingFaceEmbeddings:

    model_name = model_name or os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Automatically select GPU or CPU
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Loading embedding model: {model_name} on {device}")

    model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": normalize,
            "batch_size": 16,
        },
    )

    logger.info("Embedding model loaded successfully")
    return model
