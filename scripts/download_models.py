"""Explicit first-use download of BGE-M3 (CPU) and Chroma's MiniLM cache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.embedding_service import local_config


def main():
    from sentence_transformers import SentenceTransformer
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    config = local_config().canonical()
    # This command is the explicit network-enabled setup step. Runtime stays offline.
    model = SentenceTransformer(config.model, revision=config.revision,
                                device=config.device, cache_folder=config.cache_folder,
                                local_files_only=False)
    if model.encode(["ModelDesk initialization"], normalize_embeddings=True).shape != (1, 1024):
        raise RuntimeError("BGE-M3 embedding dimension mismatch")
    # Chroma uses this client-side ONNX embedding for episodic/profile memory.
    ONNXMiniLM_L6_V2()(["ModelDesk initialization"])
    print("BGE-M3 and MiniLM caches ready")


if __name__ == "__main__":
    main()
