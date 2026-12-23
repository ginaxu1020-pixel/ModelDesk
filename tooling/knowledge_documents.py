"""Load the bundled ModelDesk mock knowledge documents without storage dependencies."""
from pathlib import Path


KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge" / "modeldesk"


def load_documents(root=KNOWLEDGE_DIR):
    documents = []
    ids = set()
    for path in sorted(Path(root).rglob("*.md")):
        raw = path.read_text(encoding="utf-8")
        parts = raw.split("---", 2)
        if len(parts) != 3 or parts[0].strip():
            raise ValueError(f"缺少 front matter: {path}")
        metadata = {}
        for line in parts[1].strip().splitlines():
            key, separator, value = line.partition(":")
            if not separator:
                raise ValueError(f"元数据格式错误: {path}")
            metadata[key.strip()] = value.strip()
        required = ("document_id", "title", "category", "version", "tags", "source")
        if any(not metadata.get(key) for key in required):
            raise ValueError(f"元数据缺失: {path}")
        if metadata["document_id"] in ids:
            raise ValueError(f"document_id 重复: {metadata['document_id']}")
        ids.add(metadata["document_id"])
        tags = metadata["tags"]
        if not (tags.startswith("[") and tags.endswith("]")):
            raise ValueError(f"tags 格式错误: {path}")
        metadata["tags"] = [tag.strip() for tag in tags[1:-1].split(",") if tag.strip()]
        metadata["content"] = parts[2].strip()
        if not metadata["content"]:
            raise ValueError(f"内容为空: {path}")
        documents.append(metadata)
    return documents
