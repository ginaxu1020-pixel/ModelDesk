"""将 ModelDesk Markdown 文档可重复地写入独立 Chroma Collection。"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KNOWLEDGE_DIR = ROOT / "data" / "knowledge" / "modeldesk"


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-path", default=str(ROOT / "data" / "chroma_modeldesk"))
    parser.add_argument("--chroma-host", help="显式指定 ModelDesk 专用 Chroma 服务；省略时只写本地路径")
    parser.add_argument("--chroma-port", type=int, default=8011)
    parser.add_argument("--collection", default="modeldesk_knowledge_v1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    documents = load_documents()
    print(f"validated_documents={len(documents)} collection={args.collection}")
    if args.dry_run:
        return
    from tooling.knowledge_base import KnowledgeBase
    os.environ["MODELDESK_SEED_DEMO_DOCS"] = "false"
    kb = KnowledgeBase(chroma_host=args.chroma_host or "localhost", chroma_port=args.chroma_port,
                       chroma_path=args.chroma_path, collection_name=args.collection,
                       force_local=not bool(args.chroma_host))
    if args.chroma_host and not kb._use_server:
        raise RuntimeError("指定的 Chroma 服务不可用；未执行入库")
    chunks = kb.add_documents(documents)
    print(f"upserted_chunks={chunks} collection_count={kb.doc_count}")


if __name__ == "__main__":
    main()
