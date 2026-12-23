"""将 ModelDesk Markdown 文档可重复地写入独立 Chroma Collection。"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tooling.knowledge_documents import KNOWLEDGE_DIR, load_documents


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
