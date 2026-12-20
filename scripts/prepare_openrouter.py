"""Generate locally usable e4 runtime chunks from the downloaded Markdown snapshot."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_openrouter_kb import DATA, clean, chunks, digest
from scripts.evaluate_openrouter_offline import improve

BASELINE = ROOT / "data/openrouter_sources.json"
RUNTIME = ROOT / "data/runtime/openrouter"


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def generate(input_dir=DATA, output_dir=RUNTIME, strict_original=False):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = {r["document_id"]: r for r in baseline["sources"]}
    if len(manifest) != len(expected) or {r["document_id"] for r in manifest} != set(expected):
        raise ValueError("需要完整的12篇官方文档，请检查下载结果")
    rows = []
    same_sources = True
    for item in manifest:
        origin = expected[item["document_id"]]
        if item["source_url"] != origin["source_url"]:
            raise ValueError("来源URL不在正式清单中")
        slug = origin["source_url"].split("/docs/")[1][:-3].replace("/", "__")
        raw = (input_dir / "raw" / (slug + ".md")).read_text(encoding="utf-8")
        normalized = clean(raw)
        if digest(raw) != item["raw_sha256"] or digest(normalized) != item["normalized_sha256"]:
            raise ValueError("官方文档文件与本地生成清单不一致，请重新运行构建脚本")
        same_sources &= (item["raw_sha256"] == origin["raw_sha256"] and
                         item["normalized_sha256"] == origin["normalized_sha256"])
        rows.extend(chunks(improve(normalized), item["document_id"]))
    if not rows or len({r["chunk_id"] for r in rows}) != len(rows):
        raise ValueError("修订切片为空或存在重复ID，请检查源文档版本")
    chunk_hash = canonical_hash(rows)
    original = (same_sources and len(rows) == baseline["chunk_count"] and
                chunk_hash == baseline["chunk_sha256"])
    if strict_original and not original:
        raise ValueError("文档版本与原346片段快照不同；请提供合法取得的原版本，或使用当前版本独立初始化")
    blob = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    generated = {
        "version": "v21-revised-346" if original else "v21-revised-local-" + chunk_hash[:12],
        "matches_original": original,
        "documents": manifest,
        "chunk_count": len(rows),
        "chunks_file_sha256": hashlib.sha256(blob).hexdigest(),
        "canonical_chunk_sha256": chunk_hash,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    # Write a complete version, then the corresponding integrity manifest.
    for name, data in [
        ("chunks.json", blob),
        ("manifest.json", (json.dumps(generated, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
    ]:
        temporary = output_dir / (name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(output_dir / name)
    return generated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=RUNTIME)
    parser.add_argument("--strict-original", action="store_true")
    args = parser.parse_args()
    result = generate(args.input_dir, args.output_dir, args.strict_original)
    print(json.dumps({k: result[k] for k in ("version", "matches_original", "chunk_count")},
                     ensure_ascii=False))
