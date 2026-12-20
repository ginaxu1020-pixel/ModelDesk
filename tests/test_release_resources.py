"""Verify release initialization without downloading any external resources."""
import json

import pytest

from scripts import prepare_openrouter as prepare
from scripts.build_openrouter_kb import digest
from tooling.openrouter_knowledge import load_chunks


def test_local_runtime_manifest_and_integrity(tmp_path):
    source = tmp_path / "source"
    raw_dir = source / "raw"
    raw_dir.mkdir(parents=True)
    baseline = json.loads(prepare.BASELINE.read_text(encoding="utf-8"))
    manifest = []
    for index, origin in enumerate(baseline["sources"]):
        slug = origin["source_url"].split("/docs/")[1][:-3].replace("/", "__")
        text = f"# Synthetic chapter {index}\n\nThis is an original test fixture."
        (raw_dir / (slug + ".md")).write_text(text, encoding="utf-8")
        manifest.append({**origin, "raw_sha256": digest(text), "normalized_sha256": digest(text)})
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "runtime"
    with pytest.raises(ValueError):
        prepare.generate(source, out, strict_original=True)
    generated = prepare.generate(source, out)
    assert generated["matches_original"] is False
    rows = load_chunks(out / "chunks.json", out / "manifest.json")
    assert len(rows) == 12 and all(row["version"] == generated["version"] for row in rows)
    (out / "chunks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_chunks(out / "chunks.json", out / "manifest.json")
