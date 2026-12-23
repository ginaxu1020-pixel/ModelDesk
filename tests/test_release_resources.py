"""Verify release initialization without downloading any external resources."""
import json
import shutil

import pytest
import yaml

from scripts import prepare_openrouter as prepare
from scripts.build_openrouter_kb import digest
from tooling.openrouter_knowledge import load_chunks
from core import release_identity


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


def test_portable_deployment_defaults_and_identity(tmp_path, monkeypatch):
    root = release_identity.ROOT
    identity = release_identity.runtime_identity()
    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    env = compose["services"]["app"]["environment"]
    assert env["MODELDESK_INTENT_STRATEGY"].endswith(":-structured}")
    assert env["MODELDESK_OPENROUTER_RAG_MODE"].endswith(":-fast}")
    assert env["MODELDESK_RAG_PRELOAD"].endswith(":-true}")
    assert env["MODELDESK_EVIDENCE_TRACE"].endswith(":-false}")
    assert env["MODELDESK_MEMORY_TRACE"].endswith(":-false}")
    assert "./data/agent_demo:/app/data/agent_demo" in compose["services"]["app"]["volumes"]
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY Dockerfile docker-compose.yml .env.example ./" in dockerfile
    assert "USER modeldesk" in dockerfile
    assert "!.env.example" in (root / ".dockerignore").read_text(encoding="utf-8")
    assert "docker-compose.modeldesk.yml" not in identity["files"]
    for name in identity["files"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    monkeypatch.setattr(release_identity, "ROOT", tmp_path)
    assert release_identity.runtime_identity() == identity
