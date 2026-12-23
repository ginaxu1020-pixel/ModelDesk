"""Release fingerprint over executable source and public configuration only."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_identity():
    files = []
    for directory in ('api', 'agents', 'core', 'memory', 'tooling', 'config', 'skills'):
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file()
                     and p.suffix in ('.py', '.json', '.md', '.yaml', '.yml') and '__pycache__' not in p.parts)
    files.extend(ROOT/name for name in ('Dockerfile', 'docker-compose.yml', 'requirements.txt',
                                        'requirements-hybrid.txt', '.env.example') if (ROOT/name).is_file())
    hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(files))}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {'runtime_sha256': digest, 'files': hashes}
