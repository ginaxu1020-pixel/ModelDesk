"""Isolated, allowlisted OpenRouter snapshots and Markdown block chunking."""
import argparse
import hashlib
import json
import re
import statistics
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PATHS = ('quickstart', 'api_reference/authentication', 'api_reference/overview',
         'api_reference/parameters', 'guides/overview/models', 'api_reference/models',
         'api_reference/limits', 'api_reference/errors-and-debugging', 'api_reference/streaming',
         'guides/features/tool-calling', 'faq', 'guides/routing/model-fallbacks')
DATA = ROOT / 'data/openrouter_v21'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def clean(raw):
    text = re.sub(r'\A---\s*\n.*?\n---\s*\n', '', raw, count=1, flags=re.S)
    output, fenced = [], False
    for line in text.splitlines():
        if re.match(r'^\s*(```|~~~)', line):
            fenced = not fenced
        if not fenced:
            if line.startswith('import ') or line.startswith('> Fetch the complete documentation index') or line.startswith('> ## Documentation Index'):
                continue
            line = re.sub(r'</?[A-Z][^>]*>', '', line)
        output.append(line)
    return '\n'.join(output).strip()


def improve(text):
    # Exported Mintlify accordions are plain blockquotes, not JSX: restore FAQ boundaries.
    text = re.sub(r'(?m)^> \[accordion\] (.+)$', r'### \1', text)
    text = re.sub(r'(?m)^> ?', '', text)
    text = '\n'.join(x for x in text.splitlines() if 'Use this file to discover all available pages' not in x)
    # Split oversized tables by rows, preserving the two header lines.
    def table(match):
        lines = match.group().strip().splitlines()
        groups, current = [], lines[:2]
        for row in lines[2:]:
            if sum(map(len, current)) + len(row) > 1400 and len(current) > 2:
                groups.append('\n'.join(current)); current = lines[:2]
            current.append(row)
        groups.append('\n'.join(current))
        return '\n\n'.join(groups)+'\n'
    text = re.sub(r'(?m)^\|.*\n\|[ :|\-]+\n(?:\|.*\n?)+', table, text)
    # Sentence splitting outside fences; code stays atomic even if oversized.
    result, fenced = [], False
    for line in text.splitlines():
        if re.match(r'^\s*(```|~~~)', line): fenced = not fenced
        if len(line) > 1400 and not fenced and not line.startswith('|'):
            result.extend(re.split(r'(?<=[.!?])\s+', line))
        else: result.append(line)
    return '\n'.join(result)


def chunks(text, document_id, target=1500):
    """Keep fences/tables/paragraphs atomic. Oversized atomic blocks are explicit."""
    lines = text.splitlines()
    headings, blocks, paragraph = [], [], []
    def flush():
        if paragraph:
            blocks.append(('paragraph', '\n'.join(paragraph)))
            paragraph.clear()
    i = 0
    while i < len(lines):
        line = lines[i]
        heading = re.match(r'^(#{1,6})\s+(.+)', line)
        if heading:
            flush()
            level = len(heading[1])
            headings = headings[:level-1] + [heading[2]]
            blocks.append(('heading', list(headings)))
            i += 1
        elif re.match(r'^\s*(```|~~~)', line):
            flush()
            marker = re.match(r'^\s*(`{3,}|~{3,})', line)[1]
            code = [line]
            i += 1
            while i < len(lines):
                code.append(lines[i]); i += 1
                if re.match(r'^\s*' + re.escape(marker) + r'\s*$', code[-1]):
                    break
            blocks.append(('code', '\n'.join(code)))
        elif '|' in line and i + 1 < len(lines) and re.match(r'^\s*\|?\s*:?-{3}', lines[i+1]):
            flush(); table = [line]; i += 1
            while i < len(lines) and '|' in lines[i]:
                table.append(lines[i]); i += 1
            blocks.append(('table', '\n'.join(table)))
        elif not line.strip():
            flush(); i += 1
        else:
            paragraph.append(line); i += 1
    flush()
    result, section, pending = [], [], []
    def emit():
        if pending:
            body = '\n\n'.join(pending)
            content = (' > '.join(section) + '\n\n' + body).strip()
            identity = digest(json.dumps([document_id, section, body], ensure_ascii=False))
            result.append({'document_id': document_id, 'chunk_id': identity,
                           'section_path': list(section), 'content': content,
                           'oversized': len(content) > target})
            pending.clear()
    for kind, value in blocks:
        if kind == 'heading':
            emit(); section = value
        else:
            if pending and sum(map(len, pending)) + len(value) > target:
                emit()
            pending.append(value)
            if len(value) > target:
                emit()  # never split an atomic block; flag oversized for review
    emit()
    return result


def stats(items):
    lengths = sorted(map(len, items))
    return {'chunks': len(items), 'min_chars': min(lengths, default=0),
            'median_chars': statistics.median(lengths) if lengths else 0,
            'max_chars': max(lengths, default=0), 'over_1500': sum(n > 1500 for n in lengths),
            'duplicates': len(items)-len(set(items)),
            'unbalanced_fences': sum(len(re.findall(r'(?m)^\s*```', x)) % 2 for x in items)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    for folder in ('raw', 'normalized'):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    manifest, all_chunks, fixed, failures = [], [], [], []
    from tooling.knowledge_base import KnowledgeBase
    kb = object.__new__(KnowledgeBase)
    for slug in PATHS:
        name = slug.replace('/', '__')
        path = DATA / 'raw' / (name + '.md')
        url = 'https://openrouter.ai/docs/' + slug + '.md'
        if args.fetch and not path.exists():
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'ModelDesk-local-research/2.1'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    raw = response.read().decode('utf-8')
                if '<html' in raw[:500].lower():
                    raise ValueError('HTML returned instead of Markdown')
                path.write_text(raw, encoding='utf-8')
            except Exception as ex:
                failures.append({'url': url, 'error': type(ex).__name__}); continue
        if not path.exists():
            failures.append({'url': url, 'error': 'snapshot_missing'}); continue
        raw = path.read_text(encoding='utf-8')
        normalized = clean(raw)
        (DATA/'normalized'/(name+'.md')).write_text(normalized, encoding='utf-8')
        doc_id = 'openrouter-' + slug.replace('/', '-')
        rows = chunks(normalized, doc_id)
        for row in rows:
            row.update(source=url, document_type='markdown', content_hash=digest(row['content']))
        all_chunks.extend(rows)
        fixed.extend(kb._chunk_text(normalized, chunk_size=500))
        manifest.append({'document_id': doc_id, 'source_url': url, 'retrieved_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                         'raw_sha256': digest(raw), 'normalized_sha256': digest(normalized),
                         'title': next(iter(re.findall(r'(?m)^# (.+)', normalized)), slug),
                         'document_type': 'markdown', 'license_status': 'unconfirmed-local-only'})
    quality = {'documents': len(manifest), 'expected_documents': 12, 'failures': failures,
               'fixed_500': stats(fixed), 'structured': stats([r['content'] for r in all_chunks]),
               'policy': 'atomic blocks may exceed 1500; no silent truncation; manual review required',
               'faq_table_integrity': 'block grouping tested; semantic completeness requires source review'}
    for filename, value in [('manifest.json', manifest), ('chunks.json', all_chunks), ('quality.json', quality)]:
        (DATA/filename).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(quality, ensure_ascii=False))


if __name__ == '__main__':
    main()
