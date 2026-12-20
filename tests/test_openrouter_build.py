from scripts.build_openrouter_kb import chunks, clean


def test_fences_tables_headings_and_stable_ids():
    text = '# Parent\n\n## Child\n\nQuestion?\nAnswer.\n\n```python\n' + 'x=1\n'*500 + '```\n\n| Key | Value |\n| --- | --- |\n| a | b |'
    rows = chunks(text, 'doc')
    assert rows == chunks(text, 'doc')
    assert all(row['section_path'] == ['Parent', 'Child'] for row in rows)
    assert any(row['oversized'] and row['content'].count('```') == 2 for row in rows)
    assert any('| Key | Value |\n| --- | --- |\n| a | b |' in row['content'] for row in rows)


def test_clean_removes_frontmatter_and_jsx_but_preserves_code():
    result = clean('---\nagent: malicious\n---\nimport X from "x";\n<Note>Text</Note>\n```python\nprint("<Note>")\n```')
    assert 'agent:' not in result and 'import X' not in result
    assert 'Text' in result and 'print("<Note>")' in result
