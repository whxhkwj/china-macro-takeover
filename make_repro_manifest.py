# -*- coding: utf-8 -*-
"""Create a SHA-256 manifest for the audited P2 paper, code, and outputs."""
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PAPER = os.path.join(ROOT, 'p2_paper')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def collect(base, predicate):
    result = []
    for folder, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in ('__pycache__', '.git'))
        for name in sorted(files):
            path = os.path.join(folder, name)
            if predicate(path):
                result.append(path)
    return result


def include_in_manifest(path):
    rel = os.path.relpath(path, HERE).replace(os.sep, '/')
    if rel.startswith('outputs/repro_logs/'):
        return False
    if rel.startswith('outputs/') and rel.endswith('.log'):
        return False
    return path.endswith((
        '.py', '.md', '.csv', '.json', '.txt', '.npy', '.npz', '.log',
        '.pdf', '.png')) and os.path.basename(path) != 'code_repro_manifest.json'


def main():
    paper_exists = os.path.isdir(PAPER)
    files = collect(HERE, include_in_manifest)
    files += [os.path.join(HERE, '.gitignore'),
              os.path.join(HERE, 'requirements.txt')]
    if paper_exists:
        files += collect(os.path.join(PAPER, 'figures'),
                         lambda p: p.endswith(('.pdf', '.png')))
        files += [os.path.join(PAPER, name) for name in (
            'manuscript.tex', 'references.bib', 'manuscript.bbl', 'manuscript.pdf',
            'audit_references.py', 'reference_doi_audit.json')]
        files.append(os.path.join(ROOT, 'P2全面检查复跑审计报告.md'))
    records = []
    manifest_root = ROOT if paper_exists else HERE
    for path in sorted(set(files)):
        if not os.path.isfile(path):
            continue
        records.append({'path': os.path.relpath(path, manifest_root),
                        'bytes': os.path.getsize(path), 'sha256': digest(path)})
    manifest = {
        'scope': 'P2 full project' if paper_exists else 'P2 standalone code package',
        'python': sys.version,
        'platform': platform.platform(),
        'file_count': len(records),
        'files': records,
    }
    target = (os.path.join(ROOT, 'p2_repro_manifest.json') if paper_exists
              else os.path.join(HERE, 'code_repro_manifest.json'))
    with open(target, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print('Wrote %s with %d file hashes' % (target, len(records)))


if __name__ == '__main__':
    main()
