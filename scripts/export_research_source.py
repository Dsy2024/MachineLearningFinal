"""Create a source-only migration ZIP without Git history or competition data."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def allowed_sources(root=ROOT):
    paths=[]
    for folder,pattern in [('src','*.py'),('tests','*.py'),('configs','*.json'),('requirements','*.txt'),('scripts','*.py'),('docs','*.md')]:
        paths.extend(p for p in (root/folder).rglob(pattern) if '__pycache__' not in p.parts)
    for name in ['pyproject.toml','uv.lock','.python-version','README.md','.gitignore','docs/STATISTICAL_RESEARCH.md','docs/DATA_MANAGEMENT.md','scripts/export_research_source.py']:
        p=root/name
        if p.is_file():paths.append(p)
    return sorted(set(paths))


def export(output):
    output=Path(output)
    if output.exists():raise FileExistsError(f'Refusing to overwrite {output}')
    paths=allowed_sources();manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,p.relative_to(ROOT))
        z.writestr('SOURCE_EXPORT_MANIFEST.json',json.dumps(manifest,indent=2))
        z.writestr('PUBLICATION_REVIEW_REQUIRED.txt','This export excludes datasets/models/reports/history and credential files by path. Review every source/config for embedded secrets, machine paths, licensing, and competition disclosure rules before publishing. It is not an assertion that publication is authorized. Transfer licensed data privately.\n')
    return dict(files=len(paths),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),output=str(output))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args();print(json.dumps(export(args.output),indent=2))
