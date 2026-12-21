"""Share an exact final-model/input pair. No history database or model activation."""
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import joblib

from src.common import ROOT, digest, json_write

CRITICAL = {'model_code_sha256': 'src/models/registry.py', 'lock_sha256': 'uv.lock'}


def artifact_dir(cfg, root=ROOT):
    p = Path(cfg['artifacts'])
    return p if p.is_absolute() else Path(root)/p


def export_bundle(cfg, output, metadata, root=ROOT):
    """Pin both model and inputs from one saved submission, never current.json."""
    if metadata is None:
        raise ValueError('Shared model export requires --metadata to pin the exact model and input')
    from src.monitoring.prediction_diagnostics import load_evidence
    output=Path(output)
    if output.exists(): raise FileExistsError(f'Refusing to overwrite {output}')
    meta,model,features,signals,submission,freshness=load_evidence(metadata)
    bundle=joblib.load(model)  # trusted local/team artifact, already hash-verified
    if bundle['version']!=meta['model_version'] or bundle['choice']!=meta['model_choice']:
        raise ValueError('Submission metadata and model differ')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        work=Path(work);payload=work/'payload';models=payload/'models';models.mkdir(parents=True)
        name=bundle['version']+'.joblib'
        shutil.copyfile(model,models/name)
        json_write(models/'current.json',dict(file=name,version=bundle['version'],sha256=digest(model)))
        # Only used to prevent the recipient writing outputs into its data tree.
        data_root=Path(cfg.get('data_root','data'))
        if data_root.is_absolute():
            data_root=data_root.relative_to(root) if data_root.is_relative_to(root) else Path('data')
        json_write(payload/'runtime_config.json',dict(data_root=str(data_root)))
        folder=payload/'predictions'/meta['prediction_date']/Path(meta['snapshot']).name
        folder.mkdir(parents=True)
        for source,filename in [(features,'features.csv'),(signals,'signals.csv'),
            (submission,f'submission_{meta["prediction_date"]}.csv'),(freshness,'feature_freshness.csv')]:
            if source.is_file(): shutil.copyfile(source,folder/filename)
        json_write(folder/'metadata.json',meta)
        files={str(p.relative_to(payload)):dict(sha256=digest(p),bytes=p.stat().st_size)
               for p in sorted(payload.rglob('*')) if p.is_file()}
        contract={k:bundle.get(k) for k in ['version','choice',*CRITICAL]}
        manifest=dict(schema=1,profile='inference',model_contract=contract,
                      model_sha256=digest(model),files=files)
        archive=work/'release.zip'
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('TEAM_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
            for rel in files: z.write(payload/rel,'payload/'+rel)
        os.link(archive,output)
    return dict(file=str(output),sha256=digest(output),model_version=bundle['version'],files=len(files),
                next_step='Import, then run scripts/predict_shared.py; no version_store or activation needed')


def safe_entries(z):
    names=set()
    for entry in z.infolist():
        p=PurePosixPath(entry.filename)
        if p.is_absolute() or '..' in p.parts or '\\' in entry.filename or ':' in entry.filename:
            raise ValueError('Unsafe ZIP path')
        if (entry.external_attr>>16)&0o170000==0o120000: raise ValueError('ZIP symlinks are forbidden')
        if entry.filename in names: raise ValueError('Duplicate ZIP member')
        if entry.is_dir(): raise ValueError('Unexpected directory entry')
        names.add(entry.filename)
    if sum(e.file_size for e in z.infolist())>20*1024**3: raise ValueError('Shared archive exceeds 20 GiB')
    return names


def unpack_verified(file,destination,expected_sha):
    file=Path(file)
    if digest(file)!=expected_sha: raise ValueError('Archive SHA256 differs from teammate-provided value')
    with zipfile.ZipFile(file) as z:
        names=safe_entries(z);manifest=json.loads(z.read('TEAM_MANIFEST.json'))
        # audit is the legacy name of an already-exported model/input package.
        if manifest.get('schema')!=1 or manifest.get('profile') not in ['inference','audit']:
            raise ValueError('Unsupported shared model archive')
        listed=set(manifest['files'])
        if any(not n or (n!='runtime_config.json' and PurePosixPath(n).parts[0] not in ['models','predictions']) for n in listed):
            raise ValueError('Unexpected payload location')
        if names!={'TEAM_MANIFEST.json'}|{'payload/'+n for n in listed}:
            raise ValueError('Archive manifest/member set differs')
        for rel,detail in manifest['files'].items():
            content=z.read('payload/'+rel)
            if hashlib.sha256(content).hexdigest()!=detail['sha256'] or len(content)!=detail['bytes']:
                raise ValueError(f'Payload hash/size mismatch: {rel}')
            target=Path(destination)/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
    return manifest


def import_bundle(cfg,file,sha256,root=ROOT):
    if len(sha256)!=64 or any(c not in '0123456789abcdef' for c in sha256):
        raise ValueError('Expected lowercase 64-character SHA256')
    releases=artifact_dir(cfg,root)/'team/releases';releases.mkdir(parents=True,exist_ok=True)
    target=releases/sha256
    if target.exists(): raise FileExistsError('Already imported; use this release with predict_shared.py')
    with tempfile.TemporaryDirectory(dir=releases) as staging:
        manifest=unpack_verified(file,staging,sha256)
        json_write(Path(staging)/'TEAM_MANIFEST.json',manifest)
        os.rename(staging,target)
    return dict(release=str(target),sha256=sha256,next_step='Run scripts/predict_shared.py')


def verify_release(release):
    release=Path(release);manifest=json.loads((release/'TEAM_MANIFEST.json').read_text())
    if manifest.get('schema')!=1 or manifest.get('profile') not in ['inference','audit']:
        raise ValueError('Unsupported shared model archive')
    for rel,detail in manifest['files'].items():
        p=PurePosixPath(rel)
        if p.is_absolute() or '..' in p.parts or '\\' in rel or ':' in rel: raise ValueError('Unsafe release path')
        file=release/rel
        if file.is_symlink() or not file.resolve().is_relative_to(release.resolve()) or not file.is_file() or digest(file)!=detail['sha256']:
            raise ValueError(f'Missing/corrupt imported file: {rel}')
    return manifest
