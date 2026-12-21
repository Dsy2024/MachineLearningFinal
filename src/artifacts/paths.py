"""Portable model pointers; retain historical provenance in serialized bundles."""
import json
from pathlib import Path, PureWindowsPath

import joblib

from src.common import ROOT, digest, path


def model_path(pointer, project_root=ROOT):
    pointer = Path(pointer)
    record = json.loads(pointer.read_text())
    if not record.get('version'):
        raise ValueError('Model pointer lacks version; import a verified versioned pointer before inference')
    name = Path(record['file'])
    windows = PureWindowsPath(record['file'])
    absolute = name.is_absolute() or windows.is_absolute()
    basename = windows.name if windows.is_absolute() else name.name
    if not absolute and ('..' in name.parts or '\\' in str(name)):
        raise ValueError('Unsafe relative model pointer')
    # New pointers are relative to models/. Legacy absolute pointers can only
    # relocate to the same basename, never another model or a latest-file guess.
    candidates = [name] if absolute else [pointer.parent/name, Path(project_root)/name]
    if absolute: candidates.append(pointer.parent/basename)
    for file in candidates:
        if file.is_file():
            if record.get('sha256') and digest(file) != record['sha256']:
                raise ValueError(f'Model pointer hash mismatch: {file}')
            return file.resolve(), record
    raise FileNotFoundError('Recorded model is missing. Import the teammate artifact bundle; git pull does not download artifacts.')


def load_model(cfg):
    file, pointer = model_path(path(cfg, 'artifacts')/'models/current.json')
    bundle = joblib.load(file)  # trusted local/team model only
    if bundle['version'] != pointer['version']:
        raise ValueError('Model version differs from current.json; refusing a mixed deployment')
    bundle = dict(bundle)
    if bundle.get('source_archive'):
        old = Path(bundle['source_archive'])
        basename = PureWindowsPath(bundle['source_archive']).name if '\\' in bundle['source_archive'] else old.name
        archive = old if old.is_file() else file.parent/basename
        if archive.is_file():
            if bundle.get('source_archive_sha256') and digest(archive) != bundle['source_archive_sha256']:
                raise ValueError('Model source archive hash mismatch')
            bundle['source_archive'] = str(archive.resolve())
    return bundle, str(file)
