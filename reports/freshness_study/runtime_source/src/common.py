"""Shared configuration, provenance and atomic artifact utilities."""
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def config(path=None):
    p = Path(path) if path else ROOT / 'configs/default.json'
    cfg = json.loads(p.read_text())
    cfg['_config_path'] = str(p.resolve())
    return cfg


def path(cfg, key):
    p = Path(cfg[key])
    return p if p.is_absolute() else ROOT / p


def digest(file):
    h = hashlib.sha256()
    with open(file, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(file, obj):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=file.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        name = f.name
    os.replace(name, file)


def provenance(cfg):
    proc = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                git_commit=proc.stdout.strip() if proc.returncode == 0 else None,
                config=cfg, lock_sha256=digest(ROOT / 'uv.lock'))
