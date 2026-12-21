"""Portable final-model/input sharing; synthetic fixtures are not market results."""
import json
import shutil
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.common import ROOT, config, digest, json_write
from src.artifacts.paths import load_model,model_path
from src.artifacts.sharing import CRITICAL,export_bundle,import_bundle
from src.artifacts.inference import predict_shared
from src.models.registry import make_model


@pytest.fixture
def team(tmp_path):
    owner=tmp_path/'owner';receiver=tmp_path/'receiver'
    for root in [owner,receiver]:
        for rel in CRITICAL.values():
            (root/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,root/rel)
    cfg=config();cfg['artifacts']=str(owner/'artifacts')
    ids=[str(1000+i) for i in range(100)]
    x=pd.DataFrame({'feature':np.linspace(-1,1,100),'stock_id':ids})
    model=make_model('ridge',['feature'],cfg);model.fit(x,np.linspace(-.01,.01,100))
    bundle=dict(models={'ridge':model},choice='ridge',features=['feature'],calibration={},version='team-v1',
                **{k:digest(owner/rel) for k,rel in CRITICAL.items()})
    folder=owner/'artifacts/models';folder.mkdir(parents=True)
    file=folder/'team-v1.joblib';joblib.dump(bundle,file)
    snapshot=owner/'artifacts/predictions/2026-11-17/input';snapshot.mkdir(parents=True)
    features=x.iloc[:50].copy();features['date']='2026-11-17';features.to_csv(snapshot/'features.csv',index=False)
    raw=model.predict(features[['feature','stock_id']])
    pd.DataFrame({'stock_id':features.stock_id,'signal':raw,'prediction':(raw>0).astype(int)}).to_csv(snapshot/'signals.csv',index=False)
    ref=snapshot/'submission_2026-11-17.csv'
    pd.DataFrame({'id':features.stock_id,'2026-11-17':(raw>0).astype(int)}).to_csv(ref,index=False,encoding='utf-8-sig')
    meta=dict(prediction_date='2026-11-17',model_version=bundle['version'],model_choice='ridge',model_sha256=digest(file),
              model_file=str(file),snapshot=str(snapshot),file=str(ref),sha256=digest(ref))
    json_write(snapshot/'metadata.json',meta)
    return owner,receiver,cfg,snapshot/'metadata.json',ref.read_bytes()


def test_relocated_final_model_exact_csv_without_version_store(team):
    owner,receiver,cfg,metadata,reference=team
    archive=owner/'final-model.zip';exported=export_bundle(cfg,archive,metadata,root=owner)
    imported=import_bundle({'artifacts':str(receiver/'artifacts')},archive,exported['sha256'],root=receiver)
    release=Path(imported['release']);shutil.rmtree(owner)
    output=receiver/'submissions/result.csv'
    result=predict_shared(release,'2026-11-17',output,project_root=receiver)
    assert result['exact_csv_match'] and output.read_bytes()==reference
    assert not (release/'version_store').exists()
    assert load_model({'artifacts':str(release)})[0]['version']=='team-v1'
    with pytest.raises(FileExistsError):predict_shared(release,'2026-11-17',output,project_root=receiver)
    with pytest.raises(ValueError,match='Expected one'):
        predict_shared(release,'2026-11-18',receiver/'submissions/other.csv',project_root=receiver)


def test_archive_and_input_tampering_rejected(team):
    owner,receiver,cfg,metadata,_=team
    archive=owner/'model.zip';exported=export_bundle(cfg,archive,metadata,root=owner)
    received={'artifacts':str(receiver/'artifacts')}
    with pytest.raises(ValueError,match='SHA256'):import_bundle(received,archive,'0'*64,root=receiver)
    release=Path(import_bundle(received,archive,exported['sha256'],root=receiver)['release'])
    (release/'predictions/2026-11-17/input/features.csv').write_text('corrupted input')
    with pytest.raises(ValueError,match='corrupt imported'):
        predict_shared(release,'2026-11-17',receiver/'submissions/result.csv',project_root=receiver)
    assert not (receiver/'submissions/result.csv').exists()


def test_source_mismatch_rejected(team):
    owner,receiver,cfg,metadata,_=team
    archive=owner/'model.zip';exported=export_bundle(cfg,archive,metadata,root=owner)
    release=import_bundle({'artifacts':str(receiver/'artifacts')},archive,exported['sha256'],root=receiver)['release']
    (receiver/'src/models/registry.py').write_text('changed source')
    with pytest.raises(ValueError,match='code/environment differs'):
        predict_shared(release,'2026-11-17',receiver/'submissions/result.csv',project_root=receiver)


def test_metadata_is_required(team):
    owner,_,cfg,_,_=team
    with pytest.raises(ValueError,match='requires --metadata'):
        export_bundle(cfg,owner/'missing.zip',None,root=owner)


def test_unsafe_and_duplicate_archives_rejected(team):
    owner,receiver,_,_,_=team
    for idx,names in enumerate([['../escape'],['payload/a','payload/a']]):
        file=owner/f'unsafe{idx}.zip'
        with zipfile.ZipFile(file,'w') as z:
            for name in names:
                if name in z.namelist():
                    with pytest.warns(UserWarning,match='Duplicate name'):z.writestr(name,'unsafe')
                else:z.writestr(name,'unsafe')
        with pytest.raises(ValueError,match='Unsafe|Duplicate'):
            import_bundle({'artifacts':str(receiver/'artifacts')},file,digest(file),root=receiver)
        assert not (receiver/'escape').exists()


def test_portable_pointer_hash_and_traversal(tmp_path):
    model=tmp_path/'v.joblib';model.write_bytes(b'model')
    pointer=tmp_path/'current.json'
    for old in ['/previous-computer/models/v.joblib',r'C:\previous\models\v.joblib']:
        json_write(pointer,dict(file=old,version='v',sha256=digest(model)))
        assert model_path(pointer)[0]==model
    json_write(pointer,dict(file='v.joblib',version='v',sha256='0'*64))
    with pytest.raises(ValueError,match='hash mismatch'):model_path(pointer)
    json_write(pointer,dict(file='../v.joblib',version='v'))
    with pytest.raises(ValueError,match='Unsafe'):model_path(pointer)


def test_missing_or_different_pointer_version_rejected(tmp_path):
    folder=tmp_path/'models';folder.mkdir();joblib.dump({'version':'actual'},folder/'v.joblib')
    pointer=folder/'current.json';json_write(pointer,dict(file='v.joblib'))
    with pytest.raises(ValueError,match='lacks version'):model_path(pointer)
    json_write(pointer,dict(file='v.joblib',version='different'))
    with pytest.raises(ValueError,match='version differs'):load_model({'artifacts':str(tmp_path)})
