#!/usr/bin/env python3
"""Verify published bytes against original run manifests and package checksums."""
import argparse, ast, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();d=a.data.resolve()
    checked=0
    for line in (d/'SHA256SUMS.txt').read_text().splitlines():
        expected,name=line.split('  ',1)
        path=(d/name).resolve()
        if d not in path.parents: raise ValueError('Unsafe manifest path')
        check(path,expected);checked+=1
    code=0
    for scope in ('SHAN','Unified'):
        for name,h in json.loads((ROOT/'audit'/scope/'Code_SHA256.json').read_text()).items():
            f=ROOT/'source'/scope/name
            check(f,h);ast.parse(f.read_text(encoding='utf-8-sig'));code+=1
        m=json.loads((d/'run_outputs'/scope/'00_Audit/Run_manifest.json').read_text())
        check(d/'data/reference/N_2016_2025_GEE_UTF8.csv',m['raw_points_sha256'])
        for e in m['inputs']:
            check(d/'data/samples'/Path(e['csv']).name,e['csv_sha256'])
            check(d/'data/images'/Path(e['raster']).name,e['raster_sha256'])
    print(json.dumps({'package_files_checked':checked,'original_python_files_checked':code,'original_inputs_match_both_runs':True},indent=2))
if __name__=='__main__': main()
