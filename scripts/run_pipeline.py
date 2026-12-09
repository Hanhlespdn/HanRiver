#!/usr/bin/env python3
"""Run one archived V14 snapshot without editing its source or scientific settings."""
import argparse
import importlib.metadata as md
import json
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='Extracted Zenodo package root')
    p.add_argument('--scope', choices=['SHAN', 'Unified'], required=True)
    p.add_argument('--output', type=Path, required=True, help='New or dedicated output directory')
    p.add_argument('--mode', choices=['CHECK_ONLY', 'FULL'], default='CHECK_ONLY')
    a = p.parse_args()
    data, out = a.data.resolve(), a.output.resolve()
    if out == data or data in out.parents:
        p.error('Write outputs outside the archived data directory.')
    out.mkdir(parents=True, exist_ok=True)
    assets = out / 'runtime_assets'
    assets.mkdir(exist_ok=True)
    config = json.loads((ROOT/'audit'/a.scope/'Effective_config.json').read_text())
    paths = dict(samples_dir=data/'data/samples', images_dir=data/'data/images',
                 raw_points_csv=data/'data/reference/N_2016_2025_GEE_UTF8.csv',
                 river_seed=data/'data/boundary/SONGHAN.shp', output_root=out/'runs')
    if a.scope == 'SHAN':
        paths['study_area_path'] = data/'data/boundary/SONGHAN.shp'
    for key, path in paths.items():
        if key != 'output_root' and not path.exists():
            p.error(f'Missing required input: {path}')
    config.update({k: str(v) for k, v in paths.items()})
    config.update(execution_mode=a.mode, resume=False, resume_run='')
    config_path = out/'portable_config.json'
    config_path.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    packages = {}
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            n = line.split('==')[0]
            try: packages[n] = md.version(n)
            except md.PackageNotFoundError: packages[n] = 'not installed'
    env = out/'actual_environment.json'
    env.write_text(json.dumps({'python':platform.python_version(), 'platform':platform.platform(), 'packages':packages}, indent=2)+'\n')
    result = out/'status.json'
    result.unlink(missing_ok=True)
    cmd = [sys.executable, str(ROOT/'source'/a.scope/'run_pipeline.py'), '--config', str(config_path), '--result', str(result), '--assets', str(assets), '--environment-report', str(env)]
    subprocess.run(cmd, check=True)
    print(result.read_text())

if __name__ == '__main__':
    main()
