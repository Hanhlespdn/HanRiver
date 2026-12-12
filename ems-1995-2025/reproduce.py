"""Replay the Han River 1995-2025 EMS manuscript analysis from the data archive."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import verify_results

# The plotting module retains the numbering used in the earlier manuscript.
FIGURE_IDS = dict(zip(map(str, range(3,18)),
    ['3','S7','4','5','6','S8','7','8','9','S9','10','11','12','13','S10']))
FIGURE_IDS.update({f'S{i}': f'S{i}' for i in range(1,7)})


def additional(data, out):
    """Run the original supplemental analysis using temporary file aliases."""
    patterns = ['WaterMask_Ensemble_*.tif', 'Common_Valid_Support.tif',
                'Probability_Ensemble_AllValid_*.tif', '*Reference_Centerline*.gpkg',
                'V10_B_Trajectory_Areas.csv', 'V10_B_Fixed_Support_Annual_Series.csv',
                'V10_C_Scenario_Manifest.csv', 'V10_Scenario_Masks_*.npz']
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        flat = Path(temp)
        for pattern in patterns:
            files = sorted((data/'archived_outputs').rglob(pattern))
            if not files:
                raise FileNotFoundError(pattern)
            for file in files:
                dest = flat/file.name
                if dest.exists():
                    raise ValueError(f'Ambiguous archive filename: {file.name}')
                try:
                    dest.symlink_to(file.resolve())
                except OSError:
                    shutil.copy2(file,dest)
        env = dict(os.environ,HANRIVER_FLAT_ARCHIVE=str(flat),HANRIVER_ADDITIONAL_OUTPUT=str(out.resolve()),MPLBACKEND='Agg')
        for script in ['archived_scenarios.py','archived_analyze.py']:
            subprocess.run([sys.executable,str(Path(__file__).with_name(script))],env=env,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dpi-test',type=int,default=None)
    parser.add_argument('--formats',nargs='+',choices=['png','tif','pdf'],default=['png','tif','pdf'])
    parser.add_argument('--skip-plots',action='store_true')
    parser.add_argument('--additional',action='store_true',help='Also run archived supplemental numerical scripts.')
    args = parser.parse_args()
    data,out = args.data.resolve(),args.output.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):
        raise ValueError('Data and output must use separate directories.')
    out.mkdir(parents=True,exist_ok=True)
    verify_results.verify(data,out/'verification')
    if args.additional:
        additional(data,out/'additional')
    if args.skip_plots:
        return
    import plot_figures as plots
    plots.DPI_OVERRIDE=args.dpi_test
    plots.EXPORT_FORMATS=tuple(args.formats)
    plots.SHOW_PREVIEWS=False
    legacy=out/'legacy_figures'
    plots.run_all(data/'archived_outputs',legacy)
    dest=out/'manuscript_figures';dest.mkdir(exist_ok=True)
    audit=pd.read_csv(legacy/'Figure_resolution_audit.csv')
    mapping=[]
    for row in audit.itertuples():
        match=re.match(r'^Figure_(S?\d+)_',row.figure)
        if not match: raise ValueError(row.figure)
        old=match.group(1);old=old if old.startswith('S') else str(int(old))
        new=FIGURE_IDS[old];suffix=Path(row.file).suffix
        target=f'Figure_{new}{suffix}'
        shutil.copy2(legacy/row.file,dest/target)
        mapping.append(dict(original_identifier=old,manuscript_identifier=new,file=target,origin='replotted'))
    idx=pd.read_csv(data/'figure_index.csv',dtype=str)
    for ident in ('1','2'):
        filename=idx.loc[idx.identifier==ident,'file'].iloc[0]
        shutil.copy2(data/'paper_figures'/filename,dest/filename)
        mapping.append(dict(original_identifier=ident,manuscript_identifier=ident,file=filename,origin='archived manuscript artwork'))
    pd.DataFrame(mapping).to_csv(dest/'figure_manifest.csv',index=False)
    print('Verification complete; manuscript figures are in',dest)


if __name__=='__main__':
    main()
