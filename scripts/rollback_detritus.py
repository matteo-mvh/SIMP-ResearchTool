"""Roll back the detritus update while preserving unrelated working-tree edits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check rollback without changing files')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = ['git','apply','--reverse','--ignore-space-change']
    patch = str(Path(__file__).with_name('detritus-change.patch'))
    subprocess.run([*command,'--check',patch],cwd=root,check=True)
    settings = Path(os.environ.get('SIMP_DATA_DIR',root))/'state'/'parameter_defaults.json'
    original = settings.read_bytes() if settings.is_file() else None
    data = json.loads(original) if original else {}
    clean_settings = any('tau_D' in data.get(key,{}) for key in ('values','ranges'))
    if args.check:
        print('Rollback check passed.')
        return
    if clean_settings:
        with tempfile.NamedTemporaryFile(dir=settings.parent,prefix='pre_rollback_defaults_',
                                         suffix='.json',delete=False) as backup:
            backup.write(original)
        print('Saved current defaults in',backup.name)
    subprocess.run([*command,patch],cwd=root,check=True)
    if clean_settings:
        for key in ('values','ranges'):
            data.get(key,{}).pop('tau_D',None)
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=settings.parent,
                                         delete=False) as staged:
            json.dump(data,staged,indent=2)
        os.replace(staged.name,settings)
    print('Restored pre-detritus model and analysis code.')


if __name__=='__main__':
    main()
