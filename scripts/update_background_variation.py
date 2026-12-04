"""Remove the legacy percentage cap. Run from the SIMP root; --rollback undoes it."""
import argparse
from pathlib import Path

CONFIG = [
    ('Symmetric relative uncertainty around an editable baseline.',
     'Relative uncertainty, clipped at zero where the parameter permits zero.'),
    ('or not 0<=percent<=100:', 'or percent<0:'),
    ('baseline must be nonnegative and variation between 0 and 100%',
     'baseline and variation must be finite and nonnegative'),
    ('lo,hi=baseline*(1-percent/100),baseline*(1+percent/100)',
     "lo,hi=max(0.0,baseline*(1-percent/100)),baseline*(1+percent/100)\n    if not math.isfinite(hi) or lo>=hi:raise ValueError(f'{key}: variation must produce finite, distinct bounds')"),
    ("('k_S','m_S','m_M') and lo<=0", "('k_S','m_S','m_M','K_I_M','K_I_S','K_I_P','K_N_M','K_N_P','K_G_S','P_ref') and lo<=0"),
]
FORM = [
    ("if not 0<=p<=100:raise ValueError('Choose a percentage between 0 and 100.')",
     "if not 0<=p<float('inf'):raise ValueError('Choose a finite, nonnegative percentage.')"),
]


def patch(source, changes):
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError('Unexpected source; no files written: ' + old)
        source = source.replace(old, new, 1)
    compile(source, '<patched>', 'exec')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollback', action='store_true')
    parser.add_argument('--installer', type=Path, help='Also create a corrected copy of the previous paired-analysis installer')
    args = parser.parse_args()
    root = Path.cwd()
    backup = root / '.background_variation_backup'
    paths = ['model/seagrass_config.py', 'app/seagrass_form.py']
    if args.rollback:
        # Refuse to overwrite any subsequent edits.
        for name in paths:
            if (root/name).read_bytes() != (backup/'patched'/name).read_bytes():
                raise SystemExit(f'{name} changed after update; rollback refused.')
        for name in paths:
            (root/name).write_bytes((backup/'original'/name).read_bytes())
        print('Restored the two original source files.')
        return
    if backup.exists():
        raise SystemExit('Backup already exists; update not reapplied.')
    originals = {name: (root/name).read_bytes() for name in paths}
    patched = {name: patch(originals[name].decode('utf-8'), changes).encode('utf-8')
               for name, changes in zip(paths, (CONFIG, FORM))}
    installer = patch(args.installer.read_text(encoding='utf-8'), CONFIG + FORM) if args.installer else None
    for name in paths:
        for version, data in [('original', originals[name]), ('patched', patched[name])]:
            target = backup/version/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    try:
        for name in paths:
            (root/name).write_bytes(patched[name])
        if installer is not None:
            output = root/'updates/update_seagrass_paired_analysis.py'
            output.parent.mkdir(exist_ok=True)
            output.write_text(installer, encoding='utf-8')
    except Exception:
        for name in paths:
            (root/name).write_bytes(originals[name])
        raise
    print('Updated form and parameter ranges; original bytes backed up for --rollback.')


if __name__ == '__main__':
    main()
