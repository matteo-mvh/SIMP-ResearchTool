"""Git actions used by the desktop overview and result browser."""
import os
from pathlib import Path
import subprocess

from .paths import ROOT, RUNS


def run_is_synced(folder, root=ROOT):
    """Check the last known origin branch without a network call."""
    try:
        path = Path(folder).resolve().relative_to(root.resolve()).as_posix()
        options = dict(cwd=root, stderr=subprocess.DEVNULL, timeout=5,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        branch = subprocess.check_output(['git', 'branch', '--show-current'], text=True, **options).strip()
        return subprocess.run(['git', 'cat-file', '-e', f'refs/remotes/origin/{branch}:{path}'],
                              **options).returncode == 0
    except (ValueError, OSError, subprocess.SubprocessError):
        return False


def sync(file=None, *, remove=False, root=ROOT, runs=RUNS):
    """Publish the project, a run folder, or an individual result file."""
    def git(*args):
        result = subprocess.run(
            ['git', '--literal-pathspecs', *args], cwd=root, capture_output=True,
            encoding='utf-8', errors='replace', timeout=180,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or result.stdout.strip() or 'Git command failed.')
        return result.stdout.strip()

    branch = git('symbolic-ref', '--short', 'HEAD')
    git('remote', 'get-url', 'origin')
    if file is None:
        git('add', '-A')
        message = 'Sync SIMP workspace'
    else:
        path = Path(file).resolve(strict=True)
        run_dir = path.is_dir() and path.parent == runs.resolve()
        if not (run_dir or path.is_file()) or not path.is_relative_to(runs.resolve()) or not path.is_relative_to(root.resolve()):
            raise ValueError('Select a run output inside this Git checkout.')
        name = path.relative_to(root).as_posix()
        staged = git('diff', '--cached', '--no-renames', '--name-only', '-z').split('\0')
        if any(entry and entry != name and not (run_dir and entry.startswith(name + '/')) for entry in staged):
            raise ValueError('Other files are staged. Commit or unstage them before syncing this result.')
        if remove:
            git('rm', '-r', '--cached', '--ignore-unmatch', '--', name)
        else:
            git('add', '--force', '--', name)
        message = f'{"Untrack" if remove else "Sync"} {name}'
    if git('diff', '--cached', '--name-only'):
        git('commit', '-m', message)
    git('push', 'origin', f'HEAD:refs/heads/{branch}')
    return 'Unsynced' if remove else 'Synced'
