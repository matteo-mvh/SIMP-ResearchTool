"""Settings panel for measuring local solver throughput."""
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import ttk

from app.core.paths import ROOT
from app.core.worker_tuning import load_profile


def worker_settings(app, parent):
    from app.ui import button, label
    panel = ttk.LabelFrame(parent, text='Worker calibration', padding=12)
    panel.pack(fill='x', padx=16, pady=12)
    label(panel, 'Time real SIMP solves with different worker counts while the laptop is idle. '
          'New jobs use the smallest count within 5% of the fastest predicted time.',
          wraplength=680, justify='left').pack(anchor='w')
    status = label(panel, '', muted=True, justify='left', wraplength=680)
    status.pack(anchor='w', pady=5)
    table = ttk.Treeview(panel, columns=('workers', 'startup', 'rate', 'speedup', 'trajectory'),
                         show='headings', height=1)
    for col, title in zip(table['columns'], ('Workers', 'Pool startup', 'Solves / second', 'Speedup', 'Trajectories/s')):
        table.heading(col, text=title)
        table.column(col, width=100, anchor='center')
    table.pack(fill='x', pady=5)

    def render():
        table.delete(*table.get_children())
        profile = load_profile()
        if profile:
            rows = profile['timings']
            table.configure(height=len(rows))
            trajectory = {r['workers']: r['rate'] for r in profile.get('trajectory_timings', [])}
            for r in rows:
                table.insert('', 'end', values=(r['workers'], f"{r['startup']:.2f} s",
                             f"{r['rate']:.1f}", f"{r['rate']/rows[0]['rate']:.2f}x",
                             f"{trajectory[r['workers']]:.2f}" if r['workers'] in trajectory else '—'))
        return profile

    def poll():
        if not panel.winfo_exists():
            return
        thread = getattr(app, '_calibration_thread', None)
        busy = thread and thread.is_alive()
        action.configure(state='disabled' if busy else 'normal')
        status.configure(text=app._calibration_status)
        if busy:
            panel.after(400, poll)
        else:
            render()

    def run():
        running, waiting, *_ = app.repo.worker_jobs()
        if running or waiting or any(p.poll() is None for p in getattr(app, '_phase_space_jobs', {}).values()):
            status.configure(text='An analysis is active. Run calibration once it finishes.')
            return
        def measure():
            try:
                exe = Path(sys.executable)
                if exe.name.lower() == 'pythonw.exe':
                    exe = exe.with_name('python.exe')
                with subprocess.Popen([str(exe), '-u', '-m', 'scripts.worker_benchmark'],
                                      cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors='replace',
                                      creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
                    last = ''
                    for line in proc.stdout:
                        last = line.strip()
                        if last.startswith(('Testing', 'Timing')):
                            app._calibration_status = last
                    if proc.wait():
                        raise RuntimeError(last or 'Solver subprocess exited early.')
                app._calibration_status = 'Calibration applied. Worker counts remain editable in each new job.'
            except (OSError, RuntimeError) as exc:
                app._calibration_status = f'Calibration failed. {exc}'
        app._calibration_status = 'Starting calibration...'
        app._calibration_thread = threading.Thread(target=measure, daemon=True)
        app._calibration_thread.start()
        poll()

    action = button(panel, 'Benchmark and apply', run)
    action.pack(anchor='w')
    if not hasattr(app, '_calibration_status'):
        app._calibration_status = 'Saved calibration active.' if load_profile() else 'Using built-in defaults.'
    poll()
