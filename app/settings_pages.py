"""Registry-driven second-level settings navigation."""
import tkinter as tk
from tkinter import ttk, messagebox
from model import user_defaults as defaults
from model.parameter_metadata import GROUPS

# Add future settings pages by adding a (key, caption, renderer) entry below.
# Renderers receive the Application and draw in app.body.
NAV = '#26894A'
ACTIVE = '#146637'
TEXT = '#FFFFFF'


def environment(app):
    app._show_environment_settings()
    from importlib.metadata import version, PackageNotFoundError
    from app.ui import label, C
    versions = []
    for package in ('numpy', 'scipy', 'pyoomph', 'matplotlib', 'Pillow'):
        try: value = version(package)
        except PackageNotFoundError: value = 'not installed'
        versions.append(f'{package}: {value}')
    label(app.body, 'Installed versions', 12, True, bg=C['bg']).pack(anchor='w', pady=(12, 4))
    for line in versions:
        label(app.body, line, 10, muted=True, bg=C['bg']).pack(anchor='w')


def parameter_page(app):
    from app.ui import C, button, label, card, px
    from app.core.discovery import discover
    app.heading(app.body, 'Parameter settings',
        'Edit starting values and suggested ranges for new analyses. Existing jobs and seeds are not modified.')
    try: data = defaults.load_settings()
    except (OSError, ValueError) as exc:
        label(app.body, f'Cannot read {defaults.PATH}: {exc}', 10, bg=C['bg'], wraplength=500).pack(anchor='w')
        return
    refs = defaults.reference_values()
    rows = {}
    toolbar = tk.Frame(app.body, bg=C['bg']); toolbar.pack(fill='x', pady=(0, 8))
    status = tk.StringVar(value='Changes are applied when you save.')
    def save():
        try:
            values, ranges = {}, {}
            for key, (v, lo, hi, use) in rows.items():
                value = defaults.number(key, v.get())
                low, high = defaults.number(key, lo.get()), defaults.number(key, hi.get())
                if low > high: raise ValueError(f'{key}: minimum exceeds maximum')
                if value != refs[key]: values[key] = value
                if use.get(): ranges[key] = [low, high]
            defaults.save_settings({'version': 1, 'values': values, 'ranges': ranges})
            app.analyses = discover()
            if hasattr(app, 'inspection_values'): app.inspection_values.clear()
        except (OSError, ValueError) as exc:
            messagebox.showerror('Parameter settings', str(exc), parent=app); return
        status.set('Saved. New analyses and inspection now use the configured defaults.')
    def reset():
        if not messagebox.askyesno('Reset defaults', 'Restore reference values and original analysis ranges? Save to apply.', parent=app): return
        for key, (v, lo, hi, use) in rows.items():
            a, b = defaults.reference_range(key)
            v.set(str(refs[key])); lo.set(str(a)); hi.set(str(b)); use.set(False)
        status.set('Reference defaults restored in editor. Save to apply.')
    button(toolbar, 'Save defaults', save, primary=True).pack(side='left')
    button(toolbar, 'Reset all', reset).pack(side='left', padx=px(6))
    tk.Label(app.body, textvariable=status, bg=C['bg'], fg=C['muted'], anchor='w', justify='left', wraplength=px(530)).pack(fill='x', pady=(0, 6))
    label(app.body, 'Range override applies the same bounds to sensitivity and scan axes. Equal bounds are allowed for fixed sensitivity inputs; scans require a nonzero interval. Unchecked ranges preserve original analysis-specific behavior.', 9, muted=True, bg=C['bg'], justify='left', wraplength=px(520)).pack(anchor='w', pady=(0, 8))
    panel = card(app.body); panel.pack(fill='x')
    panel.columnconfigure(0, weight=1)
    for col, caption in enumerate(('Parameter', 'Default', 'Min', 'Max', 'Override')):
        label(panel, caption, 9, True).grid(row=0, column=col, sticky='w', padx=px(4), pady=px(6))
    r = 1
    for group, items in GROUPS:
        label(panel, group, 10, True, bg=C['blue2']).grid(row=r, column=0, columnspan=5, sticky='ew', pady=(px(7), px(2)), ipadx=px(4), ipady=px(5)); r += 1
        for key, description, unit in items:
            a, b = data['ranges'].get(key, defaults.reference_range(key))
            v = tk.StringVar(value=str(data['values'].get(key, refs[key])))
            lo, hi = tk.StringVar(value=str(a)), tk.StringVar(value=str(b))
            use = tk.BooleanVar(value=key in data['ranges'])
            rows[key] = (v, lo, hi, use)
            caption = tk.Frame(panel, bg=C['card']); caption.grid(row=r, column=0, sticky='ew', padx=px(5), pady=px(3))
            label(caption, key, 10, True).pack(anchor='w')
            desc = label(caption, f'{description} [{unit}]', 8, muted=True, justify='left', anchor='w', wraplength=px(210)); desc.pack(fill='x')
            caption.bind('<Configure>', lambda event, w=desc: w.configure(wraplength=max(1,event.width)))
            for col, var in enumerate((v, lo, hi), 1):
                if key in defaults.DISCRETE:
                    w = ttk.Combobox(panel, textvariable=var, values=defaults.DISCRETE[key], state='readonly', width=5)
                else: w = ttk.Entry(panel, textvariable=var, width=8)
                w.grid(row=r, column=col, sticky='ew', padx=px(3), pady=px(3))
            # Editing a bound automatically opts in; the checkbox can opt out again.
            for var in (lo, hi): var.trace_add('write', lambda *_args, flag=use: flag.set(True))
            ttk.Checkbutton(panel, variable=use).grid(row=r, column=4, padx=px(4))
            r += 1
    label(app.body, f'Stored locally: {defaults.PATH}', 8, muted=True, bg=C['bg'], wraplength=px(500), justify='left').pack(anchor='w', pady=px(10))


def worker_page(app):
    from app.ui import card
    from app.worker_settings import worker_settings
    app.heading(app.body, 'Worker performance', 'Calibrate parallel solver throughput on this computer.')
    panel = card(app.body); panel.pack(fill='x')
    worker_settings(app, panel)


PAGES = (
    ('environment', 'Versions & paths', environment),
    ('parameters', 'Parameter settings', parameter_page),
    ('workers', 'Worker performance', worker_page),
)


def detach(app):
    sidebar = getattr(app, '_settings_sidebar', None)
    if sidebar is not None:
        sidebar.destroy(); app._settings_sidebar = None
        if not app.page_scroll.winfo_manager():
            app.page_scroll.pack(side='right', fill='y', before=app.page_canvas)


def show(app):
    from app.ui import C, px
    detach(app)
    app.page_scroll.pack_forget()
    sidebar = tk.Frame(app.page_wrap, bg=NAV, width=px(164))
    app._settings_sidebar = sidebar
    sidebar.pack(side='left', fill='y', before=app.page_canvas, padx=(0, px(12)))
    sidebar.pack_propagate(False)

    controls = {}
    def select(key):
        app._settings_page = key
        for child in app.body.winfo_children(): child.destroy()
        app.page_canvas.yview_moveto(0)
        for name, widget in controls.items(): widget.configure(bg=ACTIVE if name == key else NAV)
        from app.analysis_layout import scroll_panel
        outer = app.body
        inner = scroll_panel(outer, C['bg'])
        # Render the existing page into the inner scroll region; restore app.body
        # immediately so navigation and geometry management still target the shell.
        app.body = inner
        try:
            next(render for name, _, render in PAGES if name == key)(app)
        finally:
            app.body = outer
        app.after_idle(app._resize_page)
    for key, caption, _ in PAGES:
        control = tk.Button(sidebar, text=caption, font=('Segoe UI', 10), anchor='w', padx=px(10), pady=px(12), bd=0, relief='flat', highlightthickness=0, cursor='hand2', bg=NAV, fg=TEXT, activebackground=ACTIVE, activeforeground=TEXT, command=lambda k=key: select(k))
        control.pack(fill='x', padx=px(5), pady=px(2)); controls[key] = control
    key = getattr(app, '_settings_page', PAGES[0][0])
    select(key if key in controls else PAGES[0][0])


def bind_axis_defaults(controls):
    """Changing axis selection updates its suggested bounds; seed loads win later."""
    for prefix in ('x', 'y'):
        keys = [prefix + suffix for suffix in ('_parameter', '_min', '_max')]
        if not all(k in controls for k in keys): continue
        axis, lo, hi = (controls[k] for k in keys)
        def update(*_, axis=axis, lo=lo, hi=hi):
            key = axis.get()
            if key not in defaults.reference_values(): return
            bounds = defaults.suggested_bounds(key)
            if bounds[0] < bounds[1]:
                lo.set(str(bounds[0])); hi.set(str(bounds[1]))
        axis.trace_add('write', update)
