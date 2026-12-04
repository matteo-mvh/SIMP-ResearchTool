"""Tkinter resource competition views; no independent equilibrium solver."""
import math
import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageTk
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator
from model.resource_inspection import nutrient_diagnostics, light_diagnostics
from model.shared_eqn import light_factor

COLORS = {'M': '#A37B27', 'S': '#16803F', 'P': '#2877A1'}
SHADE = ('#99A6AC', COLORS['P'], COLORS['M'], COLORS['S'])
NAMES = {'M': 'Macroalgae', 'S': 'Seagrass', 'P': 'Phytoplankton'}


def _text(view, parent, text, *, bold=False, size=8):
    w = view.label(parent, text, size, bold, justify='left', anchor='w')
    w.pack(fill='x', padx=view.px(10), pady=(view.px(1), view.px(2)))
    w.bind('<Configure>', lambda e: w.configure(wraplength=max(60, e.width - 4)))
    return w


def _figure(view, parent, build):
    """Render exact Tk client pixels with Agg; avoid TkAgg's extra DPI scaling.

    This is a fixed, non-scrollable host. A short debounce coalesces resize
    events and a destroy handler cancels stale callbacks on live model edits.
    """
    host = tk.Frame(parent, bg='white', bd=0, highlightthickness=0)
    host.pack(fill='both', expand=True, padx=view.px(3))
    widget = tk.Label(host, bg='white', bd=0, highlightthickness=0)
    pending = None
    last = None
    image = None
    def render():
        nonlocal pending, last, image
        pending = None
        if not host.winfo_exists(): return
        w = host.winfo_width()
        scale = max(.5, view.px(100)/100.)
        h = max(0, host.winfo_height() - 3)  # fill allocated height, leave a small bottom margin
        if w < 60 or h < 50: return
        if last == (w,h,scale): return
        # Preserve readable type at normal sizes; only reduce it when the
        # actual allocated client area becomes small. No TkAgg device ratio.
        density = min(1., w/(480*scale), h/(220*scale))
        dpi = 100*scale*max(.35,density)
        fig = Figure(figsize=(w/dpi, h/dpi), dpi=dpi, facecolor='white', layout='constrained')
        fig.get_layout_engine().set(h_pad=.035, w_pad=.04, hspace=.10, wspace=.10)
        canvas = FigureCanvasAgg(fig)
        build(fig)
        canvas.draw()
        # Agg's physical output dimensions may round down by one pixel.
        frame = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
        image = ImageTk.PhotoImage(frame, master=widget)
        widget.configure(image=image)
        widget.image = image
        widget.place(x=0, y=0, width=frame.width, height=frame.height)
        last = (w,h,scale)
        fig.clear()
    def schedule(event=None):
        nonlocal pending
        if pending is not None: host.after_cancel(pending)
        pending = host.after(65, render)
    def cleanup(event):
        nonlocal pending, image
        if event.widget is host:
            if pending is not None:
                try: host.after_cancel(pending)
                except tk.TclError: pass
            pending = None
            image = None
    host.bind('<Configure>', schedule, add='+')
    host.bind('<Map>', schedule, add='+')
    host.bind('<Destroy>', cleanup, add='+')
    schedule()
    return host


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#DCE9DA', alpha=.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, length=2.5, pad=2)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.title.set_fontsize(7)


def _areal(value, H):
    if value is None or math.isinf(value):
        return value
    return value * H


def _finite_nstars(rows, p):
    vals = [_areal(r.nstar, p.H) for r in rows if r.nstar is not None and math.isfinite(r.nstar)]
    return vals if vals else [0.5]


def _affinity_at_crossing(row, p):
    if row.nstar is None or not math.isfinite(row.nstar):
        return math.nan
    # slope of net growth with respect to AREAL nitrogen at N*
    return row.capacity * row.half_saturation / ((row.half_saturation + row.nstar) ** 2 * p.H)


def render_resource_page(view, rows, p, mode):
    parent = view.results
    for child in parent.winfo_children():
        child.destroy()
    if mode == 'nutrients':
        _nutrients(view, parent, p)
        return
    if not rows:
        _text(view, parent, 'No equilibrium was found for this parameter set.', size=8)
        return
    counts, keys, options = {}, [], []
    for eq, _ in rows:
        counts[eq.community] = counts.get(eq.community, 0) + 1
        key = (eq.community, counts[eq.community])
        keys.append(key)
        status = {'stable': 'Stable', 'unstable': 'Unstable',
                  'nonhyperbolic': 'Marginal / unresolved'}.get(
                      eq.stability.classification, eq.stability.classification)
        options.append(f'{eq.community} #{key[1]} · {status}')
    preferred = getattr(view, '_resource_selection', None)
    if preferred in keys:
        selected = keys.index(preferred)
    else:
        selected = next((i for i, (eq, _) in enumerate(rows) if eq.stability.classification == 'stable'), 0)
    view._resource_selection = keys[selected]
    selector = tk.Frame(parent, bg='white')
    selector.pack(fill='x', padx=view.px(10), pady=view.px(1))
    view.label(selector, 'Equilibrium', 9, True).pack(side='left', padx=(0, view.px(6)))
    combo = ttk.Combobox(selector, state='readonly', values=options, width=12)
    combo.current(selected)
    combo.pack(side='left', fill='x', expand=True)
    def changed(event=None):
        choice = combo.current()
        if choice < 0:
            return
        view._resource_selection = keys[choice]
        for child in list(parent.winfo_children()):
            if child is selector:
                continue
            child.destroy()
        eq, _ = rows[choice]
        _light(view, parent, np.asarray(eq.biomass, dtype=float), p)
    combo.bind('<<ComboboxSelected>>', changed)
    changed()


def _nutrient_figure(fig, rows, p):
    finite = _finite_nstars(rows, p)
    xmax = 2.0 * max(finite) if max(finite) > 0 else .4
    xs = np.linspace(0, xmax, 320)
    gs = fig.add_gridspec(2, 2, width_ratios=(1.55, 1), height_ratios=(1, 1))

    ax = fig.add_subplot(gs[:, 0])
    _style(ax)
    ax.set_title('Low-N growth', loc='left', fontsize=7)
    ax.axhline(0, color='#68786D', lw=.7)
    for r in rows:
        c = COLORS[r.species]
        ax.plot(xs, r.growth(xs / p.H), color=c, lw=1.4, label=r.species)
        nstar = _areal(r.nstar, p.H)
        if nstar is not None and math.isfinite(nstar) and nstar <= xmax:
            ax.scatter([nstar], [0], s=16, color=c, zorder=4, edgecolor='white', linewidth=.4)
    ax.set(xlim=(0, xmax), xlabel='Dissolved N (mmol N/m²)', ylabel='Net growth (1/day)')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.legend(loc='best', fontsize=6, frameon=False, ncol=2, handlelength=1.0, borderpad=.2, labelspacing=.2)

    bx = fig.add_subplot(gs[0, 1])
    _style(bx)
    bx.set_title('Affinity at N*', loc='left', fontsize=7)
    affinities = [_affinity_at_crossing(r, p) for r in rows]
    bx.barh([r.species for r in rows], affinities, color=[COLORS[r.species] for r in rows], height=.42)
    bx.invert_yaxis()
    for i, value in enumerate(affinities):
        if not math.isfinite(value):
            bx.text(.05, i, 'No finite N*', transform=bx.get_yaxis_transform(), va='center', fontsize=6)
    bx.grid(False)
    bx.xaxis.set_major_locator(MaxNLocator(4))
    bx.set_xlabel('Slope (areal N)')

    cx = fig.add_subplot(gs[1, 1])
    _style(cx)
    cx.set_title('Intrinsic N*', loc='left', fontsize=7)
    labels, plotted, colors = [], [], []
    for r in rows:
        labels.append(r.species)
        colors.append(COLORS[r.species])
        nstar = _areal(r.nstar, p.H)
        plotted.append(xmax if (nstar is not None and math.isfinite(nstar) and nstar > xmax) else (0.0 if nstar is None or math.isinf(nstar) else nstar))
    cx.barh(labels, plotted, color=colors, height=.42)
    cx.invert_yaxis()
    cx.grid(False)
    cx.xaxis.set_major_locator(MaxNLocator(4))
    cx.set_xlim(0, xmax)
    cx.set_xlabel('mmol N/m²')
    for i, r in enumerate(rows):
        nstar = _areal(r.nstar, p.H)
        if nstar is None:
            txt = 'undef.'
        elif math.isinf(nstar):
            txt = '∞'
        elif nstar > xmax:
            txt = '>'
        else:
            txt = f'{nstar:.2g}'
        cx.text(.98, i, txt, transform=cx.get_yaxis_transform(), ha='right', va='center', fontsize=6, color=COLORS[r.species])


def _nutrients(view, parent, p):
    # Parameter-only intrinsic nutrient comparison; no equilibrium selector needed.
    _, rows = nutrient_diagnostics(np.zeros(4 if p.tau_D else 3), p)
    _figure(view, parent, lambda fig: _nutrient_figure(fig, rows, p))


def _light_figure(fig, d, p):
    gs = fig.add_gridspec(2, 2, width_ratios=(1, 1.15), height_ratios=(1.5, 1.0))
    ax = fig.add_subplot(gs[:, 0])
    ax.set(xlim=(-.5, 1.5), ylim=(5.58, -.58))
    ax.axis('off')
    ax.set_title('Light through canopy', loc='left', fontsize=7)
    stages = d['stages']
    I0 = float(p.I_0)
    short = ('Surface', 'Mid-water (P)', 'Full water', 'Mid-canopy (M)', 'Below macroalgae', 'Seagrass (S)')
    width = lambda I: .72 * I / I0 if I0 > 0 else 0.
    for i, stage in enumerate(stages):
        w = width(stage.irradiance)
        if i:
            prev = width(stages[i - 1].irradiance)
            ax.add_patch(Polygon([(-prev / 2, i - 1 + .14), (prev / 2, i - 1 + .14), (w / 2, i - .14), (-w / 2, i - .14)], color='#E4C45E', alpha=.7, lw=0))
        ax.add_patch(Rectangle((-w / 2, i - .11), w, .22, facecolor='#D8AF32', edgecolor='none'))
        frac = 100 * stage.irradiance / I0 if I0 > 0 else 0
        ax.text(.41, i, f'{short[i]}\n{stage.irradiance:.3g} ({frac:.0f}%)', va='center', fontsize=6.5, linespacing=1.1)

    bx = fig.add_subplot(gs[0, 1])
    _style(bx)
    bx.set_title('Light response', loc='left', fontsize=7)
    I = d['light']
    K = (p.K_I_M, p.K_I_S, p.K_I_P)
    xmax = max(I0, max(K) * 3., 1.)
    xs = np.linspace(0, xmax, 260)
    for i, s in enumerate('MSP'):
        c = COLORS[s]
        bx.plot(xs, light_factor(xs, K[i]), color=c, lw=1.25, label=s)
        bx.scatter([I[i]], [d['fractions'][i]], color=c, edgecolor='white', linewidth=.4, s=16, zorder=5)
    bx.set(xlim=(0, xmax), ylim=(-.02, 1.03), xlabel='PAR (µmol photons m⁻² s⁻¹)', ylabel='Light factor')
    bx.yaxis.set_major_locator(FixedLocator([0, .5, 1]))
    bx.xaxis.set_major_locator(MaxNLocator(5))
    bx.legend(fontsize=5.5, loc='lower right', frameon=False, ncol=3, handlelength=.9, columnspacing=.4)

    cx = fig.add_subplot(gs[1, 1])
    _style(cx)
    cx.set_title('Optical depth τ', loc='left', fontsize=7)
    vals = d['optical_depths']
    left = np.zeros(3)
    for j, c in enumerate((*SHADE,'#876644')[:vals.shape[1]]):
        cx.barh(['M', 'S', 'P'], vals[:, j], left=left, color=c, height=.42)
        left += vals[:, j]
    cx.invert_yaxis()
    cx.yaxis.set_major_locator(FixedLocator([0, 1, 2]))
    cx.set_xlabel('τ')
    cx.grid(False)
    cx.xaxis.set_major_locator(MaxNLocator(4))


def _light(view, parent, y, p):
    d = light_diagnostics(y, p)
    legend = tk.Frame(parent, bg='white')
    legend.pack(fill='x', padx=view.px(6), pady=(0, view.px(1)))
    for i, (c, n) in enumerate(zip((*SHADE,'#876644')[:d['optical_depths'].shape[1]], ('Background', 'Phyto', 'Macro', 'Seagrass','Detritus'))):
        cell = tk.Frame(legend, bg='white')
        cell.grid(row=0, column=i, sticky='w', padx=view.px(3))
        tk.Label(cell, text='■', fg=c, bg='white', font=('Segoe UI', 7)).pack(side='left')
        view.label(cell, n, 7).pack(side='left')
    _figure(view, parent, lambda fig: _light_figure(fig, d, p))
