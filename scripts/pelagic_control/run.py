"""Pelagic control analysis: stable S-free equilibria and seagrass invasion.

Uses SIMP's mixed, instantaneous-recycling model and reduced continuation.
The original seagrass parameters are retained for invasion diagnostics.
"""
from pathlib import Path
import sys
import csv
import json
from dataclasses import replace, asdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from app.core.control import load_args, StopRequested
from model.shared_eqn import (
    Parameters, continue_1d, growth_derivative, per_capita, resources,
)
from model.continuation_config import Axis
from scripts.continuation_plots import axis_label, save, VARIABLE_COLORS, STATE_COLORS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def diagnose(row, base):
    """Differentiate resident per-capita balances at fixed inventory.

    D_R F_R dy_R/dg_P = -partial_g_P F_R; quadratic grazing gives
    partial_g_P F_P = -P/P_ref. Absent biomasses stay fixed at zero.
    """
    p = replace(base, g_P=float(row['x']))
    y = np.array([row['M'], 0., row['P']], dtype=float)
    M, _, P = y
    light, N = resources(y, p)
    I = float(light[1])
    B = p.mu_S * p.K_I_S * I / (p.K_I_S + I)**2
    invasion = float(per_capita(y, p)[1])
    resident = [i for i in (0, 2) if 'MSP'[i] in row['community']]
    dy = np.zeros(3)
    status, condition = 'ok', 1.
    if resident:
        A = growth_derivative(*y, p, np.exp)[np.ix_(resident, resident)]
        b = np.array([0., 0., P/p.P_ref])[resident]
        # Scale coordinates by their natural inventory units before testing
        # conditioning, so areal M and volumetric P are treated consistently.
        scales = np.array([p.H, 1., 1.])[resident]
        A_scaled = A * scales[None, :]
        try:
            s = np.linalg.svd(A_scaled, compute_uv=False)
            condition = float(s[0]/s[-1]) if s[-1] > 0 else np.inf
            if s[-1] <= 1e-10 or condition > 1e9:
                raise np.linalg.LinAlgError('Near singular resident balance')
            dy[resident] = scales * np.linalg.solve(A_scaled, b)
        except np.linalg.LinAlgError:
            dy[:] = np.nan
            status = 'near_singular'
    # A nonhyperbolic point can be a boundary or fold. Keep its invasion rate,
    # but omit local sensitivity values rather than infer a derivative there.
    if row['stability'] == 'nonhyperbolic':
        dy[:] = np.nan
        status = 'nonhyperbolic'
    direct = -B*p.H*p.k_P*dy[2]
    macro_shade = -B*p.k_M*dy[0]
    interference = -p.m_SM*dy[0]
    macro = macro_shade + interference
    # The ratio is defined only for opposing pathways with positive P benefit.
    # Pure P branches legitimately have Psi=0; zero benefit gives NaN.
    psi = -macro/direct if direct > 1e-10 and macro <= 0 else np.nan
    return dict(g_P=p.g_P, community=row['community'],
                resident_stability=row['stability'],
                resident_max_real=row.get('max_real', np.nan),
                M=M, P=P, P_area=p.H*P, N=float(N), I_S=I,
                invasion_S=invasion, invasion_possible=invasion > 1e-8,
                dM_dgP=dy[0], dP_dgP=dy[2], phyto_effect=direct,
                macro_shading_effect=macro_shade,
                macro_interference_effect=interference, macro_effect=macro,
                total_effect=direct+macro, Psi=psi, condition_number=condition,
                derivative_status=status)


def stable_segments(rows):
    """Keep the original arclength order; do not bridge unstable portions."""
    segment = []
    for row in rows:
        if row['resident_stability'] == 'stable':
            segment.append(row)
        elif segment:
            yield segment
            segment = []
    if segment:
        yield segment


def plot(paths, base, axis, folder):
    colors = dict(M=VARIABLE_COLORS['M'], P_area=VARIABLE_COLORS['P_area'],
                  invasion_S=VARIABLE_COLORS['S'],
                  phyto_effect=VARIABLE_COLORS['P_area'],
                  macro_effect=VARIABLE_COLORS['M'], total_effect='#333333')
    def draw_panels(axs, combined):
        for path in paths:
            for rows in stable_segments(path):
                x = [r['g_P'] for r in rows]
                def draw(ax, key, color, ls='-'):
                    ax.plot(x, [r[key] for r in rows], color=color, lw=2.1, ls=ls,
                            marker='.' if len(rows)==1 else None, markersize=4)
                for key in ('M', 'P_area'):
                    draw(axs[0], key, colors[key])
                draw(axs[1], 'invasion_S', colors['invasion_S'])
                for key in ('phyto_effect', 'macro_effect', 'total_effect'):
                    draw(axs[2], key, colors[key], '--' if key=='total_effect' else '-')
                draw(axs[3], 'Psi', STATE_COLORS.get(rows[0]['community'], '#777777'))
        for i, ax in enumerate(axs):
            ax.grid(alpha=.13)
            ax.set_xlim(axis.low, axis.high)
            if combined:
                ax.text(.015, .96, f'({chr(97+i)})', transform=ax.transAxes,
                    va='top', ha='left', fontsize=10)
        axs[0].set_ylabel(r'Biomass ($\mathrm{mmol\,N\,m^{-2}}$)')
        axs[1].set_ylabel(r'Invasion rate ($\mathrm{d^{-1}}$)')
        axs[2].set_ylabel(r'$\mathrm{d}\mathcal{I}_S/\mathrm{d}g_P$ (-)')
        axs[3].set_ylabel(r'$\Psi$ (-)')
        for ax in (axs[-1:] if combined else axs):
            ax.set_xlabel(axis_label(axis))
        for ax in axs[1:3]:
            ax.axhline(0, color='.4', lw=.9, ls=':')
        axs[3].axhline(1, color='.4', lw=.9, ls=':')
        def legend(ax, entries):
            handles = [Line2D([], [], color=col, lw=2.1, ls=ls, label=label)
                       for col, ls, label in entries]
            ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01,.5),
                      frameon=False, fontsize=9)
        legend(axs[0], [(colors['M'], '-', 'Macroalgae'),
                        (colors['P_area'], '-', 'Phytoplankton')])
        legend(axs[1], [(colors['invasion_S'], '-', 'Seagrass invasion')])
        legend(axs[2], [(colors['phyto_effect'], '-', 'Phytoplankton pathway'),
                        (colors['macro_effect'], '-', 'Macroalgal pathway'),
                        (colors['total_effect'], '--', 'Net effect')])
        faces = sorted({r['community'] for path in paths for r in path
                        if r['resident_stability']=='stable' and np.isfinite(r['Psi'])})
        if faces:
            legend(axs[3], [(STATE_COLORS.get(f,'#777777'), '-', f) for f in faces])
        else:
            axs[3].text(.5,.5,'No defined opposing-pathway ratio',
                        transform=axs[3].transAxes, ha='center', va='center', fontsize=9)
        for ax in (axs[:1] if combined else axs):
            ax.set_title(rf'$H={base.H:g}\,\mathrm{{m}},\quad N_{{\mathrm{{wc}}}}={base.N_wc:g}\,\mathrm{{mmol\,N\,m^{{-2}}}}$', fontsize=10)

    stem = f'pelagic_control_g_P_H{base.H:g}'
    fig, axs = plt.subplots(4, 1, figsize=(7.1, 6.8), sharex=True)
    draw_panels(axs, combined=True)
    fig.subplots_adjust(left=.16, right=.72, bottom=.08, top=.95, hspace=.23)
    save(fig, folder, stem)

    names = ('biomass', 'invasion_rate', 'pathway_effects', 'pathway_ratio')
    panels = [plt.subplots(figsize=(7.1, 2.8)) for _ in names]
    draw_panels([ax for _, ax in panels], combined=False)
    for name, (fig, ax) in zip(names, panels):
        fig.subplots_adjust(left=.16, right=.72, bottom=.20, top=.88)
        save(fig, folder, f'{stem}_{name}')


def main():
    values, ctx, job = load_args()
    base = Parameters.from_mapping(values, allow_extra=True)
    if base.tau_D != 0 or int(values.get('n_layers', 1)) != 1:
        raise ValueError('This analysis requires a mixed water column and tau_D = 0.')
    if base.mu_S <= 0:
        raise ValueError('Keep mu_S positive: S is excluded internally, but its invasion is evaluated.')
    if hasattr(base, 'alpha_G'):
        raise RuntimeError('Install the quadratic-only shared equation update first.')
    axis = Axis('g_P', float(values.get('g_P_min', 0)),
                float(values.get('g_P_max', .6)), int(values.get('resolution', 200)))
    discovery = int(values.get('discovery_points', 31))
    max_steps = int(values.get('max_steps', 1200))
    if not np.isfinite([axis.low,axis.high]).all() or not 0 <= axis.low < axis.high:
        raise ValueError('Require 0 <= g_P_min < g_P_max.')
    ctx.checkpoint(0, 'Tracing seagrass-free resident equilibria')
    calls = 0
    def checkpoint(message):
        nonlocal calls
        calls += 1
        ctx.checkpoint(min(75., 75.*calls/(calls+100.)), str(message))
    data = continue_1d(replace(base, mu_S=0.), axis,
                       discovery_points=discovery, max_steps=max_steps,
                       checkpoint=checkpoint)
    ctx.checkpoint(78, 'Evaluating invasion and analytical derivatives')
    paths = []
    for i, path in enumerate(data['paths']):
        if not path or 'S' in path[0]['community']:
            continue
        paths.append([dict(branch_id=i, point_id=j, **diagnose(row, base))
                      for j,row in enumerate(path)])
    rows = [r for path in paths for r in path]
    if not rows:
        raise RuntimeError('No resident branches traced.')
    with (ctx.folder/'pelagic_control.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (ctx.folder/'pelagic_control_settings.json').open('w', encoding='utf-8') as f:
        json.dump(dict(parameters=asdict(base), axis=asdict(axis),
                       discovery_points=discovery, max_steps=max_steps,
                       resident_mu_S=0., diagnostics=data['diagnostics'],
                       engine=data['engine'],
                       stable_points=sum(r['resident_stability']=='stable' for r in rows),
                       interpretation='Stability excludes S invasion; all other producer directions retained.'),
                  f, indent=2, default=str)
    if data['diagnostics']:
        print('Continuation diagnostics saved; inspect settings JSON for coverage limitations.')
    ctx.checkpoint(90, 'Plotting pelagic control analysis')
    plot(paths, base, axis, ctx.folder/'figures')
    ctx.checkpoint(100, 'Completed pelagic control analysis', force=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except StopRequested:
        raise SystemExit(130)
