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
    Parameters, continue_1d, locate_events_1d, jacobian, growth_derivative, per_capita, resources,
)
from model.continuation_config import Axis
from scripts.continuation_plots import axis_label, parameter_symbol, save, VARIABLE_COLORS, STATE_COLORS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scripts.bifurcation_classification import classify_event, MARKERS, LABELS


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
        if row['resident_stability'] != 'unstable':
            segment.append(row)
        else:
            if any(r['resident_stability']=='stable' for r in segment):
                yield segment
            segment = []
    if any(r['resident_stability']=='stable' for r in segment):
        yield segment


def boundary_rows(path, base, axis, checkpoint, diagnostics):
    """Correct transitions on the traced branch before selecting stable portions."""
    for left, right in zip(path, path[1:]):
        yield left
        events, notes = locate_events_1d(base,[axis],[[left],[right]],0,checkpoint)
        diagnostics.extend(notes)
        for event in sorted(events,key=lambda e: abs(e['u']-left['u'])):
            yield classify_event(event,base,[axis])
    yield path[-1]


def mark_events(ax, rows, key, color):
    existing = set(ax.get_legend_handles_labels()[1])
    for row in rows:
        kind = row.get('bifurcation')
        if not kind or not np.isfinite(row[key]):
            continue
        label = LABELS[kind]
        ax.plot(row['g_P'], row[key], ls='none', marker=MARKERS[kind], ms=5,
                markerfacecolor='white', markeredgecolor=color, zorder=5,
                label=label if label not in existing else '_nolegend_')
        existing.add(label)


def plot(paths, base, axis, folder, tag=""):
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
                    mark_events(ax, rows, key, color)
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
            ax.legend(handles=handles+ax.get_legend_handles_labels()[0], loc='center left', bbox_to_anchor=(1.01,.5),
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
    stem = f'pelagic_control_g_P_H{base.H:g}' + tag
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
    axis = Axis('g_P', float(values.get('g_P_min', 0)),
                float(values.get('g_P_max', .6)), int(values.get('resolution', 200)))
    discovery = int(values.get('discovery_points', 31))
    max_steps = int(values.get('max_steps', 1200))
    if not np.isfinite([axis.low,axis.high]).all() or not 0 <= axis.low < axis.high:
        raise ValueError('Require 0 <= g_P_min < g_P_max.')
    key = values.get('comparison_parameter', 'None')
    if key == 'None':
        scenarios = [base]
    else:
        if key not in asdict(base) or key in ('g_P', 'tau_D'):
            raise ValueError('Choose a comparison parameter other than the grazing axis or DON turnover.')
        numbers = [float(item.strip()) for item in str(values.get('comparison_values','')).split(',')]
        if len(set(numbers)) != len(numbers):
            raise ValueError('Comparison values must be distinct.')
        scenarios = [replace(base, **{key: number}) for number in numbers]

    comparisons = []
    figures = ctx.folder/'figures'
    for index, scenario in enumerate(scenarios):
        def checkpoint(message):
            ctx.checkpoint(95*index/len(scenarios), str(message))
        # Use the original equations so each missing species can invade its
        # own resident face. Every path retains its predictor/corrector order.
        # An arm can travel much farther in state space than along the grazing axis.
        # Allow extra corrector steps on long arms in the same trace.
        budget = 4*max_steps
        data = continue_1d(scenario, axis, discovery_points=discovery, max_steps=budget,
                           checkpoint=checkpoint, resident_faces_only=True)

        paths, invasion_paths = [], {species: [] for species in 'MSP'}
        for i, path in enumerate(data['paths']):
            if not path:
                continue
            absent = [j for j, species in enumerate('MSP') if species not in path[0]['community']]
            tracks = {j: [] for j in absent}
            pelagic = []
            for point, row in enumerate(boundary_rows(path, scenario, axis, checkpoint, data["diagnostics"])):
                model = replace(scenario, g_P=row['x'])
                y = [row[c] for c in 'MSP']
                matrix = jacobian(y, model)
                rates = per_capita(y, model)
                event = dict(bifurcation=row.get('classification',''),event_invader=row.get('invader',''))
                for j in absent:
                    residents = [k for k in range(3) if k != j]
                    largest = float(np.max(np.linalg.eigvals(matrix[np.ix_(residents,residents)]).real))
                    stability = 'stable' if largest < -1e-8 else 'unstable' if largest > 1e-8 else 'nonhyperbolic'
                    tracks[j].append(dict(branch_id=i, point_id=point, **event, community=row['community'],
                                          g_P=row['x'], invasion_rate=rates[j], resident_stability=stability))
                    if j == 1:
                        pelagic.append(dict(branch_id=i, point_id=point, **event,
                                            **diagnose(dict(row,stability=stability,max_real=largest),scenario)))
            for j, track in tracks.items():
                invasion_paths['MSP'[j]].append(track)
            if pelagic:
                paths.append(pelagic)
        value = getattr(scenario,key) if key != 'None' else None
        tag = f'_{key}_{value!r}' if value is not None else ''
        folder = ctx.folder/tag[1:] if tag else ctx.folder
        folder.mkdir(exist_ok=True)
        write_scenario(folder, scenario, axis, discovery, budget, data, paths)
        with (folder/'producer_invasion_rates.csv').open('w',newline='',encoding='utf8') as stream:
            writer = None
            for species, tracks in invasion_paths.items():
                for track in tracks:
                    for row in track:
                        record = dict(producer=species, **row)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(record))
                            writer.writeheader()
                        writer.writerow(record)
        plot(paths, scenario, axis, figures, tag)
        comparisons.append((value,invasion_paths))
    plot_comparisons(comparisons, key, axis, figures)
    ctx.checkpoint(100, 'Completed pelagic control analysis', force=True)
    return 0


def plot_comparisons(comparisons, key, axis, folder):
    names = {'M':'Macroalgae', 'S':'Seagrass', 'P':'Phytoplankton'}
    colors = plt.get_cmap('viridis')(np.linspace(.12,.85,len(comparisons)))
    for species, name in names.items():
        fig, ax = plt.subplots(figsize=(7.1, 3.2), layout='constrained')
        for index, ((value, tracks), color) in enumerate(zip(comparisons, colors)):
            label = None if value is None else rf'${parameter_symbol(key)}={value:g}$'
            for path in tracks[species]:
                for rows in stable_segments(path):
                    marker = ('o', 's', '^', 'D', 'v')[index % 5] if len(comparisons)>1 else None
                    ax.plot([r['g_P'] for r in rows], [r['invasion_rate'] for r in rows],
                            color=color, label=label, marker='.' if len(rows)==1 else marker,
                            markersize=3, markevery=(index*.035, .20) if len(rows)>1 else None)
                    mark_events(ax, rows, 'invasion_rate', color)
                    label = None
        ax.axhline(0,color='.45',lw=.8,ls=':')
        ax.set(xlim=(axis.low,axis.high), xlabel=axis_label(axis),
               ylabel=name+r' invasion rate ($\mathrm{d}^{-1}$)')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False)
        save(fig,folder,f'pelagic_control_invasion_{species}_by_{key}')


def write_scenario(folder, base, axis, discovery, max_steps, data, paths):
    rows = [r for path in paths for r in path]
    if not rows:
        raise RuntimeError('No seagrass-free resident branches traced.')
    with (folder/'pelagic_control.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (folder/'pelagic_control_settings.json').open('w', encoding='utf-8') as f:
        json.dump(dict(parameters=asdict(base), axis=asdict(axis),
                       discovery_points=discovery, max_steps=max_steps,
                       diagnostics=data['diagnostics'],
                       engine=data['engine'],
                       stable_points=sum(r['resident_stability']=='stable' for r in rows),
                       interpretation='Stability excludes S invasion; all other producer directions retained.'),
                  f, indent=2, default=str)
    if data['diagnostics']:
        print('Continuation diagnostics saved; inspect settings JSON for coverage limitations.')


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except StopRequested:
        raise SystemExit(130)
