"""Pelagic-control continuation and invasion diagnostics (mixed, tau_D=0)."""
from pathlib import Path
import sys
import csv
import json
from dataclasses import replace, asdict, fields

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from app.core.control import load_args, StopRequested
from model.shared_eqn import (Parameters, continue_1d, locate_events_1d,
    get_invasion_face_eigenvalues, growth_derivative, per_capita, resources, jacobian)
from model.continuation_config import Axis
from scripts.continuation_plots import axis_label, save, VARIABLE_COLORS, STATE_COLORS, event_marker, parameter_symbol
from scripts.bifurcation_classification import classify_event

SPECIES = 'MSP'
NAMES = dict(M='Macroalgae', S='Seagrass', P='Phytoplankton')
RATE_LABEL = r'Invasion rate ($\mathrm{d^{-1}}$)'
BIOMASS_LABEL = r'Biomass ($\mathrm{mmol\,N\,m^{-2}}$)'
STYLES = {'stable': '-', 'unstable': '--', 'nonhyperbolic': ':'}


def comparison_cases(base, values):
    name = str(values.get('comparison_parameter', 'none')).strip()
    if name.lower() in ('', 'none'):
        return name, [(None, base)]
    allowed = {f.name for f in fields(base)} - {'g_P', 'tau_D'}
    if name not in allowed:
        raise ValueError('Choose a model parameter other than the grazing axis or fixed tau_D.')
    raw = values.get('comparison_values', '')
    if isinstance(raw, (tuple, list)):
        chosen = [float(v) for v in raw]
    else:
        chosen = [float(v.strip()) for v in str(raw).replace(';', ',').split(',') if v.strip()]
    if not chosen or not np.isfinite(chosen).all() or len(set(chosen)) != len(chosen):
        raise ValueError('Enter distinct finite comparison values separated by commas.')
    if name in ('gamma', 'beta') and any(v != int(v) for v in chosen):
        raise ValueError('Grazing switches require integer values.')
    cases = [(v, replace(base, **{name: int(v) if name in ('gamma', 'beta') else v})) for v in chosen]
    return name, cases


def label_stability(e):
    a = float(np.max(np.real(e)))
    return ('stable' if a < -1e-8 else 'unstable' if a > 1e-8 else 'nonhyperbolic'), a


def diagnose(row, base):
    """Use actual equilibrium state and the original biological parameters."""
    p = replace(base, g_P=float(row['x']))
    y = np.array([row[c] for c in SPECIES], dtype=float)
    M, S, P = y
    J = jacobian(y, p)
    light, N = resources(y, p)
    rates = per_capita(y, p)
    out = dict(row, g_P=p.g_P, P_area=p.H*P, N=float(N), I_S=float(light[1]))
    for i, c in enumerate(SPECIES):
        if c in row['community']:
            out['invasion_'+c] = np.nan
            out['face_stability_'+c] = 'present'
            out['face_max_real_'+c] = np.nan
        else:
            out['invasion_'+c] = float(rates[i])
            stability, a = label_stability(get_invasion_face_eigenvalues(p, y, invader=c, matrix=J))
            out['face_stability_'+c] = stability
            out['face_max_real_'+c] = a
    # The original pathway decomposition applies only to seagrass-free equilibria.
    metrics = ('dM_dgP', 'dP_dgP', 'phyto_effect', 'macro_shading_effect',
               'macro_interference_effect', 'macro_effect', 'total_effect', 'Psi', 'condition_number')
    out.update({k: np.nan for k in metrics})
    out['derivative_status'] = 'S_present'
    out['resident_stability'] = out['face_stability_S']
    out['resident_max_real'] = out['face_max_real_S']
    out['invasion_possible'] = bool('S' not in row['community'] and rates[1] > 1e-8)
    if 'S' in row['community']:
        return out
    I = float(light[1])
    B = p.mu_S*p.K_I_S*I/(p.K_I_S+I)**2
    resident = [i for i in (0, 2) if SPECIES[i] in row['community']]
    dy = np.zeros(3)
    status, condition = 'ok', 1.
    if resident:
        A = growth_derivative(*y, p, np.exp)[np.ix_(resident, resident)]
        b = np.array([0., 0., P/p.P_ref])[resident]
        scales = np.array([p.H, 1., 1.])[resident]
        A_scaled = A*scales[None, :]
        try:
            s = np.linalg.svd(A_scaled, compute_uv=False)
            condition = float(s[0]/s[-1]) if s[-1] > 0 else np.inf
            if s[-1] <= 1e-10 or condition > 1e9:
                raise np.linalg.LinAlgError('Near singular resident balance')
            dy[resident] = scales*np.linalg.solve(A_scaled, b)
        except np.linalg.LinAlgError:
            dy[:] = np.nan
            status = 'near_singular'
    if out['face_stability_S'] == 'nonhyperbolic' and row.get('kind') == 'fold':
        dy[:] = np.nan
        status = 'nonhyperbolic_fold'
    direct = -B*p.H*p.k_P*dy[2]
    macro_shade = -B*p.k_M*dy[0]
    interference = -p.m_SM*dy[0]
    macro = macro_shade + interference
    psi = -macro/direct if direct > 1e-10 and macro <= 0 else np.nan
    out.update(dM_dgP=dy[0], dP_dgP=dy[2], phyto_effect=direct,
               macro_shading_effect=macro_shade, macro_interference_effect=interference,
               macro_effect=macro, total_effect=direct+macro, Psi=psi,
               condition_number=condition, derivative_status=status)
    return out


def geometry(row):
    return np.r_[float(row['u']), np.log1p(np.maximum(0., [row[c] for c in SPECIES]))/5.]


def insert_events(path, events):
    """Place corrected events in arclength order, not sorted by the control."""
    if len(path) < 2 or not events:
        return path
    g = np.array([geometry(r) for r in path])
    d = np.diff(g, axis=0)
    inserts = {}
    for e in events:
        z = geometry(e)
        t = np.clip(np.sum((z-g[:-1])*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1e-30), 0, 1)
        distance = np.linalg.norm(g[:-1]+t[:,None]*d-z, axis=1)
        i = int(np.argmin(distance))
        inserts.setdefault(i, []).append((float(t[i]), e))
    result = []
    for i, r in enumerate(path):
        result.append(r)
        for _, e in sorted(inserts.get(i, []), key=lambda x:x[0]):
            result.append(e)
    return result


def trace_case(base, axis, discovery, max_steps, checkpoint):
    # Single discovery/continuation pass. Extensions occur inside an advancing
    # branch arm, not by restarting this pass or discarding completed paths.
    budget = int(max_steps)
    checkpoint(f'Tracing producer-absent communities (base budget {budget})')
    data = continue_1d(base, axis, discovery_points=discovery, max_steps=budget,
                       checkpoint=checkpoint, resident_faces_only=True,
                       bounded_extension=True)
    notes = data['diagnostics']
    limits = [n for n in notes if n.get('reason') in ('step_limit','stagnation')]
    attempts = [dict(max_steps=budget, hard_step_budget=min(20000,budget+max(1,budget//2)),
                     step_limits=sum(n.get('reason')=='step_limit' for n in notes),
                     stagnated_arms=sum(n.get('reason')=='stagnation' for n in notes),
                     extended_arms=sum(bool(n.get('extended')) for n in notes),
                     full_continuation_retries=0)]
    if limits:
        print(f'{len(limits)} arm(s) reached a limit or stagnated; see diagnostics for incomplete coverage.', flush=True)
    paths, events, failures = [], [], []
    for i, path in enumerate(data['paths']):
        if not path:
            continue
        checkpoint(f'Correcting bifurcations on branch {i+1}/{len(data["paths"])}')
        corrected, notes = locate_events_1d(base, [axis], [[r] for r in path], 0,
                                            checkpoint=checkpoint)
        classified = []
        for e in corrected:
            ce = classify_event(e, base, [axis])
            classified.append(ce)
            events.append(dict(branch_id=i, **diagnose(ce, base)))
        failures.extend(dict(branch_id=i, **n) for n in notes)
        paths.append([dict(branch_id=i, point_id=j, **diagnose(r, base))
                      for j, r in enumerate(insert_events(path, classified))])
    return dict(paths=paths, events=events, failures=failures, diagnostics=data['diagnostics'],
                engine=data['engine'], attempts=attempts, budget=budget)


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row)) or ['classification', 'classification_status']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def stable_segments(path, key, stability):
    segment = []
    for i, row in enumerate(path):
        status = row[stability]
        endpoint = (status == 'nonhyperbolic' and row.get('kind') and
                    any(path[j][stability] == 'stable' for j in (i-1, i+1)
                        if 0 <= j < len(path)))
        if np.isfinite(row[key]) and (status == 'stable' or endpoint):
            segment.append(row)
        elif segment:
            yield segment
            segment = []
    if segment:
        yield segment


def draw_curve(ax, path, key, color, stability, event_handles, width=1.65):
    visible = False
    for segment in stable_segments(path, key, stability):
        visible = True
        ax.plot([r['g_P'] for r in segment], [r[key] for r in segment],
                color=color, lw=width, marker='.' if len(segment) == 1 else None)
        for row in segment:
            if row.get('kind'):
                mark_event(ax, row, key, event_handles)
    return visible


def mark_event(ax, e, key, handles):
    if not np.isfinite(e.get(key, np.nan)):
        return
    marker, color, label, verified = event_marker(e)
    kwargs = dict(color=color) if marker == 'x' else dict(facecolors=color if verified else 'white', edgecolors=color)
    ax.scatter(e['g_P'], e[key], s=30, marker=marker, linewidths=1., zorder=10, clip_on=True, **kwargs)
    handles.setdefault(label, Line2D([], [], marker=marker, ls='', color=color,
                       markerfacecolor=color if verified else 'none', label=label, markersize=5))


def stability_handles():
    return [Line2D([], [], color='.35', lw=1.5, label='Stable without invader')]


def finish_axis(ax, axis, ylabel, xlabel=True, zero=None):
    curves = [line.get_ydata() for line in ax.lines]
    if curves:
        values = np.concatenate(curves)
        low, high = np.percentile(values, [3, 97])
        if zero is not None:
            low, high = min(low, zero), max(high, zero)
        span = high - low
        if span > 0 and (values.min() < low - span or values.max() > high + span):
            bottom = low if values.min() < low - span else min(low, values.min())
            top = high if values.max() > high + span else max(high, values.max())
            pad = .07 * (top - bottom)
            ax.set_ylim(bottom - pad, top + pad)
    ax.set_xlim(axis.low, axis.high)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.13)
    if xlabel:
        ax.set_xlabel(axis_label(axis))
    if zero is not None:
        ax.axhline(zero, color='.55', lw=.8, ls=':', zorder=0)


def legend(ax, handles):
    if handles:
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01,.5), frameon=False, fontsize=8)


def invasion_panel(ax, datasets, c, axis, shared=False, xlabel=True):
    key, stability = 'invasion_'+c, 'face_stability_'+c
    handles, event_handles = {}, {}
    palette = plt.get_cmap('tab20' if len(datasets) > 10 else 'tab10')
    for i, (label, data) in enumerate(datasets):
        for path in data['paths']:
            face = path[0]['community']
            if c in face:
                continue
            color = palette(i % palette.N) if shared else STATE_COLORS.get(face, '.45')
            if not draw_curve(ax, path, key, color, stability, event_handles):
                continue
            name = label if shared else ('Bare sediment' if face == '0' else face)
            handles.setdefault(name, Line2D([], [], color=color, lw=1.8, label=name))
    finish_axis(ax, axis, NAMES[c]+'\n'+RATE_LABEL,
                xlabel=xlabel, zero=0)
    legend(ax, list(handles.values())+stability_handles()+list(event_handles.values()))


def draw_original(axs, data, axis, combined):
    paths = [p for p in data['paths'] if 'S' not in p[0]['community']]
    colors = dict(M=VARIABLE_COLORS['M'], P_area=VARIABLE_COLORS['P_area'],
                  phyto_effect=VARIABLE_COLORS['P_area'], macro_effect=VARIABLE_COLORS['M'], total_effect='#333333')
    groups = [('M', 'P_area'), ('phyto_effect', 'macro_effect', 'total_effect'), ('Psi',)]
    for j, (ax, keys) in enumerate(zip((axs[0], axs[2], axs[3]), groups)):
        eh = {}
        faces = set()
        for path in paths:
            for k in keys:
                color = STATE_COLORS.get(path[0]['community'], '.45') if k == 'Psi' else colors[k]
                if draw_curve(ax, path, k, color, 'face_stability_S', eh, width=1.8):
                    faces.add(path[0]['community'])
        if j == 0:
            hh = [Line2D([], [], color=colors[k], lw=1.8, label=n) for k,n in [('M','Macroalgae'),('P_area','Phytoplankton')]]
        elif j == 1:
            hh = [Line2D([], [], color=colors[k], lw=1.8, label=n) for k,n in [('phyto_effect','Phytoplankton pathway'),('macro_effect','Macroalgal pathway'),('total_effect','Net effect')]]
        else:
            hh = [Line2D([], [], color=STATE_COLORS.get(f,'.45'), lw=1.8, label=f) for f in sorted(faces)]
            if not faces:
                ax.text(.5,.5,'No defined opposing-pathway ratio', transform=ax.transAxes, ha='center', va='center', fontsize=9)
        legend(ax, hh+stability_handles()+list(eh.values()))
    finish_axis(axs[0], axis, BIOMASS_LABEL, xlabel=not combined)
    invasion_panel(axs[1], [('',data)], 'S', axis, xlabel=not combined)
    finish_axis(axs[2], axis, r'$\mathrm{d}\mathcal{I}_S/\mathrm{d}g_P$ (-)', xlabel=not combined, zero=0)
    finish_axis(axs[3], axis, r'$\Psi$ (-)', zero=1)
    if combined:
        for i, ax in enumerate(axs):
            ax.text(.015,.96,f'({chr(97+i)})',transform=ax.transAxes,va='top',ha='left',fontsize=10)


def plot_case(data, axis, folder, stem):
    fig, axs = plt.subplots(4,1,figsize=(8.4,8.0),sharex=True)
    draw_original(axs, data, axis, True)
    fig.subplots_adjust(left=.16,right=.68,bottom=.07,top=.98,hspace=.28)
    save(fig, folder, stem)
    names = ('biomass','invasion_rate','pathway_effects','pathway_ratio')
    panels = [plt.subplots(figsize=(8.4,3.0)) for _ in names]
    draw_original([ax for _,ax in panels], data, axis, False)
    for name,(fig,ax) in zip(names,panels):
        fig.subplots_adjust(left=.16,right=.68,bottom=.19,top=.97)
        save(fig,folder,f'{stem}_{name}')
    for c in ('M','P'):
        fig, ax = plt.subplots(figsize=(8.4,3.0))
        invasion_panel(ax,[('',data)],c,axis)
        fig.subplots_adjust(left=.16,right=.68,bottom=.19,top=.97)
        save(fig,folder,f'{stem}_invasion_{c}')


def slug(v):
    return format(float(v), '.12g').replace('+','')


def _pelagic_case(index, scenario, key, axis, discovery, max_steps, folder, status_dir, checkpoint=None):
    output_folder = Path(folder)
    if checkpoint is None:
        checkpoint = _pelagic_checkpoint(output_folder, status_dir, index)
    checkpoint('Starting continuation')
    data = trace_case(scenario, axis, discovery, max_steps, checkpoint)
    if not data['paths']:
        raise RuntimeError('No equilibrium branches traced.')
    value = None if key == 'None' else getattr(scenario,key)
    tag = '' if value is None else f'_{key}_{slug(value)}'
    stem = f'pelagic_control_g_P_H{slug(scenario.H)}_Nwc{slug(scenario.N_wc)}{tag}'
    case_folder = output_folder/'comparison_cases'/f'{index+1:04d}'
    case_folder.mkdir(parents=True,exist_ok=True)
    write_csv(case_folder/'pelagic_control.csv', (r for path in data['paths'] for r in path))
    write_csv(case_folder/'pelagic_control_bifurcations.csv', data['events'])
    (case_folder/'pelagic_control_settings.json').write_text(json.dumps(dict(parameters=asdict(scenario), axis=asdict(axis), attempts=data['attempts'], diagnostics=data['diagnostics'], event_correction_failures=data['failures']),indent=2,default=str),encoding='utf-8')
    checkpoint('Plotting case')
    plot_case(data,axis,output_folder/'figures',stem)
    checkpoint('Case finished')
    return data


def _pelagic_fraction(message, previous=0.):
    """Approximate phase progress using completed items, never callback counts."""
    import re
    message = str(message)
    value = previous
    match = re.match(r'Equilibrium overview (\d+)/(\d+)', message)
    if match:
        i,n = map(int, match.groups())
        value = .20*max(0,i-1)/max(1,n)
    match = re.match(r'Checking start (\d+)/(\d+)', message)
    if match:
        i,n = map(int, match.groups())
        value = .20+.55*max(0,i-1)/max(1,n)
    match = re.match(r'Correcting bifurcations on branch (\d+)/(\d+)', message)
    if match:
        i,n = map(int, match.groups())
        value = .75+.15*max(0,i-1)/max(1,n)
    if message == 'Plotting case':
        value = .93
    if message == 'Case finished':
        value = 1.
    return min(1., max(previous, value))


def _pelagic_checkpoint(folder, status_dir, index):
    from time import monotonic, sleep
    from os import replace as atomic_replace
    folder, status_dir = Path(folder), Path(status_dir)
    last, fraction = 0., 0.
    target = status_dir / f'{index}.json'
    def checkpoint(message):
        nonlocal last, fraction
        if (folder/'stop.request').exists() or (status_dir/'abort').exists():
            raise StopRequested()
        while (folder/'pause.request').exists():
            if (folder/'stop.request').exists() or (status_dir/'abort').exists():
                raise StopRequested()
            sleep(.2)
        fraction = _pelagic_fraction(message, fraction)
        now = monotonic()
        if now-last >= .3 or str(message) in ('Plotting case','Case finished'):
            temp = target.with_suffix('.tmp')
            temp.write_text(json.dumps({'message':str(message), 'fraction':fraction}), encoding='utf-8')
            try:
                atomic_replace(temp, target)
            except OSError:
                pass  # Telemetry must not interrupt continuation (e.g. Windows file sharing).
            last = now
    return checkpoint


def _pelagic_run_cases(scenarios, key, axis, discovery, max_steps, requested, ctx):
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    from multiprocessing import get_context
    from tempfile import TemporaryDirectory
    from app.core.worker_tuning import effective_workers
    count = len(scenarios)
    workers = effective_workers(requested, count)
    print(f'Pelagic Control: {count} comparison case(s), {workers} independent worker(s)', flush=True)
    results = [None] * count
    with TemporaryDirectory(prefix='.pelagic_workers_', dir=ctx.folder) as temp:
        status = Path(temp)
        args = [(i, p, key, axis, discovery, max_steps, str(ctx.folder), str(status)) for i,p in enumerate(scenarios)]
        if workers == 1:
            for i, arg in enumerate(args):
                fraction = 0.
                def checkpoint(message):
                    nonlocal fraction
                    fraction = _pelagic_fraction(message, fraction)
                    ctx.checkpoint(95*(i+fraction)/count, f'{i}/{count} cases complete · Case {i+1}: {message}')
                results[i] = _pelagic_case(*arg, checkpoint=checkpoint)
                ctx.checkpoint(95*(i+1)/count, f'Completed case {i+1}/{count}')
            return results
        # Explicit spawn is compatible with Windows and isolates numerical libraries.
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))
        pending = {}
        try:
            for i, arg in enumerate(args):
                pending[pool.submit(_pelagic_case, *arg)] = i
            completed = 0
            while pending:
                done, _ = wait(tuple(pending), timeout=.35, return_when=FIRST_COMPLETED)
                for future in done:
                    i = pending.pop(future)
                    results[i] = future.result()
                    completed += 1
                fraction, messages = 0., []
                for i in pending.values():
                    try:
                        record = json.loads((status/f'{i}.json').read_text(encoding='utf-8'))
                        fraction += record['fraction']
                        messages.append(f'{i+1}: {record["message"]}')
                    except (OSError, ValueError, KeyError):
                        pass
                ctx.checkpoint(95*(completed+fraction)/count,
                               f'{completed}/{count} cases complete · ' + (' | '.join(messages[:3]) or 'Starting workers'))
        except BaseException:
            (status/'abort').touch()
            for future in pending:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return results


def main():
    from model.pelagic_control_config import parse_job
    values, ctx, job = load_args()
    base, axis, discovery, max_steps, key, scenarios, workers = parse_job(values)
    if hasattr(base,'alpha_G'):
        raise RuntimeError('Install the quadratic-only shared equation update first.')
    name = 'none' if key == 'None' else key
    cases = [(None if key == 'None' else getattr(p,key),p) for p in scenarios]
    results = _pelagic_run_cases(scenarios,key,axis,discovery,max_steps,workers,ctx)
    datasets, rows, events, settings = [], [], [], []
    for i, ((value, p), data) in enumerate(zip(cases,results)):
        label = 'Baseline' if value is None else rf'${parameter_symbol(name)}={value:g}$'
        if not data['paths']:
            raise RuntimeError('No equilibrium branches traced.')
        tag = '' if value is None else f'_{name}_{slug(value)}'
        stem = f'pelagic_control_g_P_H{slug(p.H)}_Nwc{slug(p.N_wc)}{tag}'
        datasets.append((label,data))
        rows.extend(dict(comparison_parameter=name,comparison_value=value,**r) for path in data['paths'] for r in path)
        events.extend(dict(comparison_parameter=name,comparison_value=value,**r) for r in data['events'])
        settings.append(dict(parameters=asdict(p),comparison_value=value,engine=data['engine'],
             attempts=data['attempts'],diagnostics=data['diagnostics'],event_correction_failures=data['failures'],
             events=len(data['events']),figure_stem=stem))
        if data['diagnostics'] or data['failures']:
            print(f'{label}: see settings JSON for trace termination and event-correction diagnostics.')
        ctx.checkpoint(95+4*(i+1)/len(cases), f'{label} · merging outputs')
        # Save after each completed comparison so interrupted jobs retain prior cases.
        write_csv(ctx.folder/'pelagic_control.csv',rows)
        write_csv(ctx.folder/'pelagic_control_bifurcations.csv',events)
        (ctx.folder/'pelagic_control_settings.json').write_text(json.dumps(dict(axis=asdict(axis),
              comparison_parameter=name,discovery_points=discovery,cases=settings,
              interpretation='Invasion is evaluated only when the producer is absent. Stability excludes only its invasion direction. Undefined pathway ratios and unresolved traces are not filled.'),indent=2,default=str),encoding='utf-8')
    ctx.checkpoint(99,'Plotting shared invasion rates')
    for c in SPECIES:
        fig,ax = plt.subplots(figsize=(8.4,3.4))
        invasion_panel(ax,datasets,c,axis,shared=True)
        fig.subplots_adjust(left=.16,right=.68,bottom=.19,top=.97)
        save(fig,ctx.folder/'figures',f'pelagic_control_shared_{name}_invasion_{c}')
    ctx.checkpoint(100,'Completed pelagic control analysis',force=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except StopRequested:
        raise SystemExit(130)
