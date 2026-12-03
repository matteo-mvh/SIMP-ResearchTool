
"""Stable eelgrass branches and potential hysteresis fields.

All ecological equations and equilibrium calculations are imported
from the shared SIMP model.

Factorial plots:
    Rows    = macroalgal mesograzer response
    Columns = phytoplankton grazing alpha_G

Mechanism ablations are displayed separately.
"""

from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import csv
import json
import math
import numpy as np

from model.shared_eqn import solve_equilibria
from model.equation_sensitivity_config import parse_job, MESO
from model.parameter_metadata import parameter_schema

# ==============================================================
# Equilibrium assessment
# ==============================================================

def assess(equilibria, tol):
    """Identify distinct, strictly stable eelgrass biomass levels."""

    stable = [
        e for e in equilibria
        if e.stability.classification == 'stable'
    ]

    marginal = sum(
        e.stability.classification == 'nonhyperbolic'
        for e in equilibria
    )

    levels = sorted(float(e.biomass[1]) for e in stable)
    delta = levels[-1] - levels[0] if levels else None

    if delta is not None and delta > tol:
        status = 'multiple_S'
    elif marginal or not levels:
        status = 'unresolved'
    else:
        status = 'single_S'

    return dict(
        status=status,
        stable_count=len(stable),
        marginal_count=marginal,
        S_min=levels[0] if levels else None,
        S_max=levels[-1] if levels else None,
        delta_S=delta,
        stable=stable,
    )

def evaluate(task):
    """Evaluate one parameter combination."""

    vid, p, kind, depth_index, i, j, x, y, grid, refine, tol = task

    row = dict(
        variant=vid,
        kind=kind,
        depth_index=depth_index,
        i=i,
        j=j,
        x=x,
        y=y,
        H=p.H,
    )

    try:
        equilibria = solve_equilibria(
            p,
            grid_points=grid,
            refinement_levels=refine,
        )

        result = assess(equilibria, tol)
        stable = result.pop('stable')

        states = [
            dict(
                community=e.community,
                M=e.biomass[0],
                S=e.biomass[1],
                P=e.biomass[2],
                N=e.nitrogen,
                **({"D": e.biomass[3]} if len(e.biomass)==4 else {}),
                max_real_eigenvalue=e.stability.spectral_abscissa,
                residual=e.residual_norm,
            )
            for e in stable
        ]

        row.update(result, error='')

    except (
        ValueError,
        ArithmeticError,
        RuntimeError,
        np.linalg.LinAlgError,
    ) as exc:

        row.update(
            status='unresolved',
            stable_count=0,
            marginal_count=0,
            S_min=None,
            S_max=None,
            delta_S=None,
            error=f'{type(exc).__name__}: {exc}',
        )

        states = []

    return row, states

# ==============================================================
# General plotting helpers
# ==============================================================

def axis_label(name):
    unit = parameter_schema()[name].get('unit', '')
    return name + (f' ({unit})' if unit else '')

def intervals(rows):
    """Contiguous sampled intervals with distinct stable S levels."""

    rows = sorted(rows, key=lambda r: r['i'])
    out = []
    i = 0

    while i < len(rows):

        if rows[i]['status'] != 'multiple_S':
            i += 1
            continue

        j = i

        while (
            j + 1 < len(rows)
            and rows[j + 1]['status'] == 'multiple_S'
        ):
            j += 1

        out.append(dict(
            x_first=rows[i]['x'],
            x_last=rows[j]['x'],
            sample_span=rows[j]['x'] - rows[i]['x'],
            left_neighbor=rows[i - 1]['x'] if i else None,
            right_neighbor=(
                rows[j + 1]['x']
                if j + 1 < len(rows) else None
            ),
            left_status=(
                rows[i - 1]['status']
                if i else 'scan_limit'
            ),
            right_status=(
                rows[j + 1]['status']
                if j + 1 < len(rows) else 'scan_limit'
            ),
        ))

        i = j + 1

    return out

def save_fig(fig, folder, name):
    """Save both raster and vector versions."""

    import matplotlib.pyplot as plt

    fig.savefig(
        folder / (name + '.png'),
        dpi=270,
        bbox_inches='tight',
    )

    fig.savefig(
        folder / (name + '.pdf'),
        bbox_inches='tight',
    )

    plt.close(fig)

# ==============================================================
# Equation metadata and factorial layout
# ==============================================================

MESO_ORDER = [
    (0, 1),
    (1, 1),
    (1, 2),
]

MESO_COLORS = {
    (0, 1): '#2878B5',
    (1, 1): '#D88728',
    (1, 2): '#278360',
}

SHAPE_PARAMETERS = {
    'gamma',
    'beta',
    'alpha_G',
}

def meso_pair(p):
    return int(p.gamma), int(p.beta)

def is_ablation(p, baseline):
    """Identify variants changing parameters other than equation shape."""

    current = asdict(p)
    reference = asdict(baseline)

    return any(
        current[key] != reference[key]
        for key in reference
        if key not in SHAPE_PARAMETERS
    )

def variant_label(k, variants):
    """Describe the real equation combination, including the baseline."""

    name, p = variants[k]
    baseline = variants[0][1]

    if is_ablation(p, baseline):
        return name

    pair = meso_pair(p)
    meso = MESO.get(pair, str(pair))

    label = (
        f'{meso}, '
        rf'$\alpha_G={p.alpha_G:g}$'
    )

    if k == 0:
        label += ' (baseline)'

    return label

def variant_color(k, variants):
    """Use consistent colours for each mesograzer response."""

    name, p = variants[k]

    if is_ablation(p, variants[0][1]):
        return '#777777'

    return MESO_COLORS.get(meso_pair(p), '#333333')

def factorial_layout(variants):
    """Build the panel matrix using actual equation parameters.

    Matrix entries contain original variant indices, preserving the
    relationship with all calculated results and exported CSV files.

    None means this equation combination was not evaluated.
    """

    baseline = variants[0][1]

    regular = [
        k for k, (_, p) in enumerate(variants)
        if not is_ablation(p, baseline)
    ]

    ablations = [
        k for k, (_, p) in enumerate(variants)
        if is_ablation(p, baseline)
    ]

    present_pairs = {
        meso_pair(variants[k][1])
        for k in regular
    }

    pairs = [
        pair for pair in MESO_ORDER
        if pair in present_pairs
    ]

    alphas = sorted({
        float(variants[k][1].alpha_G)
        for k in regular
    })

    lookup = {
        (
            meso_pair(variants[k][1]),
            float(variants[k][1].alpha_G),
        ): k
        for k in regular
    }

    matrix = [
        [
            lookup.get((pair, alpha))
            for alpha in alphas
        ]
        for pair in pairs
    ]

    return matrix, pairs, alphas, ablations

def panel_groups(variants):
    """Return equation and optional ablation panel layouts.

    Ablations are never inserted into the factorial equation matrix.
    """

    matrix, pairs, alphas, ablations = factorial_layout(variants)

    groups = [
        dict(
            suffix='',
            matrix=matrix,
            rows=[
                MESO[pair]
                + rf'  $(\gamma={pair[0]},\ \beta={pair[1]})$'
                for pair in pairs
            ],
            columns=[
                rf'$\alpha_G={alpha:g}$'
                for alpha in alphas
            ],
            factorial=True,
        )
    ]

    if ablations:

        cols = min(3, len(ablations))
        nr = math.ceil(len(ablations) / cols)

        matrix = [
            [
                ablations[r * cols + c]
                if r * cols + c < len(ablations)
                else None
                for c in range(cols)
            ]
            for r in range(nr)
        ]

        groups.append(dict(
            suffix='_ablations',
            matrix=matrix,
            rows=[],
            columns=[],
            factorial=False,
        ))

    return groups

def panel_size(group):
    matrix = group['matrix']
    return len(matrix), len(matrix[0])

def label_panel(ax, r, c, k, group, variants):
    """Apply column and row headings without repeating every title."""

    if group['factorial']:

        if r == 0:
            ax.set_title(
                group['columns'][c],
                fontsize=12,
                fontweight='semibold',
                pad=10,
            )

        if c == 0:
            ax.set_ylabel(
                group['rows'][r],
                fontsize=10,
                fontweight='semibold',
                labelpad=12,
            )

    elif k is not None:

        ax.set_title(
            variants[k][0],
            fontsize=10,
        )

    if k is None:

        if group['factorial']:

            ax.set_facecolor('#f4f4f4')

            ax.text(
                .5, .5,
                'Not evaluated',
                transform=ax.transAxes,
                ha='center',
                va='center',
                fontsize=9,
                color='#999999',
            )

            ax.tick_params(
                axis='both',
                which='both',
                length=0,
            )

        else:
            ax.set_visible(False)

        return

    # Identify the baseline without treating it as another equation.
    if k == 0:

        ax.text(
            .97, .95,
            'Baseline',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=8,
            color='#555555',
            bbox=dict(
                facecolor='white',
                edgecolor='#bbbbbb',
                alpha=.85,
                boxstyle='round,pad=.25',
            ),
            zorder=10,
        )

def baseline_description(variants):

    p = variants[0][1]
    pair = meso_pair(p)

    return (
        f"Baseline: {MESO.get(pair, str(pair))}, "
        rf"$\gamma={pair[0]}$, "
        rf"$\beta={pair[1]}$, "
        rf"$\alpha_G={p.alpha_G:g}$"
    )

# ==============================================================
# Stable eelgrass branches
# ==============================================================

def plot_branches(folder, variants, depths, v, rows, states):

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    matrix, pairs, alphas, ablations = factorial_layout(variants)

    # Sort the overlay legend and hysteresis strip by equation type.
    order = [
        k
        for line in matrix
        for k in line
        if k is not None
    ] + ablations

    n = len(order)

    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '<', '>']

    alpha_markers = {
        alpha: markers[i % len(markers)]
        for i, alpha in enumerate(alphas)
    }

    def marker_for(k):

        if k in ablations:
            return markers[ablations.index(k) % len(markers)]

        return alpha_markers[
            float(variants[k][1].alpha_G)
        ]

    for d, h in enumerate(depths):

        depth_title = (
            ''
            if v['x_parameter'] == 'H'
            else f' · H = {h:g} m'
        )

        # ------------------------------------------------------
        # Combined comparison figure
        # ------------------------------------------------------

        fig, (ax, strip) = plt.subplots(
            2, 1,
            figsize=(12, max(6, 4 + .30 * n)),
            sharex=True,
            gridspec_kw={
                'height_ratios': [3, max(1, .23 * n)]
            },
            layout='constrained',
        )

        for position, k in enumerate(order):

            color = variant_color(k, variants)
            marker = marker_for(k)

            ss = states.get((k, d), [])
            rr = rows.get((k, d), [])

            # Plot independent equilibrium samples, not
            # interpolated continuation branches.
            if ss:

                ax.scatter(
                    [s['x'] for s in ss],
                    [s['S'] for s in ss],
                    s=22 if k == 0 else 12,
                    marker=marker,
                    facecolors='none' if k == 0 else color,
                    edgecolors=color,
                    linewidths=.9 if k == 0 else .5,
                    alpha=.85,
                    zorder=4 if k == 0 else 2,
                )

            for status, symbol, status_color in [
                ('multiple_S', 's', color),
                ('unresolved', 'x', '#999999'),
            ]:

                xs = [
                    r['x'] for r in rr
                    if r['status'] == status
                ]

                if xs:
                    strip.scatter(
                        xs,
                        [position] * len(xs),
                        s=18,
                        marker=symbol,
                        color=status_color,
                        linewidths=.7,
                    )

        ax.set(
            ylabel='Stable eelgrass S (mmol N/m²)',
            xlim=(v['x_min'], v['x_max']),
        )

        ax.set_ylim(
            bottom=-max(.5, ax.get_ylim()[1] * .025)
        )

        ax.grid(alpha=.18)

        handles = [

            Line2D(
                [], [],
                color=variant_color(k, variants),
                marker=marker_for(k),
                ls='none',
                label=variant_label(k, variants),
                markerfacecolor=(
                    'none' if k == 0
                    else variant_color(k, variants)
                ),
            )

            for k in order
        ]

        ax.legend(
            handles=handles,
            loc='upper left',
            bbox_to_anchor=(1.01, 1),
            fontsize=8,
            frameon=False,
        )

        strip.set_yticks(
            range(n),
            [variant_label(k, variants) for k in order],
            fontsize=8,
        )

        strip.set_ylim(n - .5, -.5)
        strip.grid(axis='x', alpha=.15)

        strip.set_xlabel(
            axis_label(v['x_parameter'])
        )

        strip.set_title(
            'Potential hysteresis: distinct stable S levels'
            ' · grey × = unresolved',
            fontsize=9,
            loc='left',
        )

        fig.suptitle(
            'Stable eelgrass equilibria · equation comparison'
            + depth_title
        )

        save_fig(
            fig,
            folder,
            f'equation_branches_{d + 1:02d}',
        )

        # ------------------------------------------------------
        # Factorial panels and separate ablation panels
        # ------------------------------------------------------

        all_s = [
            s['S']
            for k in range(len(variants))
            for s in states.get((k, d), [])
        ]

        ymax = max(all_s, default=1.)
        ymax = max(ymax, 1.)

        for group in panel_groups(variants):

            nr, nc = panel_size(group)

            fig, axs = plt.subplots(
                nr, nc,
                figsize=(max(5.5, 4.1 * nc), max(3.8, 2.85 * nr)),
                sharex=True,
                sharey=True,
                squeeze=False,
                layout='constrained',
            )

            for r in range(nr):

                for c in range(nc):

                    ax = axs[r, c]
                    k = group['matrix'][r][c]

                    label_panel(
                        ax, r, c, k, group, variants
                    )

                    ax.set_xlim(
                        v['x_min'], v['x_max']
                    )

                    ax.set_ylim(
                        -.035 * ymax,
                        1.07 * ymax,
                    )

                    if k is None:
                        continue

                    rr = rows.get((k, d), [])
                    ss = states.get((k, d), [])

                    color = variant_color(k, variants)

                    # Shade only sampled intervals containing
                    # distinct strictly stable eelgrass levels.
                    for a in intervals(rr):

                        if a['x_last'] > a['x_first']:

                            ax.axvspan(
                                a['x_first'],
                                a['x_last'],
                                color=color,
                                alpha=.14,
                                lw=0,
                            )

                        else:

                            ax.axvline(
                                a['x_first'],
                                color=color,
                                alpha=.5,
                                lw=.8,
                            )

                    if ss:

                        ax.scatter(
                            [s['x'] for s in ss],
                            [s['S'] for s in ss],
                            s=12,
                            color=color,
                            linewidths=0,
                            zorder=3,
                        )

                    unknown = [
                        q['x'] for q in rr
                        if q['status'] == 'unresolved'
                    ]

                    if unknown:

                        ax.scatter(
                            unknown,
                            [.035] * len(unknown),
                            transform=ax.get_xaxis_transform(),
                            marker='x',
                            color='#888888',
                            s=15,
                            zorder=4,
                        )

                    ax.grid(alpha=.15)
                    ax.set_axisbelow(True)

            fig.supxlabel(
                axis_label(v['x_parameter'])
            )

            fig.supylabel(
                'Stable eelgrass S (mmol N/m²)'
            )

            if group['factorial']:
                title = 'Stable eelgrass branches by equation'
            else:
                title = 'Stable eelgrass branches · mechanism ablations'

            fig.suptitle(
                title + depth_title
                + '\n'
                + baseline_description(variants),
                fontsize=12,
            )

            from matplotlib.patches import Patch

            fig.legend(
                handles=[
                    Patch(
                        facecolor='#999999',
                        alpha=.20,
                        label='Potential hysteresis',
                    ),
                    Line2D(
                        [], [],
                        color='#888888',
                        marker='x',
                        ls='none',
                        label='Unresolved',
                    ),
                ],
                loc='outside lower center',
                ncol=2,
                fontsize=8,
                frameon=False,
            )

            save_fig(
                fig,
                folder,
                f'equation_branches_panels'
                f'{group["suffix"]}_{d + 1:02d}',
            )

# ==============================================================
# Two-dimensional potential hysteresis fields
# ==============================================================

def plot_maps(folder, variants, v, maps):

    import matplotlib.pyplot as plt

    from matplotlib.colors import (
        ListedColormap,
        BoundaryNorm,
        Normalize,
    )

    from matplotlib.patches import Patch

    xs = np.linspace(
        v['x_min'],
        v['x_max'],
        v['map_x_points'],
    )

    ys = np.linspace(
        v['y_min'],
        v['y_max'],
        v['map_y_points'],
    )

    def mesh(rows, mode):

        arr = np.full(
            (len(ys), len(xs)),
            np.nan,
        )

        for r in rows:

            if r['status'] == 'unresolved':
                continue

            multiple = r['status'] == 'multiple_S'

            if mode == 'status':
                value = int(multiple)
            else:
                value = r['delta_S'] if multiple else 0.

            arr[r['j'], r['i']] = value

        return arr

    # Shared colour scale, including ablation figures.
    delta_max = max(
        [
            r['delta_S']
            for rr in maps.values()
            for r in rr
            if r['status'] == 'multiple_S'
        ] or [1.]
    )

    for mode in ('status', 'delta'):

        if mode == 'status':

            cmap = ListedColormap([
                '#f5f5f3',
                '#276b52',
            ])

            norm = BoundaryNorm(
                [-.5, .5, 1.5],
                2,
            )

        else:

            cmap = plt.get_cmap('viridis').copy()
            norm = Normalize(0, delta_max)

        cmap.set_bad('#b7b7b7')

        for group in panel_groups(variants):

            nr, nc = panel_size(group)

            fig, axs = plt.subplots(
                nr, nc,
                figsize=(
                    max(5.5, 4.2 * nc),
                    max(4.2, 3.25 * nr),
                ),
                sharex=True,
                sharey=True,
                squeeze=False,
                layout='constrained',
            )

            active_axes = []
            im = None

            for r in range(nr):

                for c in range(nc):

                    ax = axs[r, c]
                    k = group['matrix'][r][c]

                    label_panel(
                        ax, r, c, k, group, variants
                    )

                    ax.set(
                        xlim=(xs[0], xs[-1]),
                        ylim=(ys[0], ys[-1]),
                    )

                    if k is None:
                        continue

                    rr = maps.get(k, [])
                    arr = mesh(rr, mode)

                    im = ax.pcolormesh(
                        xs,
                        ys,
                        np.ma.masked_invalid(arr),
                        shading='nearest',
                        cmap=cmap,
                        norm=norm,
                        rasterized=True,
                    )

                    active_axes.append(ax)

            if mode == 'status':

                handles = [

                    Patch(
                        color='#276b52',
                        label='Multiple distinct stable S levels',
                    ),

                    Patch(
                        color='#f5f5f3',
                        ec='#cccccc',
                        label='No distinct stable S pair detected',
                    ),

                    Patch(
                        color='#b7b7b7',
                        label='Unresolved',
                    ),
                ]

            else:

                if im is not None:

                    fig.colorbar(
                        im,
                        ax=active_axes,
                        label='ΔS (mmol N/m²)',
                        shrink=.85,
                        pad=.025,
                    )

                handles = [
                    Patch(
                        color='#b7b7b7',
                        label='Unresolved',
                    )
                ]

            fig.legend(
                handles=handles,
                loc='outside lower center',
                ncol=len(handles),
                fontsize=8,
                frameon=False,
            )

            fig.supxlabel(
                axis_label(v['x_parameter'])
            )

            fig.supylabel(
                axis_label(v['y_parameter'])
            )

            title = (
                'Potential hysteresis fields'
                if mode == 'status'
                else 'Difference between stable eelgrass biomass levels'
            )

            if not group['factorial']:
                title += ' · mechanism ablations'

            fig.suptitle(
                title
                + '\n'
                + baseline_description(variants),
                fontsize=12,
            )

            save_fig(
                fig,
                folder,
                'equation_fields_'
                + mode
                + group['suffix'],
            )

# ==============================================================
# Numerical summaries
# ==============================================================

def summarize(rows):

    counts = {
        status: sum(
            r['status'] == status
            for r in rows
        )
        for status in (
            'multiple_S',
            'single_S',
            'unresolved',
        )
    }

    known = (
        counts['multiple_S']
        + counts['single_S']
    )

    return dict(
        samples=len(rows),
        **counts,
        known_grid_fraction=(
            counts['multiple_S'] / known
            if known else None
        ),
        max_delta_S=max(
            [
                r['delta_S']
                for r in rows
                if r['status'] == 'multiple_S'
            ] or [0.]
        ),
    )

# ==============================================================
# Main analysis
# ==============================================================

def run(values, ctx):

    base, variants, depths, v, total = parse_job(values)
    from app.core.worker_tuning import effective_workers
    v = dict(v, workers=effective_workers(v['workers'],total))

    folder = Path(ctx.folder)
    folder.mkdir(parents=True, exist_ok=True)

    figures = folder / 'figures'
    figures.mkdir(exist_ok=True)

    # Preserve the original variant indices for reproducibility.
    (folder / 'equation_variants.json').write_text(
        json.dumps(
            [
                dict(
                    id=k,
                    name=name,
                    parameters=asdict(p),
                )
                for k, (name, p) in enumerate(variants)
            ],
            indent=2,
        ),
        encoding='utf-8',
    )

    xname = v['x_parameter']
    yname = v['y_parameter']

    g = v['root_grid_points']
    r = v['root_refinement']
    tol = v['S_difference_tol']

    def tasks():

        for k, (name, p) in enumerate(variants):

            # One-dimensional equilibrium scans.
            for d, h in enumerate(depths):

                for i, x in enumerate(
                    np.linspace(
                        v['x_min'],
                        v['x_max'],
                        v['branch_points'],
                    )
                ):

                    yield (
                        k,
                        replace(
                            p,
                            **{
                                'H': h,
                                xname: float(x),
                            }
                        ),
                        'branch',
                        d, i, 0,
                        float(x),
                        None,
                        g, r, tol,
                    )

            # Two-dimensional equilibrium scans.
            if v['map_enabled']:

                for j, y in enumerate(
                    np.linspace(
                        v['y_min'],
                        v['y_max'],
                        v['map_y_points'],
                    )
                ):

                    for i, x in enumerate(
                        np.linspace(
                            v['x_min'],
                            v['x_max'],
                            v['map_x_points'],
                        )
                    ):

                        yield (
                            k,
                            replace(
                                p,
                                **{
                                    xname: float(x),
                                    yname: float(y),
                                }
                            ),
                            'map',
                            -1, i, j,
                            float(x),
                            float(y),
                            g, r, tol,
                        )

    branch_rows = {}
    branch_states = {}
    maps = {}

    errors = 0
    done = 0
    stable_count = 0
    summary = []

    rowkeys = [
        'variant',
        'kind',
        'depth_index',
        'i',
        'j',
        'x',
        'y',
        'H',
        'status',
        'stable_count',
        'marginal_count',
        'S_min',
        'S_max',
        'delta_S',
        'error',
    ]

    statekeys = [
        'variant',
        'kind',
        'depth_index',
        'i',
        'j',
        'x',
        'y',
        'H',
        'community',
        'M',
        'S',
        'P',
        'N',
        'max_real_eigenvalue',
        'residual',
    ]

    pool = (
        ProcessPoolExecutor(
            max_workers=v['workers']
        )
        if v['workers'] > 1
        else None
    )

    try:

        with (
            (folder / 'equation_grid.csv').open(
                'w',
                newline='',
                encoding='utf-8',
            ) as f,

            (folder / 'stable_equilibria.csv').open(
                'w',
                newline='',
                encoding='utf-8',
            ) as fs,
        ):

            w = csv.DictWriter(
                f,
                fieldnames=rowkeys,
            )

            ws = csv.DictWriter(
                fs,
                fieldnames=statekeys,
            )

            w.writeheader()
            ws.writeheader()

            it = iter(tasks())

            batch_size = max(
                1,
                min(64, v['workers'] * 8),
            )

            while batch := list(
                islice(it, batch_size)
            ):

                ctx.checkpoint(
                    85 * done / total,
                    f'Equation sensitivity · '
                    f'{done:,}/{total:,} equilibrium solves',
                )

                results = (
                    pool.map(
                        evaluate,
                        batch,
                        chunksize=2,
                    )
                    if pool
                    else map(evaluate, batch)
                )

                for row, ss in results:

                    w.writerow(row)

                    errors += bool(row['error'])
                    done += 1
                    stable_count += len(ss)

                    key = (
                        row['variant'],
                        row['depth_index'],
                    )

                    if row['kind'] == 'branch':

                        branch_rows.setdefault(
                            key, []
                        ).append(row)

                    else:

                        maps.setdefault(
                            row['variant'], []
                        ).append(row)

                    for s in ss:

                        state = {
                            **{
                                k: row[k]
                                for k in statekeys[:8]
                            },
                            **s,
                        }

                        ws.writerow(state)

                        if row['kind'] == 'branch':

                            branch_states.setdefault(
                                key, []
                            ).append(state)

                f.flush()
                fs.flush()

    finally:

        if pool:

            pool.shutdown(
                wait=True,
                cancel_futures=True,
            )

    if errors == total:

        raise RuntimeError(
            'All equilibrium solves failed; '
            'inspect equation_grid.csv'
        )

    # ----------------------------------------------------------
    # Summaries
    # ----------------------------------------------------------

    for k, (name, p) in enumerate(variants):

        for d, h in enumerate(depths):

            rr = branch_rows[k, d]

            summary.append(dict(
                variant=k,
                name=name,
                kind='branch',
                H=None if xname == 'H' else h,
                **summarize(rr),
                intervals=intervals(rr),
            ))

        if v['map_enabled']:

            summary.append(dict(
                variant=k,
                name=name,
                kind='map',
                **summarize(maps[k]),
            ))

    report = dict(
        analysis='equation_sensitivity',
        x_parameter=xname,
        y_parameter=(
            yname if v['map_enabled']
            else None
        ),
        solves=done,
        errors=errors,
        stable_equilibria=stable_count,
        S_difference_tol=tol,
        base=asdict(base),
        settings=v,
        comparisons=summary,
        limitation=(
            'Equilibrium scan only: detected coexistence '
            'of distinct stable S levels is potential hysteresis, '
            'not proof of directional hysteresis. '
            'Grid may miss narrow branches; no cycles or '
            'unstable branches plotted. Fractions are sampled-grid '
            'fractions, not certified areas.'
        ),
    )

    (folder / 'summary.json').write_text(
        json.dumps(report, indent=2),
        encoding='utf-8',
    )

    # ----------------------------------------------------------
    # Figures
    # ----------------------------------------------------------

    ctx.checkpoint(
        86,
        'Plotting stable eelgrass branches',
        force=True,
    )

    import matplotlib
    matplotlib.use('Agg', force=True)

    import matplotlib.pyplot as plt

    with plt.rc_context({
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
    }):

        plot_branches(
            figures,
            variants,
            depths,
            v,
            branch_rows,
            branch_states,
        )

        if v['map_enabled']:

            ctx.checkpoint(
                94,
                'Plotting potential hysteresis fields',
                force=True,
            )

            plot_maps(
                figures,
                variants,
                v,
                maps,
            )

    ctx.checkpoint(
        100,
        'Completed equation sensitivity',
        force=True,
    )

    return report