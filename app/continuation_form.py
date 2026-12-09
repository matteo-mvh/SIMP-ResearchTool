"""Split continuation job editor, with model parameters and task controls."""
import json
from dataclasses import asdict
from app.grazing_choice import grazing_choice
import tkinter as tk
from tkinter import ttk, messagebox
from app.parameter_inspection import seed_parameters
from app.analysis_layout import equal_panels, scroll_panel, wrap_labels
from model.shared_eqn import Parameters
from model.parameter_metadata import GROUPS
from model.continuation_config import parse_job
from app.core.job_eta import (bind_creation_estimate, continuation_values,)

# Short display labels only; backend keys and validation remain unchanged.
CONTINUATION_LABELS = {
    'depth_count': 'Depth count',
    'basin_sampling_mode': 'Basin method',
    'basin_manifold_resolution': 'Manifold resolution (coarse nodes)',
    'basin_manifold_audit': 'Independent manifold audit samples',
    'basin_S_max': 'Common maximum initial S (0 = automatic)',
    'basin_days': 'Maximum integration days per seed',
    'basin_cycles': 'Search for stable periodic attractors',
    'basin_samples': 'Volume audit samples per parameter point',
    'depths': 'Depths (m)',
    'depth_workers': 'Workers (depths / branches / cycles)',
    'cycle_strategy': 'Periodic analysis method',
    'cycle_grid': 'Stable attractors: coarse grid per axis',
    'cycle_budget': 'Stable attractors: max locations per depth',
    'cycle_refinement': 'Stable attractors: adaptive refinement rounds',
    'x_parameter': 'X parameter',
    'x_min': 'X min',
    'x_max': 'X max',
    'x_resolution': 'X resolution (step limit)',
    'y_parameter': 'Y parameter',
    'y_min': 'Y min',
    'y_max': 'Y max',
    'y_resolution': 'Y resolution (step limit)',
    'discovery_points': 'Discovery points (per transect)',
    'transects': 'Transects (per axis)',
    'discovery_refinement': 'Discovery refinement (local seed searches)',
    'max_steps': 'Max steps (per direction)',
    'adaptive_step_factor': 'Adaptive step factor (max step multiplier)',
    'reuse_native': 'Native reuse (experimental)',
    'region_samples': 'Region samples (stability checks)',
    'refinement_rounds': 'Refinement rounds',
    'refinement_searches': 'Refinement searches (per round)',
}


class ContinuationForm(tk.Frame):
    def __init__(self, parent, app, spec, seed_id=None):
        from app.ui import C, label, button, px
        super().__init__(parent, bg=C['bg'])
        self.app, self.spec = app, spec
        self.is_pelagic_control = spec.form == 'pelagic_control'
        self.is_timeseries = spec.form == 'timeseries'
        self.is_basin_scan = spec.form == 'basin_scan'
        self.is_equilibrium_grid = spec.form == 'equilibrium_grid'
        self.is_loop_analysis = spec.form == 'loop_analysis'
        self.dimensions = 0 if (self.is_timeseries or self.is_pelagic_control) else 1 if spec.form in ('continuation_1d','basin_scan','loop_analysis') else 2
        self.controls, self.widgets = {}, {}
        self.seed = tk.StringVar(value='')
        self.name = tk.StringVar()
        top = tk.Frame(self, bg=C['bg']); top.pack(fill='x', pady=(0, px(6)))
        button(top, '← Analyses', lambda: app.navigate('Create job')).pack(side='left')
        label(top, 'Seed', bg=C['bg']).pack(side='left', padx=px(8))
        entry = ttk.Entry(top, textvariable=self.seed, width=25)
        entry.pack(side='left', fill='x', expand=True)
        entry.bind('<Return>', lambda e: self.load_seed())
        button(top, 'Load', self.load_seed).pack(side='left', padx=px(6))
        button(top, 'Browse seed library', self.browse).pack(side='left')
        self.note = tk.StringVar(value='Choose a seed or edit the model. Continuation axes and depth are set on the right.')
        if 'panel_parameter' in spec.parameters:self.note.set('Choose continuation axes and comparison values on the right.')
        if self.is_pelagic_control:self.note.set('Mixed model only, instantaneous recycling. Set grazing range and independent comparison workers on the right.')
        if self.is_timeseries:self.note.set('Choose a seed or edit the model. Time, initial biomasses, plots and depths are set on the right.')
        if self.is_equilibrium_grid:self.note.set('Choose a seed or edit model parameters. Set independent grid axes, depths and solver workers on the right.')
        if self.is_loop_analysis:self.note.set('Mixed three-state model only (tau_D = 0). Edit parameters or load a seed; choose nitrogen range on the right.')
        label(self, '', 9, muted=True, bg=C['bg'], textvariable=self.note,
              wraplength=px(900), justify='left').pack(anchor='w', pady=(0, px(8)))
        bottom = tk.Frame(self, bg='white'); bottom.pack(side='bottom', fill='x', pady=(px(8),0))
        label(bottom, 'Run name (required)', 10, True).pack(side='left', padx=px(8))
        ttk.Entry(bottom, textvariable=self.name, width=25).pack(side='left', fill='x', expand=True)
        draft_button = button(bottom, 'Create draft', lambda: self.save(False))
        draft_button.pack(side='left', padx=px(6))
        queue_button = button(bottom, 'Create & queue', lambda: self.save(True), primary=True)
        queue_button.pack(side='left')
        left, right = equal_panels(self, background='white', divider=C['line'], gap=px(7))
        header = tk.Frame(left,bg='white'); header.pack(fill='x', padx=px(10), pady=px(8))
        label(header,'Model parameters',12,True).pack(side='left')
        button(header,'Reset defaults',self.reset).pack(side='right')
        form = self.scroll_panel(left)
        for group, items in GROUPS:
            label(form,group,11,True).pack(anchor='w',padx=px(10),pady=(px(12),px(4)))
            for key, description, unit in items:
                row=tk.Frame(form,bg='white');row.pack(fill='x',padx=px(10),pady=px(4))
                self.add_input(row,key,width=10).pack(side='right',padx=(px(6),0))
                caption=tk.Frame(row,bg='white');caption.pack(side='left',fill='x',expand=True)
                desc_label=label(caption,f'{key} · {description}',9,anchor='w',justify='left',wraplength=px(180))
                desc_label.pack(fill='x')
                unit_label=label(caption,unit,8,muted=True,anchor='w',justify='left',wraplength=px(180))
                unit_label.pack(fill='x')
                wrap_labels(caption,desc_label,unit_label)
        label(right,'Run settings',12,True).pack(anchor='w',padx=px(12),pady=px(12))
        tasks=self.scroll_panel(right)
        # Display task controls in logical groups, using the registered schema
        # as the single source of defaults, choices and supported settings.
        if self.is_pelagic_control:
            groups = [('Parameter comparison and workers', ('comparison_parameter','comparison_values','depth_workers')),
                      ('Phytoplankton grazing continuation', ('g_P_min','g_P_max','resolution')),
                      ('Equilibrium discovery and continuation', ('discovery_points','max_steps'))]
        elif self.is_loop_analysis:
            groups = [('Depth and solver', ('depth_count','depths','workers','accuracy')),
                      ('Nitrogen inventory', ('x_parameter','x_min','x_max','x_resolution')),
                      ('Plots', ('community',))]
        elif self.is_equilibrium_grid:
            groups = [
                ('Depths and solver workers', ('depth_count','depths','workers','accuracy')),
                ('Water column', ('n_layers','K_z')),
                ('Independent grid axes', ('x_parameter','x_min','x_max','x_resolution','y_parameter','y_min','y_max','y_resolution')),
            ]
        elif self.is_basin_scan:
            groups = [
                ('Depths and control range', ('depth_count','depths','x_parameter','x_min','x_max','x_resolution')),
                ('Basin method and integration', ('basin_sampling_mode','basin_workers','basin_backend','basin_days','basin_cycles','basin_compare_reference')),
                ('Sampling domain and fallback', ('basin_S_max','basin_samples','basin_seed','basin_boundary_budget','basin_boundary_depth')),
                ('Stable-manifold tracing', ('basin_manifold_resolution','basin_manifold_audit')),
            ]
        elif self.is_timeseries:
            groups = [('Time series', ('depth_count','depths','duration','samples',
                                       'initial_M','initial_S','initial_P','initial_D','plot_groups')),
                      ('Water column', ('n_layers','K_z'))]
        else:
            groups = [
                (('Comparison panels and workers' if 'panel_parameter' in spec.parameters else 'Depth and workers'), ('panel_parameter','depth_count','depths','depth_workers')),
                ('Continuation axes', ('x_parameter','x_min','x_max','x_resolution',
                                       'y_parameter','y_min','y_max','y_resolution')),
                ('Equilibrium discovery', ('discovery_points','transects','discovery_refinement')),
                ('Continuation solver', ('max_steps','adaptive_step_factor')),
                ('MSP periodic orbits', ('cycle_strategy','cycle_grid','cycle_budget','cycle_refinement',
                                        'periodic_analysis','periodic_mode','periodic_samples',
                                        'periodic_amplitudes','periodic_period_factors','periodic_nodes',
                                        'periodic_order','periodic_max_steps')),
                ('Region refinement', ('region_samples','refinement_rounds',
                                                      'refinement_searches')),
            ]
        model_keys = set(asdict(Parameters()))
        shown = set()
        for key in ('n_layers','K_z'):
            if key in spec.parameters:
                self.controls[key]=tk.StringVar(value=str(spec.parameters[key]['default']))
                shown.add(key)

        def add_group(title, keys):
            keys = [key for key in keys if key in spec.parameters
                    and key not in model_keys and key not in shown]
            if not keys:
                return
            label(tasks,title,11,True).pack(anchor='w',padx=px(12),pady=(px(12),px(4)))
            for key in keys:
                meta=spec.parameters[key]
                row=tk.Frame(tasks,bg='white');row.pack(fill='x',padx=px(12),pady=px(6))
                caption = (meta.get('description', key) if self.is_timeseries else
                           CONTINUATION_LABELS.get(key, key.replace('_', ' ').capitalize()))
                if self.is_pelagic_control:
                    caption = {'comparison_parameter':'Comparison parameter', 'comparison_values':'Comparison values (comma-separated)', 'depth_workers':'Workers (independent comparisons)', 'g_P_min':'Minimum phytoplankton grazing (1/day)', 'g_P_max':'Maximum phytoplankton grazing (1/day)', 'resolution':'Resolution (step limit)'}.get(key, caption)
                if self.is_basin_scan and key=='x_resolution':caption='Control range intervals (intervals + 1 points)'
                if self.is_equilibrium_grid and key in ('x_resolution','y_resolution'):caption=key[0].upper()+' grid points (including endpoints)'
                if self.is_loop_analysis and key=='x_resolution':caption='Nitrogen samples (including endpoints)'
                if 'panel_parameter' in spec.parameters:
                    caption = {'panel_parameter':'Comparison parameter', 'depth_count':'Number of panels', 'depths':'Comparison values (comma-separated)', 'depth_workers':'Workers'}.get(key, caption)
                caption_label=label(row,caption,9,wraplength=px(250),justify='left',anchor='w')
                caption_label.pack(fill='x')
                wrap_labels(row,caption_label)
                self.add_input(row,key,width=10).pack(fill='x',pady=(px(3),0))
                shown.add(key)

        for title,keys in groups:
            add_group(title,keys)
        if self.is_timeseries:
            from app.scenario_form import edit_scenario
            self.controls['scenario_enabled']=tk.BooleanVar(value=False)
            self.controls['scenario_actions']=tk.StringVar(value='[]')
            card=ttk.LabelFrame(tasks,text='Scenario interventions',padding=8)
            card.pack(fill='x',padx=px(12),pady=px(8))
            scenario_note=tk.StringVar(value='No interventions — standard time integration')
            def configure_scenario():
                try:duration=float(self.controls['duration'].get())
                except ValueError:
                    messagebox.showerror('Invalid duration','Enter a valid simulation duration first.',parent=self);return False
                result=edit_scenario(self,self.controls['scenario_actions'].get(),duration)
                if result is None:return False
                self.controls['scenario_actions'].set(result)
                return True
            def toggle_scenario():
                enabled=self.controls['scenario_enabled']
                if enabled.get():
                    if not configure_scenario():enabled.set(False)
            def refresh_scenario(*_):
                enabled=self.controls['scenario_enabled'].get()
                count=len(json.loads(self.controls['scenario_actions'].get() or '[]'))
                scenario_note.set(f'{count} configured intervention(s)' if enabled else 'No interventions')
                scenario_button.configure(state='normal' if enabled else 'disabled')
            ttk.Checkbutton(card,text='Enable scenario',variable=self.controls['scenario_enabled'],command=toggle_scenario).pack(anchor='w')
            scenario_button=ttk.Button(card,text='Open scenario catalogue',command=configure_scenario,state='disabled')
            for key in ('scenario_enabled','scenario_actions'):
                self.controls[key].trace_add('write',refresh_scenario)
            scenario_button.pack(fill='x',pady=4)
            ttk.Label(card,textvariable=scenario_note,wraplength=px(320)).pack(anchor='w')
        # Automatically expose future task settings declared by continuation_config.
        # Do not add undeclared options: the job validator must accept every field.
        if not self.is_timeseries:
            add_group('Additional settings', spec.parameters)
        help_text=('MS, S, P creates three figures: M and S together, S alone, P alone.\n'
                   'N is available too. Initial biomasses and all plots use mmol N/m².\n'
                   'The same areal initial biomasses apply at every depth.\n'
                   'The water column is well mixed.\n'
                   '1 / 2 / 4 depths use one / two / 2×2 panels per figure.\n'
                   'Plots are saved as PNG and vector PDF.' if self.is_timeseries else
                   '1 depth → one panel · 2 → side by side · 4 → 2×2\n'
              'γ and β are discrete; not continuation axes.\n'
              'Output: PNG and PDF.')
        if 'panel_parameter' in spec.parameters:
            help_text = 'Choose a comparison parameter and enter one value per panel. All panels use the same axis ranges.'
        if self.is_basin_scan:
            help_text = ('1 / 2 / 4 depths use one / two / 2×2 panels. Each control value is independently evaluated. '
                         'Hybrid tries the stable manifold before adaptive fallback. '
                         'Only aggregate figures are generated. A common S ceiling is used throughout.')
        if self.is_equilibrium_grid:
            help_text = ('Independent equilibrium solves at every grid location. X points × Y points × depths. '
                         'Workers operate across grid points, including at a single depth. '
                         'No native continuation, periodic analysis or interpolation. PNG, PDF and CSV output.')
        if self.is_loop_analysis:
            help_text = ('Independent reduced equilibrium solves, analytical six-loop LEEA. No continuation or cycles. '
                         'All equilibria and complex mode influences in CSV; leading real influence in the combined figure. '
                         'One three-panel figure per community and stability, plus a biomass overview per depth. PNG and PDF. Mixed only: tau_D must be zero.')
        if self.is_pelagic_control:
            help_text = ('Select None for one baseline run, or enter any number of distinct comparison values. Each case uses the same grazing range. Workers run independent cases; one case uses one worker. Output: individual and shared invasion figures, PNG/PDF and CSV.')
        if self.dimensions == 2 and 'depth_workers' in self.controls:
            help_text += ('\nWorkers share depth panels, event curves and cycle starts. '
                          'Step factor 1: original step limit.')
        help_row=tk.Frame(tasks,bg='white');help_row.pack(fill='x',padx=px(12),pady=px(12))
        help_label=label(help_row,help_text,9,muted=True,justify='left',anchor='w',wraplength=px(250))
        help_label.pack(fill='x')
        wrap_labels(help_row,help_label)
        for key in ('x_parameter','y_parameter'):
            if key in self.controls:self.controls[key].trace_add('write',self.update_disabled)
        if 'panel_parameter' in self.controls:
            self.controls['panel_parameter'].trace_add('write',self.panel_changed)
        if self.is_pelagic_control:
            self.controls['comparison_parameter'].trace_add('write',self.pelagic_comparison_changed)
            self.controls['tau_D'].set('0')
            self.update_disabled()
        else:
            self.controls['depth_count'].trace_add('write',self.depth_layout)
        self.update_disabled()
        from app.core.worker_tuning import bind_defaults
        bind_defaults(spec.form,self.controls,spec.parameters)
        from app.settings_pages import bind_axis_defaults
        bind_axis_defaults(self.controls)
        if seed_id:self.seed.set(seed_id);self.load_seed()
        bind_creation_estimate(
            self,
            app.repo,
            spec,
            lambda: continuation_values(self),
            (
                (draft_button, 'Create draft'),
                (queue_button, 'Create & queue'),
            ),
        )

    def scroll_panel(self,parent):
        return scroll_panel(parent)

    def add_input(self,parent,key,width):
        meta=self.spec.parameters[key]
        var=tk.StringVar(value=str(meta['default']));self.controls[key]=var
        options=meta.get('options')
        if key in ('gamma','beta'):
            self.widgets[key]=grazing_choice(parent,key,var,self.controls)
            return self.widgets[key]
        widget=(ttk.Combobox(parent,textvariable=var,values=options,state='readonly',width=width)
                if options else ttk.Entry(parent,textvariable=var,width=width))
        self.widgets[key]=widget
        return widget

    def pelagic_comparison_changed(self,*_):
        key=self.controls['comparison_parameter'].get()
        if key in self.controls and key not in ('g_P','tau_D'):
            self.controls['comparison_values'].set(self.controls[key].get())
        else:
            self.controls['comparison_values'].set('')
        self.update_disabled()

    def update_disabled(self,*_):
        if self.is_pelagic_control:
            key=self.controls['comparison_parameter'].get()
            for name in asdict(Parameters()):
                self.widgets[name].configure(state='disabled' if name in ('g_P','tau_D',key) else 'readonly' if name in ('gamma','beta') else 'normal')
            self.widgets['comparison_values'].configure(state='disabled' if key.lower() in ('','none') else 'normal')
            return
        selected={self.controls[k].get() for k in ('x_parameter','y_parameter') if k in self.controls}
        for key in asdict(Parameters()):
            self.widgets[key].configure(state='disabled' if key in selected or key==(self.controls['panel_parameter'].get() if 'panel_parameter' in self.controls else 'H') else
                                        'readonly' if key in ('gamma','beta') else 'normal')

    def panel_changed(self,*_):
        panel = self.controls['panel_parameter'].get()
        self.controls['depths'].set(self.controls[panel].get())
        self.depth_layout()
        self.update_disabled()

    def depth_layout(self,*_):
        count=int(self.controls['depth_count'].get())
        old=[x.strip() for x in self.controls['depths'].get().split(',') if x.strip()]
        candidates=old+ [str(n) for n in (2,4,6,8,10,12) if str(n) not in old]
        if 'panel_parameter' in self.controls and self.controls['panel_parameter'].get() != 'H':
            candidates = old + [''] * count
        self.controls['depths'].set(', '.join(candidates[:count]))

    def reset(self):
        from model.user_defaults import default_values
        for key,value in default_values().items():self.controls[key].set(str(value))
        if self.is_pelagic_control:self.controls['tau_D'].set('0')
        self.seed.set('');self.note.set('Model defaults restored; task settings retained.')

    def load_seed(self):
        record=self.app.repo.get_seed(self.seed.get().strip())
        if record is None:
            messagebox.showerror('Seed not found','Choose a saved Seed-ID.',parent=self);return False
        if True:  # Mixed-only seed compatibility check
            try:
                if float(json.loads(record['values_json']).get('n_layers',1))!=1:
                    messagebox.showerror('Mixed model only','This seed uses multiple layers. Choose a mixed-model seed.',parent=self);return False
            except (ValueError,TypeError,AttributeError):
                messagebox.showerror('Invalid seed','Unable to read the water-column settings.',parent=self);return False
        try:values,_,_=seed_parameters(record)
        except (ValueError,KeyError,TypeError) as exc:
            messagebox.showerror('Cannot load seed',str(exc),parent=self);return False
        for key,value in values.items():
            if key in ('gamma','beta') and isinstance(value,(int,float)) and value in (0,1,2):value=int(value)
            self.controls[key].set(str(value))
        if self.is_pelagic_control:
            self.controls['tau_D'].set('0')
            settings=self.app.repo.seed_run_settings(record,self.spec.id)
            for key in ('comparison_parameter','comparison_values','g_P_min','g_P_max','resolution','discovery_points','max_steps','depth_workers'):
                if key in settings:
                    value=settings[key]
                    if key=='comparison_parameter' and str(value).lower()=='none':value='None'
                    self.controls[key].set(self.app._string_value(value))
            self.update_disabled()
            self.note.set('Loaded seed. Pelagic Control uses instantaneous recycling (tau_D = 0).')
            return True
        # A saved depth is a useful starting scenario; the user can then add panels.
        if 'panel_parameter' in self.controls:self.controls['panel_parameter'].set('H')
        self.controls['depth_count'].set('1')
        self.controls['depths'].set(str(values['H']))
        settings=self.app.repo.seed_run_settings(record,self.spec.id)
        for key in self.controls:
            if key in settings and key not in values and key != 'depths':
                self.controls[key].set(self.app._string_value(settings[key]))
        if 'depths' in settings:
            self.controls['depths'].set(settings['depths'])
        name=record.get('seed_name') or record['seed_id']
        self.note.set(f'Loaded {name} with its run settings.' if settings else f'Loaded model parameters from {name}.')
        return True

    def browse(self):
        from app.ui import SeedBrowser,px
        picker=tk.Toplevel(self);picker.title('Select parameter seed');picker.transient(self.app)
        picker.geometry(f'{min(px(1020),self.winfo_screenwidth()-50)}x{min(px(710),self.winfo_screenheight()-90)}')
        self.app._set_child_icon(picker)
        def picked(record):
            self.seed.set(record['seed_id'])
            if self.load_seed():picker.destroy()
        SeedBrowser(picker,self.app.repo,picked).pack(fill='both',expand=True,padx=15,pady=15)
        picker.grab_set()

    def save(self,queue):
        from app.core.discovery import validate
        from app.core.worker import start_worker
        try:
            values={k:v.get() for k,v in self.controls.items()}
            # Disabled entries are placeholders, never independent inputs.
            for prefix in ('x','y')[:self.dimensions]:
                values[values[prefix+'_parameter']]=(float(values[prefix+'_min'])+float(values[prefix+'_max']))/2
            if self.is_pelagic_control:
                values['g_P']=(float(values['g_P_min'])+float(values['g_P_max']))/2
            else:
                values[values.get('panel_parameter','H')]=float(values['depths'].split(',')[0])
            values=validate(self.spec,values)
            if self.is_pelagic_control:
                from model.pelagic_control_config import parse_job as parse_pelagic
                parse_pelagic(values)
            elif self.is_timeseries:
                from model.timeseries_config import parse_job as parse_timeseries
                parse_timeseries(values)
            elif self.is_basin_scan:
                from model.basin_scan_config import parse_scan
                parse_scan(values)
            elif self.is_equilibrium_grid:
                from model.equilibrium_grid_config import parse_grid
                parse_grid(values)
            elif self.is_loop_analysis:
                from model.loop_analysis_config import parse
                parse(values)
            else:parse_job(values,self.dimensions)
            job=self.app.repo.create_job(self.name.get(),self.spec,values,seed_id=self.seed.get().strip())
            if queue:self.app.repo.enqueue([job['id']]);start_worker()
            self.app.navigate('Job queue')
        except (ValueError,TypeError,OSError) as exc:
            messagebox.showerror('Cannot create analysis',str(exc),parent=self)
