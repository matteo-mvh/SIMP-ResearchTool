"""Range/fixed-value editor for sensitivity jobs."""
import json
from app.grazing_choice import grazing_choice
import tkinter as tk
from tkinter import ttk,messagebox
from dataclasses import asdict
from model.shared_eqn import Parameters
from model.parameter_metadata import GROUPS
from model.sensitivity_config import default_ranges,parse_job,suggested_range

INSPECTION_GROUPS=GROUPS+(('Water column', (('K_z','Vertical diffusivity (logarithmic sampling)','m²/s'),)),)
from app.continuation_form import ContinuationForm
from app.analysis_layout import equal_panels
from app.core.job_eta import (bind_creation_estimate, sensitivity_values,)


class SensitivityForm(tk.Frame):
    scroll_panel=ContinuationForm.scroll_panel

    def __init__(self,parent,app,spec,seed_id=None):
        from app.ui import C,label,button,px
        super().__init__(parent,bg=C['bg'])
        self.app,self.spec=app,spec
        self.rows={};self.settings={};self.name=tk.StringVar()
        self.seed_id=seed_id
        bottom=tk.Frame(self,bg='white');bottom.pack(side='bottom',fill='x',pady=8)
        label(bottom,'Run name (required)',10,True).pack(side='left',padx=6)
        ttk.Entry(bottom,textvariable=self.name).pack(side='left',fill='x',expand=True)
        draft_button = button(bottom,'Create draft',lambda:self.save(False))
        draft_button.pack(side='left',padx=6)
        queue_button = button(bottom,'Create & queue',lambda:self.save(True),primary=True)
        queue_button.pack(side='left')
        left,right=equal_panels(self,background='white',divider=C['line'],gap=px(7))
        label(left,'Model parameters',12,True).pack(anchor='w',padx=px(10),pady=(px(10),0))
        button(left,'Reset model defaults and ranges',self.reset).pack(anchor='w',padx=px(10),pady=px(8))
        fields=self.scroll_panel(left)
        from model.user_defaults import default_values
        defaults={**default_values(),'K_z':spec.parameters['K_z']['default']};ranges=default_ranges()
        for group,items in INSPECTION_GROUPS:
            label(fields,group,11,True).pack(anchor='w',padx=px(10),pady=(px(12),px(4)))
            for key,description,unit in items:
                row=tk.Frame(fields,bg='white');row.pack(fill='x',padx=px(10),pady=px(5))
                # Give the parameter name and units the full row width so that
                # long descriptions never compete with the range inputs.
                caption=label(row,f'{key} · {description}',9,justify='left',anchor='w')
                caption.pack(fill='x')
                units=label(row,unit,8,muted=True,justify='left',anchor='w')
                units.pack(fill='x')
                def wrap_caption(event,widgets=(caption,units)):
                    for widget in widgets:
                        widget.configure(wraplength=max(1,event.width))
                row.bind('<Configure>',wrap_caption)
                included=tk.BooleanVar(value=key in ranges)
                fixed=tk.StringVar(value=str(defaults[key]))
                lo,hi=ranges.get(key,suggested_range(key))
                low,high=tk.StringVar(value=str(lo)),tk.StringVar(value=str(hi))
                controls=tk.Frame(row,bg='white');controls.pack(fill='x',pady=(px(3),px(2)))
                toggle=button(controls,'',lambda k=key:self.toggle(k),width=7)
                toggle.pack(side='right',anchor='s',padx=(px(6),0))
                inputs=tk.Frame(controls,bg='white');inputs.pack(side='left',fill='x',expand=True)
                self.rows[key]=(included,fixed,low,high,inputs,toggle)
                self.render(key)
                tk.Frame(row,bg=C['line'],height=px(1)).pack(fill='x',pady=(px(5),0))
        label(right,'Run settings',12,True).pack(anchor='w',padx=px(12),pady=px(12))
        # Independently scroll settings at small window heights or high DPI.
        tasks=self.scroll_panel(right)
        for key in ('n_layers','sample_count','random_seed','workers','accuracy'):
            meta=spec.parameters[key];var=tk.StringVar(value=str(meta['default']));self.settings[key]=var
            label(tasks,meta['description'],10).pack(anchor='w',padx=px(12),pady=(px(10),px(3)))
            widget=ttk.Combobox(tasks,textvariable=var,values=meta['options'],state='readonly') if 'options' in meta else ttk.Entry(tasks,textvariable=var)
            widget.pack(fill='x',padx=px(12))
        help_label=label(tasks,'Uniform LHS for continuous parameters; K_z is logarithmic when included (layers > 1). gamma and beta are jointly sampled over the three supported response types.\nStarting ranges follow thesis Table 3.4 and environmental controls. H and I_0 are fixed initially; H has an editable thesis range. alpha_G and P_ref are fixed unless enabled.\n\nBistability means at least two strictly stable equilibria. ΔS is the largest seagrass difference between them (mmol N/m²).\n\nFast / Thorough / Certified: nested scalar search without DON; reduced surface search and profile fallback with DON. Certified adds interval coverage checks and may remain unresolved.\n\nRun configuration becomes a seed immediately; generated samples are indexed at completion. Figures: PNG + PDF. No stable root is unresolved; Certified also flags incomplete coverage. Orbits are not searched.',9,muted=True,wraplength=px(300),justify='left',anchor='w')
        help_label.pack(fill='x',padx=px(12),pady=px(15))
        tasks.bind('<Configure>',lambda e:help_label.configure(wraplength=max(1,e.width-px(24))),add='+')
        from app.core.worker_tuning import bind_defaults
        bind_defaults(spec.form,self.settings,spec.parameters)
        if seed_id:
            seed=app.repo.get_seed(seed_id)
            values={**app.repo.seed_run_settings(seed,spec.id), **json.loads(seed['values_json'])}
            ranges=json.loads(values.get('ranges',spec.parameters['ranges']['default']))
            for key,var in self.settings.items():
                if key in values:var.set(values[key])
            for key,(enabled,fixed,low,high,_,_) in self.rows.items():
                if key in values:fixed.set(values[key])
                enabled.set(key in ranges)
                if key in ranges:
                    low.set(ranges[key][0])
                    high.set(ranges[key][1])
                self.render(key)
        bind_creation_estimate(
            self,
            app.repo,
            spec,
            lambda: sensitivity_values(self),
            (
                (draft_button, 'Create draft'),
                (queue_button, 'Create & queue'),
            ),
        )

    def toggle(self,key):
        self.rows[key][0].set(not self.rows[key][0].get());self.render(key)

    def render(self,key):
        enabled,fixed,low,high,frame,button=self.rows[key]
        for w in frame.winfo_children():w.destroy()
        from app.ui import label,px
        # Flexible fields use all available space, with an explicit range/fixed
        # caption. Toggling changes only the displayed inputs, not their values.
        for col in (0,1):frame.columnconfigure(col,weight=0,uniform='')
        entries=(('Min',low),('Max',high)) if enabled.get() else (('Fixed value',fixed),)
        for i,(caption,var) in enumerate(entries):
            frame.columnconfigure(i,weight=1,uniform='sensitivity_inputs')
            label(frame,caption,8,muted=True,anchor='w').grid(row=0,column=i,sticky='ew',padx=(0,px(4)))
            (grazing_choice(frame,key,var) if key in ("gamma","beta") else ttk.Entry(frame,textvariable=var,width=6)).grid(row=1,column=i,sticky='ew',padx=(0,px(4)))
        button.configure(text='Exclude' if enabled.get() else 'Include')

    def reset(self):
        from model.user_defaults import default_values
        defaults={**default_values(),'K_z':self.spec.parameters['K_z']['default']};ranges=default_ranges()
        self.settings['n_layers'].set(str(self.spec.parameters['n_layers']['default']))
        for k,(enabled,fixed,low,high,_,_) in self.rows.items():
            fixed.set(str(defaults[k]));enabled.set(k in ranges)
            a,b=ranges.get(k,suggested_range(k));low.set(str(a));high.set(str(b));self.render(k)

    def save(self,queue):
        from app.core.discovery import validate
        from app.core.worker import start_worker
        try:
            values={k:v.get() for k,v in self.settings.items()};ranges={}
            for k,(enabled,fixed,low,high,_,_) in self.rows.items():
                values[k]=fixed.get()
                if enabled.get():ranges[k]=[float(low.get()),float(high.get())]
            values['ranges']=json.dumps(ranges)
            values=validate(self.spec,values);parse_job(values)
            job=self.app.repo.create_job(self.name.get(),self.spec,values,seed_id=self.seed_id)
            if queue:self.app.repo.enqueue([job['id']]);start_worker()
            self.app.navigate('Job queue')
        except (ValueError,TypeError,OSError) as exc:messagebox.showerror('Cannot create sensitivity run',str(exc),parent=self)
