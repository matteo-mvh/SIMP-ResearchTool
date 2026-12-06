"""Sensitivity-style parameter ranges plus selected seagrass experiments."""
import json
import tkinter as tk
from tkinter import ttk,messagebox
from app.sensitivity_form import SensitivityForm,INSPECTION_GROUPS
from app.analysis_layout import equal_panels
from model.seagrass_config import ENV,INTER,FORMULATIONS,CONTEXT_RANGES,bounds,parse,context_grid,FIXED_BACKGROUND,BACKGROUND_PERCENT,relative_range,default_background_percent
from model.user_defaults import default_values

class SeagrassForm(SensitivityForm):
    def __init__(self,parent,app,spec,seed_id=None):
        from app.ui import C,label,button,px
        tk.Frame.__init__(self,parent,bg=C['bg']);self.app,self.spec,self.seed_id=app,spec,seed_id
        self.rows={};self.settings={};self.axes={};self.forms={};self.name=tk.StringVar()
        bottom=tk.Frame(self,bg='white');bottom.pack(side='bottom',fill='x',pady=8)
        label(bottom,'Run name (required)',10,True).pack(side='left',padx=6);ttk.Entry(bottom,textvariable=self.name).pack(side='left',fill='x',expand=True)
        button(bottom,'Create draft',lambda:self.save(False)).pack(side='left',padx=6);button(bottom,'Create & queue',lambda:self.save(True),primary=True).pack(side='left')
        left,right=equal_panels(self,background='white',divider=C['line'],gap=px(7))
        label(left,'Baseline parameters and uncertainty',12,True).pack(anchor='w',padx=px(10),pady=px(8));button(left,'Reset baselines and variation',self.reset).pack(anchor='w',padx=px(10),pady=px(5))
        label(left,'Set a baseline and relative variation for each biological parameter. Example: 0.1 ±20% gives 0.08–0.12. Environment and structural switches stay fixed; zero baselines require 0% or a positive baseline.',9,muted=True,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10))
        global_row=tk.Frame(left,bg='white');global_row.pack(fill='x',padx=px(10),pady=px(5))
        self.global_percent=tk.StringVar(value=str(BACKGROUND_PERCENT))
        label(global_row,'Variation ±%',9).pack(side='left');ttk.Entry(global_row,textvariable=self.global_percent,width=6).pack(side='left',padx=3)
        button(global_row,'Apply to included',self.apply_percent).pack(side='left',padx=3)
        fields=self.scroll_panel(left);defaults={**default_values(),'K_z':spec.parameters['K_z']['default']}
        for group,items in INSPECTION_GROUPS:
            label(fields,group,11,True).pack(anchor='w',padx=px(10),pady=px(8))
            for k,description,unit in items:
                row=tk.Frame(fields,bg='white');row.pack(fill='x',padx=px(10),pady=px(4))
                caption=label(row,f'{k} · {description} ({unit})',9,justify='left',anchor='w');caption.pack(fill='x');row.bind('<Configure>',lambda e,w=caption:w.configure(wraplength=max(1,e.width)))
                pct=default_background_percent(k,defaults[k],spec.id)
                enabled=tk.BooleanVar(value=pct>0);fixed=tk.StringVar(value=str(defaults[k]));low=tk.StringVar(value=str(pct));high=tk.StringVar()
                controls=tk.Frame(row,bg='white');controls.pack(fill='x');toggle=button(controls,'',lambda key=k:self.toggle(key),width=7);toggle.pack(side='right');inputs=tk.Frame(controls,bg='white');inputs.pack(side='left',fill='x',expand=True)
                self.rows[k]=(enabled,fixed,low,high,inputs,toggle);self.render(k)
        label(right,'Selected experiments',12,True).pack(anchor='w',padx=px(10),pady=px(8));tasks=self.scroll_panel(right)
        initial=json.loads(spec.parameters['focal_axes']['default']);interaction=spec.id=='seagrass_interactions';keys=('g_M','m_SM') if interaction else ENV
        label(tasks,'1. Interaction map ranges' if interaction else '1. Find the critical value of',10,True).pack(anchor='w',padx=px(10),pady=px(4))
        label(tasks,'Both interactions are varied simultaneously. The same map grid is reused for the maximum-interference grazing curves.' if interaction else 'Check the parameters whose invasion and persistence thresholds you want. Each is swept separately from minimum to maximum; the others retain their fixed or background values.',9,muted=True,wraplength=px(340),justify='left').pack(fill='x',padx=px(10))
        for k in keys:
            lo,hi=initial.get(k,bounds(k));enabled=tk.BooleanVar(value=k in initial);low=tk.StringVar(value=str(lo));high=tk.StringVar(value=str(hi));self.axes[k]=(enabled,low,high)
            row=tk.Frame(tasks,bg='white');row.pack(fill='x',padx=px(10),pady=px(3));row.columnconfigure(0,minsize=px(75));row.columnconfigure(1,weight=1,uniform='focal');row.columnconfigure(2,weight=1,uniform='focal')
            label(row,'Minimum',8,muted=True).grid(row=0,column=1,sticky='w',padx=2);label(row,'Maximum',8,muted=True).grid(row=0,column=2,sticky='w',padx=2)
            if interaction:label(row,k,9).grid(row=1,column=0,sticky='w')
            else:ttk.Checkbutton(row,text=k,variable=enabled).grid(row=1,column=0,sticky='w')
            ttk.Entry(row,textvariable=low,width=9).grid(row=1,column=1,sticky='ew',padx=2);ttk.Entry(row,textvariable=high,width=9).grid(row=1,column=2,sticky='ew',padx=2)
        label(tasks,'2. Compare interaction maps across' if interaction else '2. See how the critical value changes with',10,True).pack(anchor='w',padx=px(10),pady=(px(12),px(4)))
        label(tasks,'One interaction map per comparison value. None = one map at the baseline conditions.' if interaction else 'Choose a second parameter and repeat each threshold sweep at fixed values. None = one threshold distribution. If the same parameter is selected in section 1, its own sweep is performed once without conditioning.',9,muted=True,wraplength=px(340),justify='left').pack(fill='x',padx=px(10))
        self.settings['context_axis']=tk.StringVar(value=str(spec.parameters['context_axis']['default']))
        self.context_fields=[tk.StringVar() for _ in range(3)]
        self.context_preview=tk.StringVar()
        ttk.Combobox(tasks,textvariable=self.settings['context_axis'],values=spec.parameters['context_axis']['options'],state='readonly').pack(fill='x',padx=px(10),pady=px(5))
        context_row=tk.Frame(tasks,bg='white');context_row.pack(fill='x',padx=px(10),pady=px(3))
        self.context_entries=[]
        for i,(caption,var) in enumerate(zip(('Minimum','Maximum','Step (delta)'),self.context_fields)):
            context_row.columnconfigure(i,weight=1,uniform='context')
            label(context_row,caption,9,muted=True).grid(row=0,column=i,sticky='w',padx=2)
            entry=ttk.Entry(context_row,textvariable=var,width=7);entry.grid(row=1,column=i,sticky='ew',padx=2);self.context_entries.append(entry)
            var.trace_add('write',lambda *_:self.preview_context())
        preview=label(tasks,'',9,muted=True,wraplength=px(340),justify='left');preview.configure(textvariable=self.context_preview);preview.pack(fill='x',padx=px(10),pady=px(3))
        self.settings['context_axis'].trace_add('write',lambda *_:self.reset_context())
        self.reset_context()
        label(tasks,'3. Background ensemble and solver settings',10,True).pack(anchor='w',padx=px(10),pady=px(8))
        keys=['n_layers','sample_count','random_seed','workers','accuracy','threshold_method','pilot_points','scan_points','refine_steps','min_seagrass','probability_curves']
        if interaction:keys=['n_layers','sample_count','random_seed','workers','accuracy','threshold_method','pilot_points','refine_steps','min_seagrass','map_points','map_slices']
        for k in keys:
            meta=spec.parameters[k];var=tk.StringVar(value=str(meta['default']));self.settings[k]=var
            description={'sample_count':'Number of matched background parameter sets','scan_points':'Plot points per profile (full-scan fallback resolution)','refine_steps':'Threshold refinement steps'}.get(k,meta['description'])
            label(tasks,description,9,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10),pady=(px(7),px(2)))
            options=meta.get('options', ['True','False'] if meta['type']=='boolean' else None)
            if k=='accuracy':
                from model import shared_eqn
                options=[x for x in options if x!='Certified' or hasattr(shared_eqn,'EquilibriumSearchResult')]
            widget=ttk.Combobox(tasks,textvariable=var,values=options,state='readonly') if options else ttk.Entry(tasks,textvariable=var);widget.pack(fill='x',padx=px(10))
        if spec.id=='seagrass_grazing':
            label(tasks,'Include / exclude grazing formulations',10,True).pack(anchor='w',padx=px(10),pady=px(8))
            for name in FORMULATIONS:
                var=tk.BooleanVar(value=True);self.forms[name]=var;ttk.Checkbutton(tasks,text=name,variable=var).pack(anchor='w',padx=px(10),pady=2)
            label(tasks,'Formulation switches override sampled alpha_G, gamma and beta. Grazing rates match at their reference biomass.',9,muted=True,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10))
        self.estimate=tk.StringVar(value='');estimate_label=label(tasks,'',9,muted=True,wraplength=px(300),justify='left');estimate_label.configure(textvariable=self.estimate);estimate_label.pack(anchor='w',padx=px(10),pady=px(10))
        button(tasks,'Check run size',self.check_size).pack(anchor='w',padx=px(10),pady=px(5))
        label(tasks,'Figures: one three-panel map per comparison value, a combined bistability map, and grazing curves at maximum m_SM. Event guided uses sparse pilots and validated events; Full scan checks every grid point. Equilibria only.' if interaction else 'All figures pair invasion and persistence. Thresholds show conditional median and 10–90% range; unresolved and censored cases are exported separately. Event guided reconstructs unsolved plot points from sparse threshold profiles; narrow or disconnected branches may be missed. Full scan is available for comparison. Equilibria only, no periodic attractor or restoration-basin search.',9,muted=True,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10),pady=px(8))
        if seed_id:
            seed=app.repo.get_seed(seed_id);data={**app.repo.seed_run_settings(seed,spec.id),**json.loads(seed['values_json'])}
            rr=json.loads(data.get('ranges',spec.parameters['ranges']['default']));aa=json.loads(data.get('focal_axes',spec.parameters['focal_axes']['default']));ff=json.loads(data.get('formulations',spec.parameters['formulations']['default']))
            for k,var in self.settings.items():
                if k in data:var.set({'Standard':'Fast','High':'Thorough'}.get(data[k],data[k]) if k=='accuracy' else data[k])
            self.load_context(data.get('context_values',spec.parameters['context_values']['default']))
            for k,(enabled,fixed,low,high,_,_) in self.rows.items():
                if k in data:fixed.set(data[k])
                eligible=k not in FIXED_BACKGROUND and not (self.spec.id=='seagrass_grazing' and k=='alpha_G')
                enabled.set(k in rr and eligible);low.set('0')
                if enabled.get():
                    lo,hi=map(float,rr[k]);mid=(lo+hi)/2
                    if mid>0:
                        # Re-express a legacy absolute range without changing its endpoints.
                        fixed.set(repr(mid));low.set(repr(100*(hi-lo)/(2*mid)))
                    else:enabled.set(False)
                self.render(k)
            for k,(enabled,lo,hi) in self.axes.items():
                enabled.set(interaction or k in aa)
                if k in aa:lo.set(aa[k][0]);hi.set(aa[k][1])
            for k,var in self.forms.items():var.set(k in ff)
            if rr:messagebox.showinfo('Loaded background uncertainty','Legacy absolute ranges are displayed as midpoint ± percentage. Environmental ranges and structural switches are now fixed. Review the baselines before creating a new run.',parent=self)
    # SIMP: explicit threshold and comparison controls
    def toggle(self,key):
        if key in FIXED_BACKGROUND:return
        enabled,base,pct,_,_,_=self.rows[key]
        if enabled.get():enabled.set(False);pct.set('0')
        else:enabled.set(True);pct.set(self.global_percent.get())
        self.render(key)

    def render(self,key):
        from app.ui import label,px
        from app.grazing_choice import grazing_choice
        enabled,base,pct,_,frame,toggle=self.rows[key]
        for w in frame.winfo_children():w.destroy()
        fixed=key in FIXED_BACKGROUND or (self.spec.id=='seagrass_grazing' and key=='alpha_G')
        if fixed:enabled.set(False);pct.set('0')
        frame.columnconfigure(0,weight=1);frame.columnconfigure(1,weight=1)
        label(frame,'Baseline',8,muted=True).grid(row=0,column=0,sticky='w')
        (grazing_choice(frame,key,base) if key in ('gamma','beta') else ttk.Entry(frame,textvariable=base,width=8)).grid(row=1,column=0,sticky='ew',padx=(0,px(4)))
        label(frame,'± variation (%)',8,muted=True).grid(row=0,column=1,sticky='w')
        entry=ttk.Entry(frame,textvariable=pct,width=7);entry.grid(row=1,column=1,sticky='ew')
        if fixed or not enabled.get():entry.configure(state='disabled')
        toggle.configure(text='Fixed' if fixed else 'Exclude' if enabled.get() else 'Include',state='disabled' if fixed else 'normal')

    def apply_percent(self):
        try:
            p=float(self.global_percent.get())
            if not 0<=p<float('inf'):raise ValueError('Choose a finite, nonnegative percentage.')
            for k,(enabled,base,pct,_,_,_) in self.rows.items():
                if enabled.get() and k not in FIXED_BACKGROUND:relative_range(k,base.get(),p)
            for k,(enabled,base,pct,_,_,_) in self.rows.items():
                if enabled.get() and k not in FIXED_BACKGROUND:pct.set(str(p))
        except ValueError as exc:messagebox.showerror('Invalid background variation',str(exc),parent=self)

    def reset_context(self):
        key=self.settings['context_axis'].get()
        state='disabled' if key=='None' else 'normal'
        for entry in self.context_entries:entry.configure(state=state)
        for var,value in zip(self.context_fields,CONTEXT_RANGES.get(key,('','',''))):var.set(value)
        self.preview_context()

    def preview_context(self):
        if self.settings['context_axis'].get()=='None':
            self.context_preview.set('No additional comparison.');return
        try:
            values=context_grid(*(v.get() for v in self.context_fields))
            shown=[f'{v:.12g}' for v in values]
            if len(shown)>8:shown=shown[:4]+['…']+shown[-2:]
            self.context_preview.set(f'{len(values)} fixed comparison values: '+', '.join(shown))
        except ValueError as exc:self.context_preview.set(str(exc))

    def load_context(self,raw):
        """Restore legacy regular grids; do not silently alter irregular grids."""
        if self.settings['context_axis'].get()=='None':return
        from decimal import Decimal, InvalidOperation
        try:
            values=sorted(Decimal(x.strip()) for x in str(raw).split(',') if x.strip())
            if not values:return
            lo,hi=values[0],values[-1]
            step=(values[1]-lo) if len(values)>1 else Decimal(1)
            # Older CSV-like values may have insignificant float artifacts.
            regular=step>0 and all(abs(float(values[i]-lo-i*step))<=1e-10*max(1e-12,abs(float(step))) for i in range(len(values)))
            for var,value in zip(self.context_fields,(str(lo),str(hi),str(step) if regular else '')):var.set(value)
            if not regular:self.context_preview.set('Legacy comparison values are irregular. Enter a new step to define a regular grid.')
        except (InvalidOperation,ValueError,IndexError):
            self.context_fields[2].set('');self.context_preview.set('Legacy comparison grid could not be restored. Enter a new step.')

    def reset(self):
        defaults={**default_values(),'K_z':self.spec.parameters['K_z']['default']};self.global_percent.set(str(BACKGROUND_PERCENT))
        for k,(enabled,fixed,low,high,_,_) in self.rows.items():
            pct=default_background_percent(k,defaults[k],self.spec.id)
            fixed.set(defaults[k]);enabled.set(pct>0);low.set(str(pct));self.render(k)
    def values(self):
        from app.core.discovery import validate
        values={k:v.get() for k,v in self.settings.items()};ranges={}
        values['context_values']='' if values['context_axis']=='None' else ', '.join(str(x) for x in context_grid(*(v.get() for v in self.context_fields)))
        for k,(enabled,fixed,lo,hi,_,_) in self.rows.items():
            values[k]=fixed.get()
            if enabled.get() and k not in FIXED_BACKGROUND:
                r=relative_range(k,fixed.get(),lo.get())
                if r is not None:ranges[k]=r
        values.update(ranges=json.dumps(ranges),focal_axes=json.dumps({k:[float(lo.get()),float(hi.get())] for k,(enabled,lo,hi) in self.axes.items() if enabled.get()}))
        if self.spec.id=='seagrass_interactions':values.update(robustness_map=True,probability_curves=False,map_x='g_M',map_y='m_SM')
        if self.forms:values['formulations']=json.dumps([k for k,var in self.forms.items() if var.get()])
        return validate(self.spec,values)
    def check_size(self):
        try:
            _,_,v,_,_,_,total=parse(self.spec.id,self.values());self.estimate.set(f"{v['estimated_profiles']:,} threshold profiles ({v['estimated_curve_profiles']:,} curves + {v['estimated_map_profiles']:,} map slices)\n{total:,} initial full solves + event validation/fallback\n{v['estimated_full_grid']:,} full-grid plot points")
        except (ValueError,TypeError) as e:self.estimate.set(str(e))
    def save(self,queue):
        from app.core.worker import start_worker
        try:
            values=self.values();parse(self.spec.id,values)
            job=self.app.repo.create_job(self.name.get(),self.spec,values,seed_id=self.seed_id)
            if queue:self.app.repo.enqueue([job['id']]);start_worker()
            self.app.navigate('Job queue')
        except (ValueError,TypeError,OSError) as exc:messagebox.showerror('Cannot create seagrass analysis',str(exc),parent=self)
