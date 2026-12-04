"""Sensitivity-style parameter ranges plus selected seagrass experiments."""
import json
import tkinter as tk
from tkinter import ttk,messagebox
from app.sensitivity_form import SensitivityForm,INSPECTION_GROUPS
from app.analysis_layout import equal_panels
from model.seagrass_config import ENV,INTER,FORMULATIONS,bounds,parse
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
        label(left,'Background model parameters',12,True).pack(anchor='w',padx=px(10),pady=px(8));button(left,'Reset model defaults and ranges',self.reset).pack(anchor='w',padx=px(10),pady=px(5))
        label(left,'Include = LHS range; exclude = fixed value. Selected focal and conditioning parameters override their sampled value only for that experiment.',9,muted=True,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10))
        fields=self.scroll_panel(left);defaults={**default_values(),'K_z':spec.parameters['K_z']['default']};ranges=json.loads(spec.parameters['ranges']['default'])
        for group,items in INSPECTION_GROUPS:
            label(fields,group,11,True).pack(anchor='w',padx=px(10),pady=px(8))
            for k,description,unit in items:
                row=tk.Frame(fields,bg='white');row.pack(fill='x',padx=px(10),pady=px(4))
                caption=label(row,f'{k} · {description} ({unit})',9,justify='left',anchor='w');caption.pack(fill='x');row.bind('<Configure>',lambda e,w=caption:w.configure(wraplength=max(1,e.width)))
                lo,hi=ranges.get(k,bounds(k));enabled=tk.BooleanVar(value=k in ranges);fixed=tk.StringVar(value=str(defaults[k]));low=tk.StringVar(value=str(lo));high=tk.StringVar(value=str(hi))
                controls=tk.Frame(row,bg='white');controls.pack(fill='x');toggle=button(controls,'',lambda key=k:self.toggle(key),width=7);toggle.pack(side='right');inputs=tk.Frame(controls,bg='white');inputs.pack(side='left',fill='x',expand=True)
                self.rows[k]=(enabled,fixed,low,high,inputs,toggle);self.render(k)
        label(right,'Selected experiments',12,True).pack(anchor='w',padx=px(10),pady=px(8));tasks=self.scroll_panel(right)
        initial=json.loads(spec.parameters['focal_axes']['default']);keys=INTER if spec.id=='seagrass_interactions' else ENV
        label(tasks,'Choose focal variables and sweep ranges',10,True).pack(anchor='w',padx=px(10),pady=px(4))
        for k in keys:
            lo,hi=initial.get(k,bounds(k));enabled=tk.BooleanVar(value=k in initial);low=tk.StringVar(value=str(lo));high=tk.StringVar(value=str(hi));self.axes[k]=(enabled,low,high)
            row=tk.Frame(tasks,bg='white');row.pack(fill='x',padx=px(10),pady=px(3));row.columnconfigure(1,weight=1);row.columnconfigure(2,weight=1)
            ttk.Checkbutton(row,text=k,variable=enabled).grid(row=0,column=0,sticky='w');ttk.Entry(row,textvariable=low,width=9).grid(row=0,column=1,sticky='ew',padx=2);ttk.Entry(row,textvariable=high,width=9).grid(row=0,column=2,sticky='ew',padx=2)
        label(tasks,'Conditioning and ensemble settings',10,True).pack(anchor='w',padx=px(10),pady=px(8))
        keys=['context_axis','context_values','n_layers','sample_count','random_seed','workers','accuracy','scan_points','refine_steps','min_seagrass','probability_curves']
        if spec.id=='seagrass_interactions':keys+=['robustness_map','map_x','map_y','map_points']
        for k in keys:
            meta=spec.parameters[k];var=tk.StringVar(value=str(meta['default']));self.settings[k]=var
            label(tasks,meta['description'],9,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10),pady=(px(7),px(2)))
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
        label(tasks,'All figures pair invasion and persistence. Thresholds show conditional median and 10–90% range; unresolved and censored cases are exported separately. Equilibria only, no periodic attractor or restoration-basin search.',9,muted=True,wraplength=px(300),justify='left').pack(anchor='w',padx=px(10),pady=px(8))
        if seed_id:
            seed=app.repo.get_seed(seed_id);data={**app.repo.seed_run_settings(seed,spec.id),**json.loads(seed['values_json'])}
            rr=json.loads(data.get('ranges',spec.parameters['ranges']['default']));aa=json.loads(data.get('focal_axes',spec.parameters['focal_axes']['default']));ff=json.loads(data.get('formulations',spec.parameters['formulations']['default']))
            for k,var in self.settings.items():
                if k in data:var.set({'Standard':'Fast','High':'Thorough'}.get(data[k],data[k]) if k=='accuracy' else data[k])
            for k,(enabled,fixed,low,high,_,_) in self.rows.items():
                if k in data:fixed.set(data[k])
                enabled.set(k in rr)
                if k in rr:low.set(rr[k][0]);high.set(rr[k][1])
                self.render(k)
            for k,(enabled,lo,hi) in self.axes.items():
                enabled.set(k in aa)
                if k in aa:lo.set(aa[k][0]);hi.set(aa[k][1])
            for k,var in self.forms.items():var.set(k in ff)
    def reset(self):
        defaults={**default_values(),'K_z':self.spec.parameters['K_z']['default']};r=json.loads(self.spec.parameters['ranges']['default'])
        for k,(enabled,fixed,low,high,_,_) in self.rows.items():
            fixed.set(defaults[k]);enabled.set(k in r);a,b=r.get(k,bounds(k));low.set(a);high.set(b);self.render(k)
    def values(self):
        from app.core.discovery import validate
        values={k:v.get() for k,v in self.settings.items()};ranges={}
        for k,(enabled,fixed,lo,hi,_,_) in self.rows.items():
            values[k]=fixed.get()
            if enabled.get():ranges[k]=[float(lo.get()),float(hi.get())]
        values.update(ranges=json.dumps(ranges),focal_axes=json.dumps({k:[float(lo.get()),float(hi.get())] for k,(enabled,lo,hi) in self.axes.items() if enabled.get()}))
        if self.forms:values['formulations']=json.dumps([k for k,var in self.forms.items() if var.get()])
        return validate(self.spec,values)
    def check_size(self):
        try:
            *_,total=parse(self.spec.id,self.values());self.estimate.set(f'{total:,} coarse equilibrium solves (+ adaptive threshold refinement)')
        except (ValueError,TypeError) as e:self.estimate.set(str(e))
    def save(self,queue):
        from app.core.worker import start_worker
        try:
            values=self.values();parse(self.spec.id,values)
            job=self.app.repo.create_job(self.name.get(),self.spec,values,seed_id=self.seed_id)
            if queue:self.app.repo.enqueue([job['id']]);start_worker()
            self.app.navigate('Job queue')
        except (ValueError,TypeError,OSError) as exc:messagebox.showerror('Cannot create seagrass analysis',str(exc),parent=self)
