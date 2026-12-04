"""Inspection-only settings and depth-profile views; no changes to job schemas."""
from model.backend import get_backend
from model.shared_eqn import Parameters

DEFAULTS={'n_layers':1,'K_z':1e-4}


def split_values(values):
    values={k:float(v) for k,v in values.items() if k!='solver_mode'}
    values.pop('w_D',None)  # discard legacy inspection setting
    settings={k:values.pop(k,v) for k,v in DEFAULTS.items()}
    p=Parameters.from_mapping(values)
    return p, get_backend(p,**settings)


def render_profiles(view,rows,p,mode,backend):
    from tkinter import ttk
    import tkinter as tk
    from app.resource_inspection_view import _figure, _style, _text
    parent=view.results
    if not rows:
        _text(view,parent,'No equilibria found. Layered searches are not exhaustive.')
        return
    labels=[f'{e.community} #{i+1} · {e.stability.classification}' for i,(e,_) in enumerate(rows)]
    bar=tk.Frame(parent,bg='white'); bar.pack(fill='x',padx=view.px(10),pady=view.px(4))
    combo=ttk.Combobox(bar,state='readonly',values=labels); combo.pack(fill='x')
    selected=getattr(view,'_layered_selection',None)
    if selected not in labels: selected=next((labels[i] for i,(e,_) in enumerate(rows) if e.stability.classification=='stable'),labels[0])
    combo.set(selected)
    def changed(event=None):
        view._layered_selection=combo.get()
        for child in list(parent.winfo_children()):
            if child is not bar: child.destroy()
        e,_=rows[combo.current()]; d=backend.profiles(e.biomass)
        def build(fig):
            axes=fig.subplots(1,2,sharey=True)
            if mode=='nutrients':
                curves=[('N','DIN','#2877A1'),('P','Phytoplankton','#16803F')]
                if p.tau_D: curves.append(('D','Organic N','#A37B27'))
                for key,name,color in curves: axes[0].plot(d[key],d['depth'],'o-',ms=2,label=name,color=color)
                axes[0].set_xlabel('mmol N/m³'); axes[0].legend(fontsize=7)
                axes[1].plot(d['N']/(p.K_N_P+d['N']),d['depth'],'o-',ms=2,color='#2877A1'); axes[1].set_xlabel('P nitrogen limitation')
            else:
                axes[0].plot(d['I'],d['depth'],'o-',ms=2,color='#C49B29'); axes[0].set_xlabel('PAR (µmol/m²/s)')
                axes[1].plot(d['I']/(p.K_I_P+d['I']),d['depth'],'o-',ms=2,color='#16803F'); axes[1].set_xlabel('P light limitation')
            for ax in axes: _style(ax); ax.set_ylim(p.H,0)
            axes[0].set_ylabel('Depth (m)')
        _text(view,parent,f'Bottom DIN: {d["N"][-1]:.5g} mmol N/m³ · Macroalgal light: {d["IM"]:.5g} · Seagrass light: {d["IS"]:.5g}')
        _figure(view,parent,build)
    combo.bind('<<ComboboxSelected>>',changed); changed()
