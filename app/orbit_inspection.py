"""Session-local orbit tab. Reuses accepted equilibria; no Tk calls in workers."""
from threading import Event
from queue import SimpleQueue, Empty
import tkinter as tk
from tkinter import ttk
import numpy as np


class OrbitInspection:
    def __init__(self, view):
        self.view=view; self.future=None; self.cancel=None; self.result=None
        self.revision=-1; self.messages=SimpleQueue(); self.status=tk.StringVar(value='Ready to search')
        self.error=None

    def invalidate(self):
        if self.cancel is not None: self.cancel.set()
        self.result=None; self.error=None; self.status.set('Waiting for current equilibria')

    def start(self,broad=False):
        v=self.view
        if self.future is not None or v._inspection_rows is None: return
        from model.inspection_orbits import search_orbits
        self.cancel=Event(); self.revision=v.revision; self.result=None; self.error=None
        self.messages=SimpleQueue(); queue=self.messages
        self.status.set('Starting orbit search…')
        self.future=v.executor.submit(search_orbits,v._inspection_backend,
            [e for e,_ in v._inspection_rows],broad=broad,cancel=self.cancel,progress=queue.put)
        self.refresh()

    def stop(self):
        if self.cancel is not None: self.cancel.set(); self.status.set('Stopping search…')

    def poll(self):
        if self.future is None: return
        try:
            while True:
                msg=self.messages.get_nowait()
                if self.revision==self.view.revision: self.status.set(msg)
        except Empty: pass
        if not self.future.done(): return
        future=self.future; self.future=None
        if self.revision!=self.view.revision:
            self.status.set('Ready to search'); self.refresh(); return
        try:
            self.result=future.result(); r=self.result
            self.status.set(f'{len(r.orbits)} verified stable orbit(s) · {r.attempts}/{r.candidates} seeds · {r.seconds:.2f} s · {r.status}')
        except Exception as exc:
            self.error=str(exc); self.status.set('Orbit search failed')
        self.refresh()

    def refresh(self):
        v=self.view
        if not v.closed and v._inspection_rows is not None and v.results is v._inspection_pages.get('orbits'):
            self.render()

    def render(self):
        from app.resource_inspection_view import _figure, _style, _text
        v=self.view; parent=v.results; px=v.px
        for child in parent.winfo_children(): child.destroy()
        bar=tk.Frame(parent,bg='white'); bar.pack(fill='x',padx=px(10),pady=px(6))
        ttk.Button(bar,text='Quick search',command=lambda:self.start(False),state='disabled' if self.future else 'normal').pack(side='left')
        ttk.Button(bar,text='Broader search',command=lambda:self.start(True),state='disabled' if self.future else 'normal').pack(side='left',padx=px(5))
        ttk.Button(bar,text='Stop',command=self.stop,state='normal' if self.future else 'disabled').pack(side='left')
        v.label(parent,'',9,True,textvariable=self.status,wraplength=px(500),justify='left').pack(anchor='w',padx=px(10))
        if self.error: _text(v,parent,self.error); return
        if self.result is None:
            _text(v,parent,'Quick search prioritises unstable complex modes and a small set of probes. Broader search adds more resident communities and off-equilibrium initial conditions. Equilibria are reused.'); return
        result=self.result
        _text(v,parent,f'{result.unresolved} attempted seeds unresolved; {result.candidates-result.attempts} not attempted. No search proves the absence of cycles.')
        if not result.orbits:
            _text(v,parent,'No stable periodic orbit confirmed within this search.'); return
        b=v._inspection_backend
        labels=[f'{o.community} #{i+1} · period {o.period:.4g} d' for i,o in enumerate(result.orbits)]
        selector=ttk.Combobox(parent,state='readonly',values=labels); selector.current(0)
        selector.pack(fill='x',padx=px(10),pady=px(3))
        body=tk.Frame(parent,bg='white'); body.pack(fill='both',expand=True)
        def changed(event=None):
            for child in body.winfo_children(): child.destroy()
            o=result.orbits[selector.current()]
            totals=[b.totals(y) for y in o.states]; t=np.linspace(0.,o.period,len(totals))
            keys=['M','S','P_area','N_area']+(['D_area'] if b.p.tau_D else [])
            curves={k:np.array([a[k] for a in totals]) for k in keys}
            phase=np.argmin(abs(o.multipliers-1.)); rho=max(abs(np.delete(o.multipliers,phase)),default=0.)
            _text(v,body,f'Period: {o.period:.6g} days · transverse Floquet radius: {rho:.6g} · scaled closure error: {o.closure:.2g}')
            def build(fig):
                ax=fig.subplots(); _style(ax)
                colors={'M':'#A37B27','S':'#16803F','P_area':'#2877A1','N_area':'#637384','D_area':'#A66D55'}
                for key in keys: ax.plot(t,curves[key],label=key.removesuffix('_area'),color=colors[key],lw=1.5)
                ax.set_xlabel('Time within cycle (days)'); ax.set_ylabel('mmol N/m²'); ax.legend(fontsize=7,ncol=3,frameon=False)
            _figure(v,body,build)
        selector.bind('<<ComboboxSelected>>',changed); changed()
