"""Lightweight Tk dashboard for the shared model and sequential worker."""
import tkinter as tk
from datetime import datetime

from app.core.paths import ROOT
from app.core.runtime_estimates import duration
from app.ui import C, button, card, human_date, label, px


def seaweed(canvas, x, y, scale, color):
    """Draw a branching frond once, using filled canvas paths."""
    def blade(points):
        coords = [(x + dx*scale, y + dy*scale) for dx, dy in points]
        canvas.create_polygon(coords, fill=color, smooth=True, splinesteps=8)
    blade([(0,0), (-8,-19), (4,-39), (-5,-64), (9,-43), (-1,-21), (6,0)])
    for side, level in ((-1,12),(1,23),(-1,34),(1,43)):
        blade([(1,-level), (side*14,-level-3), (side*19,-level-18),
               (side*9,-level-12), (0,-level-3)])


class Overview(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=C['bg'])
        hero=tk.Frame(self,bg='#104940')
        hero.pack(fill='x')
        art=tk.Canvas(hero,width=px(105),height=px(94),bg='#104940',highlightthickness=0)
        art.pack(side='right',padx=px(8))
        for x,y,size,color in [(24,96,1.1,'#28776A'),(75,101,1.55,'#71B890'),(55,102,.9,'#ACD692')]:
            seaweed(art,px(x),px(y),size*px(100)/100,color)
        tk.Label(hero,text='SIMP coastal ecosystem model',font=('Segoe UI',17,'bold'),
                 bg='#104940',fg='white').pack(anchor='w',padx=px(18),pady=(px(12),2))
        intro=tk.Label(hero,text='Explore how eelgrass, macroalgae and phytoplankton compete for light and nutrients, and when different communities can persist under the same conditions.',
                       font=('Segoe UI',10),bg='#104940',fg='#D6EEE3',justify='left',anchor='w')
        intro.pack(fill='x',padx=px(18),pady=(0,px(12)))
        intro.bind('<Configure>',lambda e:intro.configure(wraplength=max(px(100),e.width-4)))

        actions=tk.Frame(self,bg=C['bg'])
        actions.pack(fill='x',pady=px(10))
        for i,(title,dest,color) in enumerate([
                ('Create analysis','Create job','#137456'),
                ('Inspect parameter set','Parameter inspection','#236775'),
                ('Explore results','Results','#416639')]):
            actions.columnconfigure(i,weight=1,uniform='action')
            tk.Button(actions,text=title,command=lambda p=dest:app.navigate(p),cursor='hand2',
                      font=('Segoe UI',11,'bold'),fg='white',bg=color,activebackground=C['nav'],
                      activeforeground='white',bd=0,pady=px(13),wraplength=px(160)).grid(
                          row=0,column=i,sticky='nsew',padx=(0,px(6) if i<2 else 0))

        worker=card(self)
        worker.pack(fill='x')
        header=tk.Frame(worker,bg=C['card'])
        header.pack(fill='x',padx=px(15),pady=(px(10),0))
        label(header,'Current worker',13,True).pack(side='left')
        self.queue_button=button(header,'Job queue',lambda:app.navigate('Job queue'))
        self.queue_button.pack(side='right')
        body=tk.Frame(worker,bg=C['card'])
        body.pack(fill='x',padx=px(15),pady=px(8))
        self.wheel=w=tk.Canvas(body,width=px(118),height=px(118),bg=C['card'],highlightthickness=0)
        w.pack(side='left',padx=(0,px(16)))
        bounds=(px(9),px(9),px(109),px(109))
        w.create_oval(*bounds,fill='#E4F3EE',outline='#CDE5DD',width=px(5))
        self.arc=w.create_arc(*bounds,style='arc',outline='#208675',width=px(5),start=90,extent=0)
        seaweed(w,px(56),px(91),px(100)/260,'#7FB9A2')
        self.percent=w.create_text(px(59),px(47),text='—',fill=C['text'],font=('Segoe UI',18,'bold'))
        self.current=w.create_arc(*bounds,style='arc',outline='#70C8C2',width=px(3),extent=19,state='hidden')
        self.angle=90
        self.timer=None
        self.spinning=False
        w.bind('<Map>',lambda _:self.animate())
        w.bind('<Unmap>',lambda _:self.stop_animation())
        self.bind('<Destroy>',lambda e:self.stop_animation() if e.widget is self else None)
        info=tk.Frame(body,bg=C['card'])
        info.pack(side='left',fill='both',expand=True)
        info.columnconfigure(0,weight=1)
        self.fields=[]
        for size,bold in ((10,False),(14,True),(10,False),(9,False),(9,False),(9,False)):
            field=label(info,'',size,bold,muted=size==9,anchor='w',justify='left')
            field.grid(row=len(self.fields),column=0,sticky='ew')
            if self.fields:field.grid_remove()
            self.fields.append(field)
        def fit_details(event):
            for field in self.fields:
                field.configure(wraplength=max(px(80),event.width-4))
        info.bind('<Configure>',fit_details)
        self.fields[0].configure(text='Checking worker…')

        doc=card(self)
        doc.pack(fill='x',pady=px(10))
        bar=tk.Frame(doc,bg=C['card'])
        bar.pack(fill='x',padx=px(15),pady=px(9))
        label(bar,'Model notes',12,True).pack(side='left')
        app.git_controls(bar).pack(side='right')
        notes=tk.Frame(doc,bg=C['card'])
        toggle=button(bar,'Show equations',lambda:toggle_notes())
        toggle.pack(side='left',padx=px(10))
        def toggle_notes():
            if notes.winfo_manager():
                notes.pack_forget()
                toggle.configure(text='Show equations')
            else:
                notes.pack(fill='x',padx=px(15),pady=(0,px(12)))
                toggle.configure(text='Hide equations')
        equations=tk.Text(notes,height=4,width=1,wrap='none',borderwidth=0,highlightthickness=0,
                          font=('Cambria Math',12),bg='#EDF6F1',fg=C['text'],padx=px(10),pady=px(8))
        equations.tag_configure('sub',offset=-px(3),font=('Cambria Math',9))
        for i,line in enumerate(('dM/dt = M [μ|M| L|M| Q|M| − m|M| − G(S)]',
                                 'dS/dt = S [μ|S| L|S| − m|S| − m|SM| M]',
                                 'dP/dt = P [μ|P| L|P| Q|P| − m|P| − g|P|]')):
            if i:equations.insert('end','\n')
            for j,part in enumerate(line.split('|')):
                equations.insert('end',part,('sub',) if j%2 else ())
        equations.configure(state='disabled')
        equations.pack(fill='x')
        assumptions=label(notes,'M and S are areal macroalgal and eelgrass biomass. P and dissolved N are concentrations in a water column of depth H. The model sets N = (N_wc − M)/H − P. Each L is a saturating light response and each Q a saturating nitrogen response. Eelgrass growth is light limited. Macroalgae increase eelgrass loss, and eelgrass biomass controls grazing on macroalgae through G(S).',10,justify='left',anchor='w')
        assumptions.pack(fill='x',pady=px(8))
        assumptions.bind('<Configure>',lambda e:assumptions.configure(wraplength=max(px(100),e.width-4)))
        button(notes,'Open model documentation',lambda:app.open_folder(ROOT/'model'/'README.md')).pack(anchor='w')

    def stop_animation(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer=None

    def animate(self):
        if self.timer is not None or not self.spinning or not self.wheel.winfo_ismapped():
            return
        self.angle=(self.angle-12)%360
        self.wheel.itemconfigure(self.current,start=self.angle)
        def tick():
            self.timer=None
            self.animate()
        self.timer=self.after(180,tick)

    def display(self, job, waiting, count, online, paused, eta, detail, analysis):
        state='Worker offline' if not online else 'Paused' if paused else 'Running' if job else 'Worker idle'
        next_job='Next in queue  ·  '+waiting['name'] if waiting else 'Queue empty'
        timing=''
        if job and job['started_at']:
            start=datetime.fromisoformat(job['started_at'])
            elapsed=(datetime.now(start.tzinfo)-start).total_seconds()
            timing=f'Started {human_date(job["started_at"])}   ·   Elapsed {duration(elapsed)}'
        stage=detail.get('active_stage') or detail.get('stage')
        stage_text=stage.capitalize() if stage else ''
        fraction=detail.get('stage_progress')
        if stage and isinstance(fraction,(int,float)):
            stage_text+=f' {fraction:.0%}'
        phase=job['phase'] if job else ''
        texts=(state+('  ·  '+analysis if job else ''), job['name'] if job else 'No active analysis',
               '  ·  '.join(filter(None,(stage_text,phase))), timing, eta if job else '', next_job)
        for field,text in zip(self.fields,texts):
            if field.cget('text')!=text:
                field.configure(text=text)
                if text:field.grid()
                else:field.grid_remove()
        self.queue_button.configure(text=f'Queue  ·  {count} waiting')
        progress=min(100,max(0,job['progress'] or 0)) if job else 0
        self.wheel.itemconfigure(self.percent,text=f'{progress:.0f}%' if job else '—')
        self.wheel.itemconfigure(self.arc,extent=-min(359.99,3.6*progress))
        self.spinning=bool(online and job and not paused)
        self.wheel.itemconfigure(self.current,state='normal' if self.spinning else 'hidden')
        if self.spinning:self.animate()
        else:self.stop_animation()
