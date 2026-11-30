"""Lightweight Tk dashboard for the shared model and sequential worker."""
import tkinter as tk
from datetime import datetime
from math import cos, sin, tau
from time import monotonic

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
        w.create_oval(*bounds,fill='#FFF5D9',outline='')
        w.create_arc(*bounds,start=180,extent=180,fill='#B5DFDC',outline='')
        w.create_line(px(9),px(59),px(109),px(59),fill='#58A9AB',width=px(1))
        for left,right,level in ((19,35,63),(73,91,66),(39,53,85)):
            w.create_line(px(left),px(level),px(right),px(level),fill='#DAEFEB',capstyle='round')
        w.create_oval(*bounds,outline='#CDE5DD',width=px(4))
        self.arc=w.create_arc(*bounds,style='arc',outline='#208675',width=px(5),start=90,extent=0)
        self.percent=w.create_text(px(59),px(48),text='—',fill=C['text'],font=('Segoe UI',16,'bold'))
        # A forked wrack blade with an olive edge, gold midrib and paired bladders.
        # Retain these paths and transform only their coordinates during playback.
        self.frond=[]
        for color,wet_color,points in (
            ('#365B37','#347166', ((0,13),(-2,7),(-5,4),(-10,1),(-12,-5),(-9,-5),(-7,-1),(-5,0),(-7,-6),(-6,-10),(-3,-8),(-3,-4),(0,0),(2,-4),(0,-9),(0,-13),(3,-12),(5,-7),(7,-10),(10,-11),(10,-8),(6,-3),(4,3),(1,7),(2,12))),
            ('#82934A','#81A779', ((0,9),(-1,5),(-6,0),(-10,-3),(-7,1),(-3,4),(0,6),(4,0),(5,-5),(9,-9),(5,-7),(3,-4),(1,1))),
            ('#DAC57A','#AEC49B', ((-6,0),(-8,-2),(-8,-4),(-6,-4),(-5,-2))),
            ('#C6B462','#A3C29B', ((2,-3),(1,-6),(2,-8),(4,-7),(4,-5)))):
            item=w.create_polygon(0,0,0,0,0,0,smooth=True,splinesteps=4,fill=color)
            self.frond.append((item,points,color,wet_color))
        self.submerged=None
        w.tag_raise(self.percent)
        self.drops=[w.create_oval(0,0,0,0,fill=c,outline='',state='hidden',tags='splash')
                    for c in ('#5BA7AC','#82C1C0','#4E969D')]
        self.ripple=w.create_oval(0,0,0,0,outline='#50999B',state='hidden',tags='splash')
        self.splash_visible=False
        self.cycle=.23
        self.last_frame=None
        self.draw_orbit()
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
        self.last_frame=None
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer=None

    def animate(self):
        if self.timer is not None or not self.spinning or not self.wheel.winfo_ismapped():
            return
        now=monotonic()
        if self.last_frame is not None:
            self.cycle=(self.cycle+(now-self.last_frame)/3.2)%1
        self.last_frame=now
        self.draw_orbit()
        def tick():
            self.timer=None
            self.animate()
        self.timer=self.after(33,tick)

    def draw_orbit(self):
        """Positive y is underwater. The right-hand crossing starts the splash."""
        angle=tau*self.cycle
        scale=px(118)/118
        x=59+35*cos(angle)
        y=59+35*sin(angle)
        rotation=angle+.45*sin(2*angle)
        c,s=cos(rotation)*scale,sin(rotation)*scale
        underwater=self.cycle<.5
        for item,points,color,wet_color in self.frond:
            if underwater!=self.submerged:
                self.wheel.itemconfigure(item,fill=wet_color if underwater else color)
            coords=[]
            for u,v in points:
                coords.extend((x*scale+u*c-v*s,y*scale+u*s+v*c))
            self.wheel.coords(item,*coords)
        self.submerged=underwater
        t=self.cycle/.14
        visible=t<1
        if visible!=self.splash_visible:
            self.wheel.itemconfigure('splash',state='normal' if visible else 'hidden')
            self.splash_visible=visible
        if visible:
            for drop,spread,height in zip(self.drops,(-11,2,10),(7,12,8)):
                dx,dy=94+spread*t,59-4*height*t*(1-t)
                r=1.5-.75*t
                self.wheel.coords(drop,(dx-r)*scale,(dy-r)*scale,(dx+r)*scale,(dy+r)*scale)
            r=1+10*t
            self.wheel.coords(self.ripple,(94-r)*scale,(59-2*t)*scale,(94+r)*scale,(59+2*t)*scale)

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
        if self.spinning:self.animate()
        else:self.stop_animation()
