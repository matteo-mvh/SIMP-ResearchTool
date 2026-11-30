"""Lightweight Tk dashboard for the shared model and sequential worker."""
import tkinter as tk
from datetime import datetime
from math import cos, sin, tau
from time import monotonic

from app.core.paths import ROOT
from app.core.runtime_estimates import duration
from app.ui import C, button, card, human_date, label, px


def paragraph(parent, text, background):
    line = tk.Label(parent,text=text,bg=background,fg='#48554F',font=('Segoe UI',10),
                    anchor='w',justify='left',wraplength=px(420),borderwidth=0)
    line.bind('<Configure>',lambda e:line.configure(wraplength=max(1,e.width-4)))
    return line


class Overview(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=C['bg'])
        guide=card(self)
        guide.pack(fill='x',pady=(0,px(12)))
        content=tk.Frame(guide,bg=C['card'])
        content.pack(fill='x',padx=px(18),pady=px(14))
        content.columnconfigure(1,weight=1)
        title=tk.Label(content,text='The SIMP coastal ecosystem model',bg=C['card'],fg='#293A32',
                       font=('Georgia',17),anchor='w',justify='left')
        title.grid(row=0,column=0,columnspan=2,sticky='ew')
        paragraph(content,'SIMP describes how eelgrass, macroalgae and phytoplankton interact in a shallow coastal water column. Use it to investigate when the same depth and nutrient supply can support different stable communities.',C['card']).grid(
            row=1,column=0,columnspan=2,sticky='ew',pady=(px(5),px(13)))
        routes=[
            ('Create analysis','Create job','Choose a time series, continuation, sensitivity analysis or basin scan. Start from model defaults or reuse the settings of a saved seed.'),
            ('Inspect parameter set','Parameter inspection','Examine the equilibria and their stability for one parameter set before committing to a longer run.'),
            ('Explore results','Results','Review figures from saved runs and open a saved seed to repeat an analysis with different settings.')]
        for i,(title,page,description) in enumerate(routes):
            row=2+2*i
            tk.Frame(content,bg='#E4E8E5',height=1).grid(row=row,column=0,columnspan=2,sticky='ew')
            link=tk.Button(content,text=title,command=lambda p=page:app.navigate(p),anchor='w',
                           font=('Segoe UI',10,'bold'),bg='#EDF0ED',fg='#30483C',activebackground='#DDE5DF',
                           activeforeground='#22382C',cursor='hand2',bd=0,padx=px(13),pady=px(9))
            link.grid(row=row+1,column=0,sticky='ew',pady=px(7))
            paragraph(content,description,C['card']).grid(row=row+1,column=1,sticky='ew',padx=(px(18),0),pady=px(7))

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
        w.create_oval(*bounds,fill='#FAFAF6',outline='')
        w.create_arc(*bounds,start=180,extent=180,fill='#DEE8E5',outline='')
        w.create_line(px(9),px(59),px(109),px(59),fill='#A6BDB6',width=px(1))
        for left,right,level in ((19,35,63),(73,91,66),(39,53,85)):
            w.create_line(px(left),px(level),px(right),px(level),fill='#EEF3F1',capstyle='round')
        w.create_oval(*bounds,outline='#D3DCD6',width=px(2))
        self.arc=w.create_arc(*bounds,style='arc',outline='#587767',width=px(3),start=90,extent=0)
        self.percent=w.create_text(px(59),px(48),text='—',fill=C['text'],font=('Georgia',15))
        # Overlapping ribbon blades and a narrow central fold share one orbital transform.
        self.frond=[]
        for color,wet_color,points in (
            ('#526649','#5A7668', ((0,14),(-1,7),(-6,3),(-9,-1),(-10,-7),(-8,-10),(-8,-4),(-4,-3),(-4,0),(0,4),(1,1),(-1,-5),(1,-10),(0,-15),(4,-11),(4,-6),(3,-1),(4,1),(7,-4),(10,-6),(12,-11),(12,-5),(10,-1),(6,3),(2,6),(1,14))),
            ('#8E997C','#90A497', ((-1,6),(-4,2),(-8,-2),(-9,-6),(-7,-2),(-3,0),(0,4),(2,1),(2,-6),(2,-10),(3,-6),(3,-1),(2,4))),
            ('#748367','#7B9282', ((2,5),(6,0),(10,-4),(11,-7),(10,-2),(6,2),(3,5)))):
            item=w.create_polygon(0,0,0,0,0,0,smooth=True,splinesteps=4,fill=color)
            self.frond.append((item,points,color,wet_color))
        self.submerged=None
        w.tag_raise(self.percent)
        self.drops=[w.create_oval(0,0,0,0,fill=c,outline='',state='hidden',tags='splash')
                    for c in ('#819F98','#9DB2AB','#769489')]
        self.ripple=w.create_oval(0,0,0,0,outline='#96AAA2',state='hidden',tags='splash')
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

        resources=tk.Frame(self,bg=C['bg'])
        resources.pack(fill='x',pady=px(9))
        button(resources,'Model documentation',lambda:app.open_folder(ROOT/'model'/'README.md')).pack(side='left')
        app.git_controls(resources).pack(side='right')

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
