"""Catalogue-based scenario editor; only selected action details are displayed."""
import json
import tkinter as tk
from tkinter import ttk, messagebox
from model.scenario_config import CATALOGUE, CONTINUOUS, parse_scenario


def edit_scenario(parent, raw, duration):
    rows=json.loads(raw or '[]'); result=None; selected=None
    win=tk.Toplevel(parent);win.title('Scenario catalogue');win.transient(parent.winfo_toplevel())
    win.geometry(f'{min(980,win.winfo_screenwidth()-80)}x{min(680,win.winfo_screenheight()-100)}');win.minsize(650,490)
    body=ttk.Frame(win,padding=12);body.pack(fill='both',expand=True)
    ttk.Label(body,text='Scenario catalogue',font=('Segoe UI',15,'bold')).pack(anchor='w')
    ttk.Label(body,text='Choose interventions, arrange their sequence, then configure each selected action.').pack(anchor='w',pady=(0,12))
    split=ttk.Panedwindow(body,orient='horizontal');split.pack(fill='both',expand=True)
    catalogue=ttk.Frame(split,padding=6);editor=ttk.Frame(split,padding=8);split.add(catalogue,weight=1);split.add(editor,weight=2)
    ttk.Label(catalogue,text='Add intervention',font=('Segoe UI',10,'bold')).pack(anchor='w')
    cards=tk.Listbox(catalogue,height=10,exportselection=False);cards.pack(fill='x',pady=5)
    for name in CATALOGUE:cards.insert('end',name)
    ttk.Label(catalogue,text='Scenario sequence',font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(10,0))
    queue=tk.Listbox(catalogue,height=9,exportselection=False);queue.pack(fill='both',expand=True,pady=5)
    controls=ttk.Frame(catalogue);controls.pack(fill='x')
    fields={k:tk.StringVar() for k in ('target','operation','mode','value','trigger','day','shape','ramp_days','fate')}
    title=tk.StringVar(value='Select or add an intervention');ttk.Label(editor,textvariable=title,font=('Segoe UI',12,'bold')).pack(anchor='w',pady=(0,10))
    widgets={}
    def entry(key,label,options=None):
        line=ttk.Frame(editor);line.pack(fill='x',pady=4)
        ttk.Label(line,text=label,width=24).pack(side='left')
        w=ttk.Combobox(line,textvariable=fields[key],values=options,state='readonly') if options else ttk.Entry(line,textvariable=fields[key]);w.pack(side='left',fill='x',expand=True);widgets[key]=w
    entry('target','Target',(*'MSP',*CONTINUOUS));entry('operation','Action',('add','remove','set'))
    entry('mode','Amount type',('absolute','relative'));entry('value','Amount')
    entry('trigger','When?',('time','equilibrium'));entry('day','Scheduled day')
    entry('shape','Change profile',('instant','linear','smooth'));entry('ramp_days','Ramp duration (days)')
    entry('fate','Removed nitrogen',('export','recycle'))
    helptext=tk.StringVar();ttk.Label(editor,textvariable=helptext,wraplength=430,justify='left').pack(anchor='w',pady=10)
    def refresh_fields(*_):
        target=fields['target'].get();bio=target in ('M','S','P')
        ops=('add','remove','set') if bio else ('increase','decrease','set');widgets['operation'].configure(values=ops)
        if fields['operation'].get() not in ops:fields['operation'].set(ops[0])
        widgets['day'].configure(state='normal' if fields['trigger'].get()=='time' else 'disabled')
        widgets['ramp_days'].configure(state='disabled' if fields['shape'].get()=='instant' else 'normal')
        widgets['fate'].configure(state='readonly' if target in ('M','P') and fields['operation'].get() in ('remove','set') else 'disabled')
        unit='mmol N/m²' if bio else 'native parameter units'
        if not bio:
            from model.parameter_metadata import parameter_schema
            unit=parameter_schema().get(target,{}).get('unit',unit)
        helptext.set(('Relative amount is % of the value when this action starts. ' if fields['mode'].get()=='relative' else f'Absolute amount uses {unit}. ')+
            'Set uses a target value; increase/add and decrease/remove use a change. Equilibrium waits for 250 days of sustained proximity to a stable equilibrium. Ramps apply incremental interventions while biology continues.')
    for k in ('target','trigger','shape','operation','mode'):widgets[k].bind('<<ComboboxSelected>>',refresh_fields)
    def flush():
        if selected is not None:
            rows[selected].update({k:v.get() for k,v in fields.items()})
    def redraw(index=None):
        nonlocal selected
        selected=index;queue.delete(0,'end')
        for i,r in enumerate(rows,1):queue.insert('end',f'{i}. {r["name"]} · {r["trigger"]}')
        if index is not None:
            queue.selection_set(index);queue.see(index);r=rows[index];title.set(r['name'])
            for k,v in fields.items():v.set(str(r[k]))
            refresh_fields()
        else:title.set('Select or add an intervention')
    def pick(_=None):
        sel=queue.curselection()
        if sel and sel[0]!=selected:flush();redraw(sel[0])
    queue.bind('<<ListboxSelect>>',pick)
    def add():
        sel=cards.curselection()
        if not sel:return
        flush();name=cards.get(sel[0]);target,op,mode,value,fate=CATALOGUE[name]
        rows.append(dict(name=name,target=target,operation=op,mode=mode,value=value,trigger='time',day=0,shape='instant',ramp_days=30,fate=fate));redraw(len(rows)-1)
    ttk.Button(catalogue,text='Add selected intervention',command=add).pack(fill='x',before=queue)
    cards.bind('<Double-Button-1>',lambda _:add())
    def move(step):
        if selected is None or not 0<=selected+step<len(rows):return
        flush();j=selected+step;rows[selected],rows[j]=rows[j],rows[selected];redraw(j)
    def delete():
        if selected is None:return
        j=selected;rows.pop(j);redraw(min(j,len(rows)-1) if rows else None)
    for text,cmd in [('↑',lambda:move(-1)),('↓',lambda:move(1)),('Remove',delete)]:ttk.Button(controls,text=text,command=cmd).pack(side='left',padx=2)
    bottom=ttk.Frame(body);bottom.pack(fill='x',pady=(12,0))
    def accept():
        nonlocal result
        try:
            flush();clean=parse_scenario(dict(scenario_enabled=True,scenario_actions=rows,duration=duration));result=json.dumps(clean);win.destroy()
        except (ValueError,TypeError,KeyError) as exc:messagebox.showerror('Invalid scenario',str(exc),parent=win)
    ttk.Button(bottom,text='Cancel',command=win.destroy).pack(side='right',padx=5)
    ttk.Button(bottom,text='Save scenario',command=accept).pack(side='right')
    redraw(0 if rows else None);win.grab_set();parent.wait_window(win);return result
