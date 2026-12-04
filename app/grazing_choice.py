"""Named grazing choices backed by the existing numeric job and seed fields."""
from tkinter import ttk

CHOICES = {'gamma': {0: 'Non-saturating', 1: 'Saturating'},
           'beta': {1: 'First power', 2: 'Second power'}}


def grazing_choice(parent,key,var,fields=None):
    choices=CHOICES[key]
    widget=ttk.Combobox(parent,values=list(choices.values()),state='readonly',width=15)
    def refresh(*_):
        try: widget.set(choices[float(var.get())])
        except (ValueError,KeyError): widget.set(var.get())
    refresh()
    trace=var.trace_add('write',refresh)
    widget.bind('<Destroy>',lambda _:var.trace_remove('write',trace))
    def select(_):
        value=next(k for k,v in choices.items() if v==widget.get())
        # Fixed parameter forms only support (0,1), (1,1), and (1,2).
        if fields is not None:
            if key=='gamma' and value==0: fields['beta'].set(1)
            if key=='beta' and value==2: fields['gamma'].set(1)
        var.set(value)
    widget.bind('<<ComboboxSelected>>',select)
    return widget
