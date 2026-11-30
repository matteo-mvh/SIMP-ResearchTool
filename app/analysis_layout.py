"""Shared equal-width, independently scrollable analysis editor layout."""
import tkinter as tk
from tkinter import ttk


def equal_panels(parent, *, background, divider, gap):
    """Keep both usable columns equal even when their requested sizes differ."""
    split = tk.Frame(parent, bg=divider, bd=0, highlightthickness=0)
    split.pack(fill='both', expand=True)
    split.grid_columnconfigure(0, weight=1, uniform='analysis_half')
    split.grid_columnconfigure(1, weight=0, minsize=gap)
    split.grid_columnconfigure(2, weight=1, uniform='analysis_half')
    split.grid_rowconfigure(0, weight=1)
    left, right = (tk.Frame(split, bg=background, bd=0) for _ in range(2))
    for panel, column in ((left, 0), (right, 2)):
        panel.grid(row=0, column=column, sticky='nsew')
        # Child requests must not make one panel wider than the other.
        panel.pack_propagate(False)
    return left, right


def scroll_panel(parent, background='white'):
    canvas = tk.Canvas(parent, bg=background, bd=0, highlightthickness=0,
                       width=1, height=1)
    bar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side='right', fill='y')
    canvas.pack(side='left', fill='both', expand=True)
    inner = tk.Frame(canvas, bg=background)
    window = canvas.create_window((0, 0), window=inner, anchor='nw')
    inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
    return inner


def wrap_labels(container, *labels):
    """Wrap labels at their actual allocated width, including high-DPI screens."""
    def resize(event):
        width = max(1, event.width - 4)
        for widget in labels:
            if int(widget.cget('wraplength')) != width:
                widget.configure(wraplength=width)
    container.bind('<Configure>', resize, add='+')
