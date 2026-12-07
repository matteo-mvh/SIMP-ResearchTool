"""Archived feature. See the installer backup for the original implementation."""
class LayeredBackend:
    def __init__(self,*args,**kwargs):
        raise ValueError('Layered SIMP is archived. Use the mixed backend (n_layers=1).')
