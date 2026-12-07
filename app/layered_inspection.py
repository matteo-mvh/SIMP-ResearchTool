"""Legacy one-box settings adapter; layer profile implementation is archived."""
from model.backend import get_backend
from model.shared_eqn import Parameters
DEFAULTS={'n_layers':1,'K_z':1e-4}
def split_values(values):
    values={k:float(v) for k,v in values.items() if k!='solver_mode'}
    values.pop('w_D',None)
    settings={k:values.pop(k,v) for k,v in DEFAULTS.items()}
    p=Parameters.from_mapping(values)
    return p,get_backend(p,**settings)
def render_profiles(*args,**kwargs):
    raise ValueError('Layered profile inspection is archived.')
