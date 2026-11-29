"""Fixed-depth basin volume scans using the standard continuation-axis schema."""
from model.basin_config import job_schema as basin_schema
from model.continuation_config import job_schema as continuation_schema, parse_job


def job_schema():
    schema = basin_schema()
    source = continuation_schema(1)
    for key in ('depth_count','depths','x_parameter','x_min','x_max','x_resolution'):
        schema[key] = dict(source[key])
    schema['x_resolution'].update(default=20, description='Number of intervals; evaluates resolution + 1 parameter values.')
    schema['basin_backend']['default'] = 'reference'  # measured faster on the user's Windows test
    schema['basin_S_max']['description'] = '0: choose one common ceiling over all parameter values and depths.'
    return schema


def parse_scan(values):
    p, depths, axes, _ = parse_job(values, 1)
    axis = axes[0]
    if p.N_wc <= 0 or (axis.name == 'N_wc' and axis.low <= 0):
        raise ValueError('A 3D basin-volume scan requires positive N_wc throughout the range.')
    return p, depths, axis
