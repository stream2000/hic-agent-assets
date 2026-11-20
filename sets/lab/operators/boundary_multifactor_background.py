"""Null distribution with the same geometry as observed annotation."""
from .boundary_multifactor_annotation import run_mode

def run(ctx,inputs,params):
    return run_mode(ctx,inputs,params,'random')
