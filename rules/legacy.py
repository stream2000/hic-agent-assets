"""Translate catalogs from before the rules directory. Explicit declarations always take precedence."""


def upgrade(record):
    if 'depth_dependent_readings' in (record.get('methods') or []):
        record.setdefault('primary_depth', 'equal_depth')
    if record['name'] == 'library_batches':
        record.setdefault('comparison_check', 'library_composition')
    if record['name'] in ('replicate_scc', 'replicate_reproducibility', 'insulation_track_correlation'):
        record.setdefault('pair_matrix', True)
