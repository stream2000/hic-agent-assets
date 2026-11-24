"""hic_to_cooler: a sample's .hic at one bin size as a cooler, so that the cooltools-based operators can read it.

The engine inserts this step when an operator does not read `juicer_hic` and a sample has a .hic but no cooler at that
bin size (hicagent.conversion; DESIGN measure-schema 10.2). The conversion and balance run in the CustardPy image (registration
`container.commands`), in this order:
    hictk convert -r <bin> <hic> converted.cool      (default: the .hic's normalization vectors are copied as bins columns)
    balance_ordered.py converted.cool N              (ICE mode only: cooler balance's defaults, genome-wide, mad-max 5, min-nnz 10,
                                                      ignore-diags 2, tol 1e-5; cooler.balance_cooler with the chunks mapped in order,
                                                      so the weights are the same bits on every run and at any N)
Between them this file does the bins-table work on the host:
- In ICE and juicer modes, carry listed SCALE, KR, GW_KR and VC vectors as the reciprocal columns in CARRIED.
  Zero and NaN source weights become NaN. Multiplying by the reciprocals reproduces Juicer normalization.
- Every vector hictk copied is dropped from the bins table: KR, VC,
  VC_SQRT, SCALE, and the genome-wide and inter-chromosomal GW_KR, GW_VC, INTER_KR, INTER_VC a Juicer 1 .hic lists
  (cooler 0.9.3 reads only the names KR, VC, VC_SQRT as divisive and ignores their divisive_weights attribute, so
  balance='GW_KR' would multiply by the vector: raw * v_i * v_j where Juicer means raw / (v_i * v_j)). A column a
  reader takes the wrong way round is a hazard with no use.
A balance that does not converge keeps cooler's final weights (cooler balance's default --convergence-policy
store_final; cooltools reads them), as rebalance_matrix and merge_replicates do (D114): the weight column records
converged false and the run's Data: lines name the sample and "balance did not converge after N iterations" (stats
data_notes). A balance that leaves no bin with a finite weight is a limit of the data (DataUnavailable).
The step checks that each listed supported vector was carried and that every copied vector was removed."""
import json
import re
from pathlib import Path

import cooler
import h5py
import numpy as np

from ._common import output, write_json
from ._limits import DataUnavailable

BALANCE_SCRIPT = Path(__file__).with_name('balance_ordered.py')

# what cooler balance records on the weight column, as the registered mcool weights carry it
BALANCE = ('cis_only', 'trans_only', 'ignore_diags', 'mad_max', 'min_nnz', 'min_count', 'tol', 'max_iters', 'rescale_marginals')

# cooler balance's own --max-iters default: the 'balance' command does not pass it, and cooler does not record it on the
# weight column, so the Data: line names it from here
MAX_ITERS = 200

COORDINATES = ('chrom', 'start', 'end')
CARRIED = {'SCALE': 'juicer_scale_mult', 'KR': 'juicer_kr_mult', 'GW_KR': 'juicer_gw_kr_mult', 'VC': 'juicer_vc_mult'}
LINEAGE = ('members', 'source_samples', 'pooled', 'biological_replicate_status', 'map_kind', 'merged_from',
           'alignment_stats', 'batch')


def reciprocal(vector):
    """1/v, multiplicative, NaN where v is 0 or NaN (Juicer's masked bins: KR and SCALE NaN, VC and VC_SQRT 0)."""
    vector = np.asarray(vector, dtype='float64')
    good = np.isfinite(vector) & (vector > 0)
    out = np.full(vector.shape, np.nan)
    out[good] = 1.0 / vector[good]
    return out


def tool_version(log, pattern):
    """The version a tool printed on `--version` (the log's first line is the command itself)."""
    text = '\n'.join(log.read_text(errors='replace').splitlines()[1:])
    found = re.search(pattern, text)
    if not found:
        raise ValueError(f'could not read a version from the tool output: {text[:200]!r}')
    return found.group(1)


def listed_normalizations(ctx, hic, resolution):
    """The normalization vectors the .hic itself lists at this resolution (hictkpy in the image), independent of what
    hictk copied."""
    out = ctx.tmp / 'hic-normalizations.json'
    ctx.container.run('normalizations', dict(hic=hic, resolution=resolution, out=out), read=[hic], log_name='normalizations')
    return json.loads(out.read_text())


def run(ctx, inputs, params):
    (obj,) = inputs['matrix']
    if obj.facts.get('matrix_format') != 'juicer_hic':
        raise ValueError(f"hic_to_cooler reads a matrix registered from a .hic; the matrix of {obj.facts.get('sample')} is "
                         f"{obj.facts.get('matrix_format') or 'a cooler'}")
    normalization = params['normalization']
    if normalization not in ('ICE', 'raw', 'juicer'):
        raise ValueError(f"unknown .hic conversion mode {normalization!r}. Use ICE, raw, or juicer")
    resolution = int(obj.facts['binning']['bin_size'])
    ctx.staging.mkdir(parents=True, exist_ok=True)
    cool = ctx.staging / 'converted.cool'
    logs = {}
    fields = dict(hic=obj.path, out=cool, resolution=resolution, tmp=ctx.tmp, nproc=max(1, int(ctx.nproc)), script=BALANCE_SCRIPT)
    for name in ('hictk_version', 'cooler_version'):
        logs[name], _ = ctx.container.run(name, fields, read=[obj.path], log_name=name)
    hictk = tool_version(logs['hictk_version'], r'hictk[- ]v?(\d+\.\d+\.\d+)')
    cooler_version = tool_version(logs['cooler_version'], r'version (\d+\.\d+\.\d+)')
    listed = listed_normalizations(ctx, obj.path, resolution) if normalization != 'raw' else []

    log, _ = ctx.container.run('convert', fields, read=[obj.path], log_name='convert')
    if not cool.is_file():
        raise ctx.container.error(f'hictk convert wrote no cooler for the .hic of {obj.facts["sample"]} at {resolution} bp', log)
    # every bins column past the coordinates is a normalization vector hictk copied from the .hic
    copied = [c for c in cooler.Cooler(str(cool)).bins().columns if c not in COORDINATES]
    carried = {norm: column for norm, column in CARRIED.items() if norm in listed}
    carried_weights = {}
    with h5py.File(cool, 'r+') as handle:
        bins = handle['bins']
        for norm, column in carried.items():
            if norm not in copied:
                raise ctx.container.error(
                    f'the .hic of {obj.facts["sample"]} lists a {norm} vector at {resolution} bp but hictk convert did not '
                    f'copy it (copied: {copied or "none"}). The {column} column requires that vector. Vectors are copied '
                    'by default; --normalization-methods ALL copies nothing', log)
            dataset = bins.create_dataset(column, data=reciprocal(bins[norm][...]), compression='gzip', compression_opts=6)
            dataset.attrs['convention'] = 'multiplicative: balanced = raw * v_i * v_j'
            dataset.attrs['derived_from'] = f'Juicer {norm} vector, 1/{norm}'
            if norm in ('KR', 'SCALE'):
                dataset.attrs['derived_from'] += f' (NaN where {norm} is 0 or NaN)'
            carried_weights[column] = dict(dataset.attrs, cis_only=(norm != 'GW_KR'))
        for name in copied:
            del bins[name]
    with h5py.File(cool, 'r') as handle:
        missing = [c for c in carried.values() if c not in handle['bins']]
        left = [c for c in handle['bins'] if c not in COORDINATES and c not in carried_weights]
    if missing:
        raise ValueError(f'the converted cooler for {obj.facts["sample"]} at {resolution} bp is missing {missing}')
    if left:
        raise ValueError(f'the converted cooler still has the copied columns {left}; a reader can take a Juicer vector '
                         'the wrong way round')

    facts = {'matrix_format': 'cooler', 'normalization': normalization,
             'converted_from': {'object_id': obj.object_id, 'sha256': obj.facts.get('content_hash'), 'bin_size': resolution},
             'converter': {'tool': 'hictk', 'version': hictk, 'image': ctx.container.registration,
                           'image_digest': ctx.container.digest},
             **{k: obj.facts[k] for k in LINEAGE if k in obj.facts}}
    if carried_weights:
        facts['carried_weights'] = carried_weights
    conversion = {'hictk': hictk, 'cooler': cooler_version, 'carried': carried.get('KR'),
                  'carried_vectors': carried, 'hic_lists': listed, 'dropped': copied}
    settings = {'hictk convert vectors': {'copied': copied, 'dropped': copied, 'carried_as': carried.get('KR'),
                                         'carried_vectors': carried}}
    clr = cooler.Cooler(str(cool))
    stats = {'sum': int(clr.info['sum']), 'n_bins': int(clr.info['nbins']), 'settings': settings,
             'hictk': hictk, 'cooler': cooler_version, 'copied_vectors': copied,
             **{column: norm in carried for norm, column in CARRIED.items()}}
    if normalization != 'ICE':
        write_json(ctx, 'conversion.json', conversion)
        return output('matrix', cool, facts=facts, stats=stats)

    log, _ = ctx.container.run('balance', fields, read=[obj.path, BALANCE_SCRIPT.parent], log_name='balance')
    clr = cooler.Cooler(str(cool))
    with clr.open('r') as handle:
        attrs = {k: (v.item() if hasattr(v, 'item') else v) for k, v in handle['bins/weight'].attrs.items()}
        finite = bool(np.isfinite(handle['bins/weight'][...]).any())
    if not finite:
        raise DataUnavailable(
            f"the converted map of {obj.facts['sample']} ({int(clr.info['sum'])} contacts, {resolution} bp bins) cannot be "
            'balanced: cooler balance left no bin with a finite weight (too few contacts at this bin size)')
    converged = bool(attrs.get('converged', False))
    if attrs.get('divisive_weights'):
        raise ValueError('cooler balance wrote weights marked divisive_weights; cooltools multiplies by the weight')
    balance = {key: attrs.get(key) for key in BALANCE if key in attrs}
    facts.update(weights={'weight': dict(balance, converged=converged)}, balance_parameters=balance)
    facts['converter'].update(balance_tool='cooler', balance_version=cooler_version)
    write_json(ctx, 'conversion.json', dict(conversion, weight_attrs=balance))
    settings['cooler balance parameters used'] = balance
    if not converged:
        stats['data_notes'] = [
            f"balance did not converge after {MAX_ITERS} iterations for {obj.facts['sample']} (converted from "
            f".hic) on the whole genome ({', '.join(clr.chromnames)}). The map has {int(clr.info['sum'])} contacts "
            f"at {resolution} bp resolution. The run uses the final "
            "weights, as cooler (--convergence-policy store_final) and cooltools do, so read its results with that in mind"]
    return output('matrix', cool, facts=facts, stats=stats)
