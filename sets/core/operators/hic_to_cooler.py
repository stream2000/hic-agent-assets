"""hic_to_cooler: a sample's .hic at one bin size as a balanced cooler, so that the cooltools-based operators can read it.

The engine inserts this step when an operator does not read `juicer_hic` and a sample has a .hic but no cooler at that
bin size (hicagent.conversion; DESIGN measure-schema 10.2). Three commands run in the CustardPy image (registration
`container.commands`), in this order:
    hictk convert -r <bin> <hic> converted.cool      (default: the .hic's normalization vectors are copied as bins columns)
    cooler balance --name weight converted.cool      (cooler's defaults: genome-wide, mad-max 5, min-nnz 10, ignore-diags 2, tol 1e-5)
Between them this file does the bins-table work on the host:
- `juicer_kr_mult` = 1/KR (NaN where KR is 0 or NaN) when the .hic lists KR at this resolution: the Juicer vector is
  divisive (balanced = raw / (KR_i * KR_j)) while cooltools multiplies counts by the weight, so the carried vector is
  stored as its reciprocal under a name no reader treats as divisive. No measure reads it now (DESIGN 10.3);
- every Juicer column (KR, VC, VC_SQRT, SCALE) is dropped from the bins table, so that only `weight` and
  `juicer_kr_mult` remain: a column a reader takes the wrong way round is a hazard with no use.
Two checks (DESIGN 10.3): the step fails when the .hic lists KR at this resolution and `juicer_kr_mult` was not written
(`hictk convert --normalization-methods ALL` copies nothing and exits 0), and no column named KR, VC, VC_SQRT or SCALE
is left in the output."""
import json
import re

import cooler
import h5py
import numpy as np

from ._common import output, write_json
from ._limits import DataUnavailable

# what cooler balance records on the weight column, as the registered mcool weights carry it
BALANCE = ('cis_only', 'trans_only', 'ignore_diags', 'mad_max', 'min_nnz', 'min_count', 'tol', 'max_iters', 'rescale_marginals')

JUICER_COLUMNS = ('KR', 'VC', 'VC_SQRT', 'SCALE')
CARRIED = 'juicer_kr_mult'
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
    hictk copied: the reference for the KR check."""
    out = ctx.tmp / 'hic-normalizations.json'
    ctx.container.run('normalizations', dict(hic=hic, resolution=resolution, out=out), read=[hic], log_name='normalizations')
    return json.loads(out.read_text())


def run(ctx, inputs, params):
    (obj,) = inputs['matrix']
    if obj.facts.get('matrix_format') != 'juicer_hic':
        raise ValueError(f"hic_to_cooler reads a matrix registered from a .hic; the matrix of {obj.facts.get('sample')} is "
                         f"{obj.facts.get('matrix_format') or 'a cooler'}")
    if params['normalization'] != 'ICE':
        raise ValueError(f"normalization={params['normalization']!r} is registered as an alternative of the converted map's "
                         "normalization, but no variant sets it yet: every converted map is balanced with ICE (cooler balance "
                         "defaults), the same as the lab mcool weights. KR becomes available with the first Juicer-leaning "
                         "profile (measure-schema DESIGN 10.3)")
    resolution = int(obj.facts['binning']['bin_size'])
    ctx.staging.mkdir(parents=True, exist_ok=True)
    cool = ctx.staging / 'converted.cool'
    logs = {}
    fields = dict(hic=obj.path, out=cool, resolution=resolution, tmp=ctx.tmp, nproc=max(1, int(ctx.nproc)))
    for name in ('hictk_version', 'cooler_version'):
        logs[name], _ = ctx.container.run(name, fields, read=[obj.path], log_name=name)
    hictk = tool_version(logs['hictk_version'], r'hictk[- ]v?(\d+\.\d+\.\d+)')
    cooler_version = tool_version(logs['cooler_version'], r'version (\d+\.\d+\.\d+)')
    listed = listed_normalizations(ctx, obj.path, resolution)

    log, _ = ctx.container.run('convert', fields, read=[obj.path], log_name='convert')
    if not cool.is_file():
        raise ctx.container.error(f'hictk convert wrote no cooler for the .hic of {obj.facts["sample"]} at {resolution} bp', log)
    copied = [c for c in JUICER_COLUMNS if c in cooler.Cooler(str(cool)).bins().columns]
    with h5py.File(cool, 'r+') as handle:
        bins = handle['bins']
        if 'KR' in listed:
            if 'KR' not in copied:
                raise ctx.container.error(
                    f'the .hic of {obj.facts["sample"]} lists a KR vector at {resolution} bp but hictk convert copied none '
                    f'(copied: {copied or "none"}); juicer_kr_mult would not be written. Normalization vectors are copied '
                    'by default; --normalization-methods ALL copies nothing', log)
            kr = reciprocal(bins['KR'][...])
            bins.create_dataset(CARRIED, data=kr, compression='gzip', compression_opts=6)
            bins[CARRIED].attrs['convention'] = 'multiplicative: balanced = raw * v_i * v_j'
            bins[CARRIED].attrs['derived_from'] = 'Juicer KR vector, 1/KR (NaN where KR is 0 or NaN)'
        for name in copied:
            del bins[name]
    with h5py.File(cool, 'r') as handle:
        written = CARRIED in handle['bins']
        left = [c for c in JUICER_COLUMNS if c in handle['bins']]
    if 'KR' in listed and not written:
        raise ValueError(f'the .hic of {obj.facts["sample"]} lists a KR vector at {resolution} bp and {CARRIED} was not written')
    if left:
        raise ValueError(f'the converted cooler still has the Juicer columns {left}; they are read divisive by cooler')

    log, _ = ctx.container.run('balance', fields, read=[obj.path], log_name='balance')
    clr = cooler.Cooler(str(cool))
    with clr.open('r') as handle:
        attrs = {k: (v.item() if hasattr(v, 'item') else v) for k, v in handle['bins/weight'].attrs.items()}
        finite = bool(np.isfinite(handle['bins/weight'][...]).any())
    if not attrs.get('converged', False) or not finite:
        raise DataUnavailable(
            f"the converted map of {obj.facts['sample']} ({int(clr.info['sum'])} contacts, {resolution} bp bins) cannot be "
            'balanced: cooler balance did not converge or left no bin with a finite weight (too few contacts at this bin size)')
    if attrs.get('divisive_weights'):
        raise ValueError('cooler balance wrote weights marked divisive_weights; cooltools multiplies by the weight')
    balance = {key: attrs.get(key) for key in BALANCE if key in attrs}
    facts = {'matrix_format': 'cooler', 'normalization': 'ICE',
             'weights': {'weight': dict(balance, converged=True)},
             'balance_parameters': balance,
             'converted_from': {'object_id': obj.object_id, 'sha256': obj.facts.get('content_hash'), 'bin_size': resolution},
             'converter': {'tool': 'hictk', 'version': hictk, 'balance_tool': 'cooler', 'balance_version': cooler_version,
                           'image': ctx.container.registration, 'image_digest': ctx.container.digest},
             **{k: obj.facts[k] for k in LINEAGE if k in obj.facts}}
    write_json(ctx, 'conversion.json', {'hictk': hictk, 'cooler': cooler_version, 'weight_attrs': balance,
                                        'carried': CARRIED if written else None, 'hic_lists': listed, 'dropped': copied})
    settings = {'hictk convert vectors': {'copied': copied, 'dropped': copied, 'carried_as': CARRIED if written else None},
                'cooler balance parameters used': balance}
    return output('matrix', cool, facts=facts,
                  stats={'sum': int(clr.info['sum']), 'n_bins': int(clr.info['nbins']), 'settings': settings,
                         'hictk': hictk, 'cooler': cooler_version, 'copied_vectors': copied, 'juicer_kr_mult': bool(written)})
