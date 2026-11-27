"""hic_to_cool: one sample's .hic at one bin size as a cooler, so the cooler-based recipes can read it (carried over from
the core set's hic_to_cooler operator at tag compile-final-20261126, engine dependencies removed).

Inputs: hic (the .hic path). Params: resolution, normalization (ICE | juicer | raw).

Steps, in the custardpy-3.6.1 image:
1. hictk convert -r <bin> -t 2 <hic> converted.cool. hictk copies every normalization vector of the .hic as a bins column
   (KR, VC, VC_SQRT, SCALE, GW_*, INTER_*); cooler reads only KR/VC/VC_SQRT as divisive, so a copied vector used as
   balance='GW_KR' would be applied the wrong way round. The copied columns are therefore removed, and the SCALE, KR,
   GW_KR and VC vectors are carried as multiplicative reciprocals: juicer_scale_mult = 1/SCALE, juicer_kr_mult = 1/KR,
   juicer_gw_kr_mult = 1/GW_KR, juicer_vc_mult = 1/VC (NaN where the vector is 0 or NaN). balance=<that column>
   reproduces Juicer's normalized counts.
2. ICE mode (default): cooler balance with its defaults (genome-wide, mad-max 5, min-nnz 10, ignore-diags 2, tol 1e-5,
   200 iterations, store_final) into `weight`, with the chunks mapped in submission order so the weights are the same
   bits on every run and at any number of processes (cooler balance -p N sums chunks in completion order). The fit
   reads an uncompressed working copy of the pixels (the same weights bit for bit; a cis-only retry reads a copy with
   the cis pixels only).
juicer and raw modes stop after step 1 (no `weight` column)."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cooler
import h5py
import numpy as np

from _hic import HICTK, Timer, balance_copy, nonconverged_chroms, read_job, write_result

COORDINATES = ('chrom', 'start', 'end')
CARRIED = {'SCALE': 'juicer_scale_mult', 'KR': 'juicer_kr_mult', 'GW_KR': 'juicer_gw_kr_mult', 'VC': 'juicer_vc_mult'}
BALANCE = dict(cis_only=False, trans_only=False, ignore_diags=2, mad_max=5, min_nnz=10, min_count=0, tol=1e-5,
               rescale_marginals=True, use_lock=False)
MAX_ITERS = 200
CHUNKSIZE = 10_000_000


def reciprocal(vector):
    vector = np.asarray(vector, dtype='float64')
    good = np.isfinite(vector) & (vector > 0)
    out = np.full(vector.shape, np.nan)
    out[good] = 1.0 / vector[good]
    return out


def balance(path, nproc, cis_only=False):
    """cooler balance into `weight`, fitted on an uncompressed working copy (_hic.balance_copy: the same weights, without
    decompressing every pixel on each of up to 200 passes)."""
    clr = cooler.Cooler(path)
    kwargs = dict(BALANCE, cis_only=cis_only, max_iters=MAX_ITERS, chunksize=CHUNKSIZE)
    print(('Cis-only' if cis_only else 'Genome-wide') + f' ICE of the converted map, up to {MAX_ITERS} iterations.',
          flush=True)
    result = balance_copy(clr, nproc, 'weight', **kwargs)
    with h5py.File(path, 'r+') as handle:
        stored = handle['bins/weight'].attrs
        stored['max_iters'] = MAX_ITERS
    return result


def _weight_state(cool):
    with h5py.File(cool, 'r') as handle:
        w = handle['bins/weight']
        attrs = {k: (v.item() if np.ndim(v) == 0 and hasattr(v, 'item') else (v.tolist() if hasattr(v, 'tolist') else v)) for k, v in w.attrs.items()}
        values = w[...]
        return attrs, int(np.count_nonzero(np.isfinite(values) & (values > 0)))


def _readable(cool):
    """None when every dataset of the cooler decompresses, else the first error (a check of the written file)."""
    try:
        with h5py.File(cool, 'r') as handle:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.size:
                    obj[...] if obj.size < 5_000_000 else obj[:1000]
            handle.visititems(visit)
        cooler.Cooler(str(cool)).bins()[:1]
    except (OSError, KeyError, ValueError) as exc:
        return f'{type(exc).__name__}: {exc}'
    return None


def convert(hic, res, cool, tmp):
    """Convert at most twice, publishing only a readable cooler and keeping each converter log."""
    log_dir = Path(tempfile.mkdtemp(prefix='hictk-', dir=tmp))
    failures = []
    for attempt in (1, 2):
        log = log_dir / f'attempt-{attempt}.log'
        with tempfile.TemporaryDirectory(prefix='convert-', dir=cool.parent) as stage:
            candidate = Path(stage) / cool.name
            # hictk 2.2.0 requires at least two threads for convert.
            command = [HICTK, 'convert', '-r', str(res), '-t', '2', '--tmpdir', str(log_dir), hic, str(candidate)]
            with log.open('w') as stderr:
                completed = subprocess.run(command, stdout=stderr, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                details = log.read_text(errors='replace').strip().splitlines()
                failure = f'exit {completed.returncode}: ' + ' '.join(details[-6:])
            else:
                failure = _readable(candidate)
            if failure is None:
                candidate.replace(cool)
                return failures[0] if failures else None
            failures.append(f'attempt {attempt}: {failure} (converter log {log})')
    raise ValueError(f'hictk convert failed at {res} bp for {hic}: ' + ' | '.join(failures))


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    hic = job['inputs']['hic']
    res = int(p['resolution'])
    mode = p['normalization']
    if mode not in ('ICE', 'juicer', 'raw'):
        raise ValueError(f'normalization is ICE, juicer or raw, got {mode!r}')
    version = subprocess.run([HICTK, '--version'], capture_output=True, text=True).stdout.strip()
    import hictkpy
    listed = sorted(hictkpy.File(hic, res).avail_normalizations())
    cool = out / 'converted.cool'
    print(f'Converting {hic} at {res} bp (hictk convert).', flush=True)
    retry = convert(hic, res, cool, job['tmp'])
    copied = [c for c in cooler.Cooler(str(cool)).bins().columns if c not in COORDINATES]
    carried = {}
    with h5py.File(cool, 'r+') as handle:
        bins = handle['bins']
        for norm, column in CARRIED.items():
            if norm in listed and mode != 'raw':
                if norm not in copied:
                    raise ValueError(f'the .hic lists {norm} at {res} bp but hictk convert did not copy it (copied {copied})')
                ds = bins.create_dataset(column, data=reciprocal(bins[norm][...]), compression='gzip', compression_opts=6)
                ds.attrs['convention'] = 'multiplicative: balanced = raw * v_i * v_j'
                ds.attrs['derived_from'] = f'Juicer {norm} vector, 1/{norm}'
                carried[norm] = column
        for name in copied:
            del bins[name]
    facts = {'resolution': res, 'normalization': mode, 'hic_lists': listed, 'copied_and_removed': copied,
             'carried': carried, 'hictk': version, 'cooler': cooler.__version__}
    notes = []
    if retry:
        facts['conversion_retry'] = retry
        notes.append(f'The first hictk conversion failed ({retry}). The retry used 2 threads and produced a readable cooler.')
    if mode == 'ICE':
        nproc = max(1, int(job.get('nproc', 1)))
        balance(str(cool), nproc)
        attrs, finite = _weight_state(cool)
        if not finite or not np.all(attrs.get('converged', False)):
            ice_reason = 'did not converge' if finite else 'gave no positive finite weights'
            with h5py.File(cool, 'r+') as handle:
                handle.move('bins/weight', 'bins/genomewide_ice')
            balance(str(cool), nproc, cis_only=True)
            cis_attrs, cis_finite = _weight_state(cool)
            if cis_finite:
                attrs, finite = cis_attrs, cis_finite
                notes.append(f'Genome-wide ICE {ice_reason} in {MAX_ITERS} iterations at {res} bp. '
                             'Weights come from a per-chromosome cis ICE retry. '
                             'Balanced trans readings require a genome-wide weight.')
                facts['genome_wide_balance'] = f'{ice_reason}; replaced by cis-only'
                with h5py.File(cool, 'r+') as handle:
                    del handle['bins/genomewide_ice']
            else:
                notes.append(f'Genome-wide ICE {ice_reason} in {MAX_ITERS} iterations at {res} bp. '
                             'The cis-only retry gave no positive finite weights. Genome-wide weights were kept.')
                facts['genome_wide_balance'] = f'{ice_reason}; cis-only had no usable weights'
                with h5py.File(cool, 'r+') as handle:
                    del handle['bins/weight']
                    handle.move('bins/genomewide_ice', 'bins/weight')
        if not finite:
            notes.append(f'ICE gave no positive finite weights at {res} bp. Raw counts and any carried Juicer columns '
                         'remain available.')
        facts['weight'] = {k: attrs.get(k) for k in ('converged', 'ignore_diags', 'mad_max', 'min_nnz', 'min_count', 'tol',
                                                     'cis_only', 'max_iters')}
        bad = nonconverged_chroms(cooler.Cooler(str(cool)), attrs)
        facts['ice_nonconverged_chromosomes'] = bad
        if bad:
            scope = 'cis-only' if attrs.get('cis_only') else 'genome-wide'
            notes.append(f'ICE balancing ({scope}) did not converge in {MAX_ITERS} iterations at {res} bp on '
                         + ', '.join(bad) + '. The final weights were kept (cooler store_final).')
    clr = cooler.Cooler(str(cool))
    facts.update(contacts=int(clr.info['sum']), bins=int(clr.info['nbins']), seconds=timer.seconds())
    (out / 'conversion.json').write_text(json.dumps(facts, indent=1, default=str))
    if carried:
        notes.append('Juicer vectors carried as weight columns: ' + ', '.join(f'{v} = 1/{k}' for k, v in carried.items())
                     + ' (give weight=<column> to read the stored normalization)')
    write_result(job, files={'cool': cool, 'conversion': out / 'conversion.json'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
