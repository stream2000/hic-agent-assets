"""hic_to_cool: one sample's .hic at one bin size as a cooler, so the cooler-based recipes can read it.

Inputs: hic (the .hic path). Params: resolution, normalization (juicer | ICE | raw; juicer by default).

Steps, in the custardpy-3.6.1 image:
1. hictk convert -r <bin> -t 2 <hic> converted.cool. hictk copies every normalization vector of the .hic as a bins column
   (KR, VC, VC_SQRT, SCALE, GW_*, INTER_*); cooler reads only KR/VC/VC_SQRT as divisive, so a copied vector used as
   balance='GW_KR' would be applied the wrong way round. The copied columns are therefore removed, and the SCALE, KR,
   GW_KR and VC vectors are carried as multiplicative reciprocals: juicer_scale_mult = 1/SCALE, juicer_kr_mult = 1/KR,
   juicer_gw_kr_mult = 1/GW_KR, juicer_vc_mult = 1/VC (NaN where the vector is 0 or NaN). balance=<that column>
   reproduces Juicer's normalized counts.
2. ICE mode: the set's one ICE plan (_hic.fit_weights, as map_weights recovers a map) into `weight`: cooler
   balance with its defaults (genome-wide, mad-max 5, min-nnz 10, ignore-diags 2, tol 1e-5, 200 iterations,
   store_final); if that does not converge, genome-wide with the contigs outside the nuclear chromosomes masked and up to
   1000 iterations; then per chromosome (cis-only). The chunks are mapped in submission order so the weights are the
   same bits on every run and at any number of processes (cooler balance -p N sums chunks in completion order).
juicer and raw modes stop after step 1 (no `weight` column)."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cooler
import h5py
import numpy as np

from _hic import HICTK, Timer, fit_weights, nonconverged_chroms, read_job, select_chroms, weight_attrs, write_result

COORDINATES = ('chrom', 'start', 'end')
CARRIED = {'SCALE': 'juicer_scale_mult', 'KR': 'juicer_kr_mult', 'GW_KR': 'juicer_gw_kr_mult', 'VC': 'juicer_vc_mult'}
def reciprocal(vector):
    vector = np.asarray(vector, dtype='float64')
    good = np.isfinite(vector) & (vector > 0)
    out = np.full(vector.shape, np.nan)
    out[good] = 1.0 / vector[good]
    return out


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
    """Convert once and publish the cooler only when every dataset reads back; otherwise fail with the converter log."""
    log_dir = Path(tempfile.mkdtemp(prefix='hictk-', dir=tmp))
    log = log_dir / 'convert.log'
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
        if failure is not None:
            raise ValueError(f'hictk convert failed at {res} bp for {hic}: {failure} (converter log {log})')
        candidate.replace(cool)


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
    convert(hic, res, cool, job['tmp'])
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
    if mode == 'ICE':
        clr = cooler.Cooler(str(cool))
        usable, fit, fit_notes = fit_weights(cool, 'weight', select_chroms(clr, 'all'), max(1, int(job.get('nproc', 1))),
                                             reason='converted map')
        notes += fit_notes
        if fit['scope'] == 'cis-only':
            # read by hicrun (a .hic read cis-only is named on the card)
            facts['genome_wide_balance'] = f"{fit.get('cis_fallback', 'did not converge')}; replaced by cis-only"
        if not usable:
            notes.append(f'ICE gave no positive finite weights at {res} bp. Raw counts and any carried Juicer columns '
                         'remain available.')
        attrs = weight_attrs(cooler.Cooler(str(cool)), 'weight')
        facts['weight'] = {k: attrs.get(k) for k in ('converged', 'ignore_diags', 'mad_max', 'min_nnz', 'min_count', 'tol',
                                                     'cis_only', 'max_iters')}
        facts['balance'] = fit
        bad = nonconverged_chroms(cooler.Cooler(str(cool)), attrs)
        facts['ice_nonconverged_chromosomes'] = bad
        if bad:
            notes.append(f"ICE balancing ({fit['scope']}) did not converge in {fit['attempts'][-1]['max_iters']} "
                         f'iterations at {res} bp on ' + ', '.join(bad) + '. The final weights were kept (cooler '
                         'store_final).')
    clr = cooler.Cooler(str(cool))
    facts.update(contacts=int(clr.info['sum']), bins=int(clr.info['nbins']), seconds=timer.seconds())
    (out / 'conversion.json').write_text(json.dumps(facts, indent=1, default=str))
    if carried:
        notes.append('Juicer vectors carried as weight columns: ' + ', '.join(f'{v} = 1/{k}' for k, v in carried.items())
                     + ' (give weight=<column> to read the stored normalization)')
    write_result(job, files={'cool': cool, 'conversion': out / 'conversion.json'}, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
