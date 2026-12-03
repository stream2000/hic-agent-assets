"""compartment_split_half: the two halves add up to the source's cis counts pixel by pixel and hold about half each;
the same seed gives the same halves; each half is balanced cis-only; the recipe writes the sign agreement, held-out and
in-sample strengths (the switches on both halves against chance: e1_concordance halves=, check_concordance_gates)."""
import importlib.util
import sys
from pathlib import Path

import cooler
import numpy as np
import pandas as pd

from _fixture import SET, gc_table, job, parameters, result_table, set_attrs, toy
from _hic import weight_attrs
from _corner import GENOME_SUMS, corner_product
from _split import sign_agreement, split_cis

# the body runs under main(): the two-process ICE below starts workers by spawn, which import this file again
def main():
    root = Path(sys.argv[1])
    src = toy(root / 'src.cool', chroms=('chr1', 'chr2', 'chr3'), scale=40)
    set_attrs(src, converged=True, cis_only=False, ignore_diags=1, min_nnz=0, mad_max=0)


    def pixels(clr, chrom):
        return clr.matrix(balance=False, as_pixels=True).fetch(chrom).set_index(['bin1_id', 'bin2_id'])['count']


    counts = split_cis(src, ['chr1', 'chr2', 'chr3'], 7, root / 'a1.cool', root / 'a2.cool')
    h1, h2 = cooler.Cooler(str(root / 'a1.cool')), cooler.Cooler(str(root / 'a2.cool'))
    for chrom in ('chr1', 'chr2', 'chr3'):
        s = pixels(src, chrom)
        total = pixels(h1, chrom).add(pixels(h2, chrom), fill_value=0).reindex(s.index, fill_value=0)
        assert (total.values == s.values).all(), chrom
        share = counts[chrom]['half1'] / counts[chrom]['source']
        assert 0.45 < share < 0.55, (chrom, share)
    assert h1.info['sum'] + h2.info['sum'] == sum(c['source'] for c in counts.values())
    again = split_cis(src, ['chr1', 'chr2', 'chr3'], 7, root / 'b1.cool', root / 'b2.cool')
    assert again == counts
    assert (cooler.Cooler(str(root / 'b1.cool')).pixels()[:]['count'].to_numpy() == h1.pixels()[:]['count'].to_numpy()).all()

    assert sign_agreement([1, -1, 2, np.nan, 0], [1, 1, 3, 1, 1]) == (2 / 3, 3)
    # the agreement two halves with these A shares give by chance, and Cohen's kappa beyond it
    spec = importlib.util.spec_from_file_location('sh', SET / 'recipes' / 'split_half.py')
    sh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sh)
    a_, b_ = pd.Series([1, 1, 1, -1, 1, -1, 1, 1.]), pd.Series([1, 1, -1, -1, 1, 1, 1, -1.])
    pe = 6 / 8 * 5 / 8 + 2 / 8 * 3 / 8
    chance, kappa = sh.chance_agreement(a_, b_)
    assert np.isclose(chance, pe) and np.isclose(kappa, (5 / 8 - pe) / (1 - pe)), (chance, kappa)

    gc = root / 'gc.parquet'
    gc_table(gc, src)
    p = parameters('compartment_split_half', chroms='all', resolution=1000, n_groups=4, corner_fraction=0.25)
    result = job(root / 'job', 'split_half.py', {'map': src.uri}, p, {'gc': str(gc)})
    split = pd.read_csv(result['tables']['split'], sep='\t').iloc[0]
    assert split.bins_compared > 0 and 0 <= split.sign_agreement <= 1, split
    assert 0 <= split.chance_agreement <= 1 and split.sign_kappa <= 1, split
    assert np.isclose(split.sign_kappa, (split.sign_agreement - split.chance_agreement) / (1 - split.chance_agreement)), split
    assert np.isfinite(split.heldout_strength) and np.isfinite(split.insample_strength), split
    # each held-out direction's per-chromosome corner sums (genome groups) add up to its strength: the blocks of the
    # interval
    chrom_sums = result_table(result, 'by_chrom')
    for d in ('1to2', '2to1'):
        total = chrom_sums[[f'{k}_{d}' for k in GENOME_SUMS]].sum().to_numpy()
        assert np.isclose(corner_product(total)[0], split[f'heldout_strength_{d}'], rtol=1e-5), (d, total)
    assert split.heldout_low <= split.heldout_strength <= split.heldout_high, split
    assert chrom_sums.heldout_strength.notna().all()
    assert split.contacts_half1 + split.contacts_half2 == sum(c['source'] for c in counts.values())
    # by_extent and by_distance: the row of the call's corner extent and the all-distance row are the split readings
    extent = pd.read_csv(result['tables']['by_extent'], sep='\t')
    assert list(extent.corner_bins) == [1, 2] and 0.25 in list(extent.corner_fraction), extent
    one = extent[extent.corner_fraction == 0.25].iloc[0]
    for col in ('heldout_strength', 'insample_strength'):
        assert np.isclose(one[col], split[col], rtol=1e-5), (col, one[col], split[col])
    distance = pd.read_csv(result['tables']['by_distance'], sep='\t')
    full = distance[distance.band == 'all'].iloc[0]
    assert np.isclose(full.heldout_strength, split.heldout_strength, rtol=1e-5), (full, split)
    assert len(distance) == 4, distance
    # a band with no pixel (this map has none beyond 1 Mb) has no held-out strength and says why
    far = distance[distance.band == '10Mb-'].iloc[0]
    assert np.isnan(far.heldout_strength) and 'AB_count 0' in far.not_evaluable, far
    assert not isinstance(full.not_evaluable, str), full
    for name in ('half1', 'half2'):
        attrs = weight_attrs(cooler.Cooler(result['files'][name]))
        assert attrs['cis_only'], attrs
    halves = pd.read_csv(result['tables']['halves'], sep='\t')
    assert {'E1_half1', 'E1_half2'} <= set(halves.columns)

    # the halves' saddle is read in compartment_strength's regions (saddle_view, here requested as arms), not in the
    # E1 regions (view, whole chromosomes): with an arms table each half's in-sample strength is compartment_strength
    # called on that half with its own E1
    arms = root / 'arms.tsv'
    arms.write_text('chrom\tstart\tend\tname\n' + ''.join(f'{c}\t0\t12000\t{c}_p\n{c}\t12000\t24000\t{c}_q\n'
                                                       for c in ('chr1', 'chr2', 'chr3')))
    p = parameters('compartment_split_half', chroms='autosomes', resolution=1000, n_groups=4, corner_fraction=0.25, saddle_view='arms')
    assert p['view'] == 'chrom' and p['saddle_view'] == 'arms', p
    armed = job(root / 'armed', 'split_half.py', {'map': src.uri}, p, {'gc': str(gc), 'arms': str(arms)})
    halves = pd.read_csv(armed['tables']['halves'], sep='\t')
    sp = parameters('compartment_strength', chroms='autosomes', resolution=1000, n_groups=4, corner_fraction=0.25,
                    classes='corners', view='arms')
    direct = []
    for h in (1, 2):
        track = root / f'track{h}.tsv'
        halves.rename(columns={f'E1_half{h}': 'E1'})[['chrom', 'start', 'end', 'E1']].to_csv(track, sep='\t', index=False)
        got = job(root / f'direct{h}', 'saddle.py', {'map': armed['files'][f'half{h}'], 'track': str(track)}, sp,
                  {'arms': str(arms)})
        assert set(result_table(got, 'by_chrom').n_regions) == {2}, result_table(got, 'by_chrom')
        direct.append(float(result_table(got, 'strength').iloc[0].strength_product))
    insample = pd.read_csv(armed['tables']['split'], sep='\t').iloc[0].insample_strength
    assert np.isclose(insample, np.mean(direct), rtol=1e-5), (insample, direct)

    print('split_half ok')

    # the halves are balanced with each chromosome's pixels in memory (_split._cis_fit); against cooler 0.9.3's own
    # cis-only fit (pixels read from disk at every pass) the weights and stats are the same bit for bit: several
    # chromosomes, several chunks per chromosome, diagonals ignored, the MAD and nonzero filters, one and two processes
    import shutil
    import cooler.balance as ice
    from _hic import balance_with
    from _split import _cis_fit, _in_memory_cis

    rng = np.random.default_rng(3)
    nb = 60
    bins = cooler.binnify(pd.Series({c: nb * 1000 for c in ('chr1', 'chr2', 'chr3')}), 1000)
    pix = []
    for k in range(3):
        for i in range(nb):
            for j in range(i, nb):
                c = rng.poisson(40 / (1 + j - i))
                if c and not (k == 1 and i in (5, 6)):
                    pix.append((k * nb + i, k * nb + j, c))
        pix.append((k * nb, ((k + 1) % 3) * nb + 3, 2) if k < 2 else (0, 2 * nb + 7, 3))
    pix = pd.DataFrame(sorted(pix), columns=['bin1_id', 'bin2_id', 'count'])
    cooler.create_cooler(str(root / 'ice_src.cool'), bins, pix, dtypes={'count': 'int32'})
    for nproc, settings in ((1, dict(ignore_diags=2, mad_max=5, min_nnz=10)), (2, dict(ignore_diags=1, mad_max=0, min_nnz=0)),
                            (1, dict(ignore_diags=2, mad_max=5, min_nnz=10, chunksize=97))):
        kw = dict(cis_only=True, max_iters=500, tol=1e-12, store=False, **settings)
        clr = cooler.Cooler(str(root / 'ice_src.cool'))
        want, want_stats = balance_with(clr, nproc, **kw)
        assert ice._balance_cisonly is not _cis_fit
        with _in_memory_cis():
            got, got_stats = balance_with(clr, nproc, **kw)
        assert ice._balance_cisonly is not _cis_fit           # restored
        np.testing.assert_array_equal(got, want)
        for key in ('converged', 'scale', 'var'):
            np.testing.assert_array_equal(np.asarray(got_stats[key]), np.asarray(want_stats[key]))
        assert np.isfinite(got).sum() > 100
    print('in-memory cis ICE ok')


if __name__ == '__main__':
    main()
