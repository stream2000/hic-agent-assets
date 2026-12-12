"""Measures that join two kinds of objects (joined_inputs) read them on the chromosomes every input covers
(_hic.joined_chroms): a table a call made covers the chromosomes that call read (job input_chroms, one scope per job),
a given file every chromosome; chromosome names compare as the overlaps compare them (chr1 and 1 are one).
anchor_overlap with boundaries read on the autosomes and loops on the autosomes and X leaves the X loops out, says so
in the facts and in the share row's chroms_left_out (with no scope given, an X loop counts as at no boundary, as
before); reference_loops makes, matches and cuts its set on the chromosomes every list and the domains were read on
(a target loop where the reference did not read is not specific; the corner share counts the comparable loops only);
site_pair_contacts reads its sites' bin share on the chromosomes the sites' call read; domain_strength and
domain_rescaled_pileup read the map on the chromosomes the domains' call read; Arrowhead's corner rule counts the
loop domains among the domains on the chromosomes the loops' call read; joined_chroms_of narrows a measure's own
chromosome list."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _fixture import job, parameters, result_table, toy
from _hic import joined_chroms, joined_chroms_of

root = Path(sys.argv[1])
loops = root / 'loops.bedpe'
loops.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\n'
                 'chr2\t1000\t2000\tchr2\t50000\t51000\n'
                 'chrX\t1000\t2000\tchrX\t50000\t51000\n')
sites = root / 'sites.bed'
sites.write_text('chr1\t1500\t1600\nchr2\t9000\t9100\n')
scope = {'loops': {'': {'chroms': 'all_nuclear', 'read': ['chr1', 'chr2', 'chrX']}},
         'sites': {'bounds': {'chroms': 'autosomes', 'read': ['chr1', 'chr2']}}}

# anchor_overlap: the boundaries hold no X (read on the autosomes); with the scope the X loop is left out, without
# it the X loop counts as at no boundary (loops_at_sites); the boundaries' share is the same either way
p = parameters('anchor_overlap')
for direction, n_col, counts, shares in (('sites_at_anchors', 'n_sites', (2, 2), (1 / 2, 1 / 2)),
                                         ('loops_at_sites', 'n_loops', (3, 2), (1 / 3, 1 / 2))):
    plain = job(root / f'plain-{direction}', 'anchor_overlap.py', {'sites': {'bounds': str(sites)}, 'loops': str(loops)},
                {**p, 'direction': direction})
    joined = job(root / f'joined-{direction}', 'anchor_overlap.py', {'sites': {'bounds': str(sites)}, 'loops': str(loops)},
                 {**p, 'direction': direction}, input_chroms=scope)
    a, b = result_table(plain, 'shares').iloc[0], result_table(joined, 'shares').iloc[0]
    assert (a[n_col], b[n_col]) == counts, (direction, a[n_col], b[n_col])
    assert np.allclose([a.share, b.share], shares), (direction, a.share, b.share)
    assert 'joined_chroms' not in plain['facts']
    said = joined['facts']['joined_chroms']
    assert said.startswith('read on the chromosomes every joined input covers: chrX left out') and \
        "sites bounds's chroms is autosomes" in said and 'loops' not in said.split('(')[1], said
    assert joined['facts']['objects_left_out'] == {'loops given': 1}, joined['facts']
    # the share row says which of its own items were left out (empty when none: the boundaries lost no site)
    assert result_table(joined, 'shares').fillna('').chroms_left_out.iloc[0] == (
        "chrX 1 loops left out (sites bounds's chroms is autosomes)" if direction == 'loops_at_sites' else ''), direction
    assert result_table(plain, 'shares').fillna('').chroms_left_out.iloc[0] == ''

# names spelled differently on the two sides are one chromosome: sites in a BED on 1, loops on chr1 and chrX read on
# those two; the sites are kept (as with no scope: 1 of 2 at an anchor), and no chromosome is said left out
bare_sites = root / 'bare.bed'
bare_sites.write_text('1\t1500\t1600\n1\t9000\t9100\n')
bare_loops = root / 'loops-1x.bedpe'
bare_loops.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\nchrX\t1000\t2000\tchrX\t50000\t51000\n')
for name, given in (('plain', None), ('scoped', {'loops': {'': {'chroms': 'all_nuclear', 'read': ['chr1', 'chrX']}}})):
    res = job(root / f'bare-{name}', 'anchor_overlap.py', {'sites': {'bounds': str(bare_sites)}, 'loops': str(bare_loops)},
              {**p, 'direction': 'sites_at_anchors'}, **({'input_chroms': given} if given else {}))
    row = result_table(res, 'shares').iloc[0]
    assert (row.n_sites, row.n_at_anchor) == (2, 1), (name, row.n_sites, row.n_at_anchor)
    assert 'joined_chroms' not in res['facts'] and 'objects_left_out' not in res['facts'], (name, res['facts'])

# the scopes differ but every object sits on the common chromosome: the shares are as without them, and the facts
# still say which chromosome one input read and the other did not
one = root / 'loops-chr1.bedpe'
one.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\n')
res = job(root / 'scope-only', 'anchor_overlap.py', {'sites': {'bounds': str(sites)}, 'loops': str(one)},
          {**p, 'direction': 'loops_at_sites'},
          input_chroms={'loops': {'': {'chroms': 'all_nuclear', 'read': ['chr1', 'chr2', 'chrX']}},
                        'sites': {'bounds': {'chroms': None, 'read': ['chr1', 'chr2']}}})
assert res['facts']['joined_chroms'] == ('read on the chromosomes every joined input covers: chrX left out (sites bounds '
                                         'read chr1, chr2)') and 'objects_left_out' not in res['facts'], res['facts']

# Exact membership controls the subset test. Overlap counts each site once, even with two hits, and excludes touches.
background = root / 'background.bed'
background.write_text('chr1\t1500\t1600\nchr2\t9001\t9005\nchr2\t9050\t9060\n')
other = root / 'other.bed'
other.write_text(sites.read_text() + 'chr2\t9060\t9100\n')
res = job(root / 'membership', 'anchor_overlap.py',
          {'sites': {'class': str(other), 'all': str(background)}, 'loops': str(loops)}, {**p, 'against': 'all'})
assert 'exact coordinates 1/3, overlap of at least 1 bp 2/3' in res['facts']['on_these_data'][0], res['facts']
assert '1 shared left out' in result_table(res, 'tests').comparison.iloc[0]
other_loops = root / 'other.bedpe'
other_loops.write_text('chr1\t1500\t2500\tchr1\t50500\t51500\nchr2\t1000\t2000\tchr2\t51000\t52000\n')
res = job(root / 'loop-membership', 'anchor_overlap.py',
          {'sites': {'bounds': str(sites)}, 'loops': {'a': str(other_loops), 'b': str(loops)}},
          {**p, 'direction': 'loops_at_sites', 'against': 'b'})
assert 'exact coordinates 0/2, overlap of at least 1 bp 1/2' in res['facts']['on_these_data'][0], res['facts']

# reference_loops: the calls' chromosomes recorded; domains read on chr1 only leave the chr2 and X loops out (said)
domains = root / 'domains.bed'
domains.write_text('chr1\t1000\t51000\n')
p = parameters('reference_loops', set='union', match_tolerance_bp=0)
calls = {'a': str(loops)}
made = {'calls': {'a': {'chroms': 'all_nuclear', 'read': ['chr1', 'chr2', 'chrX']}}}
res = job(root / 'ref', 'reference_loops.py', {'calls': calls}, p, input_chroms=made)
assert res['facts']['chroms'] == ['chr1', 'chr2', 'chrX'] and 'joined_chroms' not in res['facts'], res['facts']
res = job(root / 'ref-domains', 'reference_loops.py', {'calls': calls, 'domains': str(domains)}, p,
          input_chroms={**made, 'domains': {'': {'chroms': None, 'read': ['chr1']}}})
assert res['facts']['chroms'] == ['chr1'], res['facts']
assert res['facts']['joined_chroms'] == ('read on the chromosomes every joined input covers: chr2, chrX left out '
                                         '(domains read chr1)'), res['facts']
assert res['facts']['objects_left_out'] == {'calls a': 2}, res['facts']
assert len(result_table(res, 'loops')) == 1
# the corner share counts the loops the domains could be compared with: 1 of 1, not 1 of 3
assert res['facts']['loop_domains']['n_loops_before'] == 1, res['facts']['loop_domains']
assert result_table(res, 'summary').chroms_left_out.iloc[0] == 'chr2 1, chrX 1 calls left out (domains read chr1)'

# specific: the target read chr1 and X, the reference chr1 only, the domains (a given file) on both. The X loop is
# not specific (the reference did not look there) and the X domain is not a corner to compare: one loop, one domain
two = root / 'loops-x.bedpe'
two.write_text('chr1\t1000\t2000\tchr1\t50000\t51000\nchrX\t1000\t2000\tchrX\t50000\t51000\n')
ref_list = root / 'loops-ref.bedpe'
ref_list.write_text('chr1\t90000\t91000\tchr1\t150000\t151000\n')
both = root / 'domains-x.bed'
both.write_text('chr1\t1000\t51000\nchrX\t1000\t51000\n')
scopes = {'calls': {'KO': {'chroms': 'all_nuclear', 'read': ['chr1', 'chrX']}, 'WT': {'chroms': 'autosomes', 'read': ['chr1']}}}
for name, ins in (('specific', {}), ('specific-domains', {'domains': str(both)})):
    res = job(root / name, 'reference_loops.py', {'calls': {'WT': str(ref_list), 'KO': str(two)}, **ins},
              dict(p, set='specific', reference='WT'), input_chroms=scopes)
    got = result_table(res, 'loops')
    assert list(got.chrom1) == ['chr1'], (name, got)
    assert res['facts']['objects_left_out'] == {'calls KO': 1, **({'domains': 1} if ins else {})}, res['facts']
    assert "chrX left out (calls WT's chroms is autosomes)" in res['facts']['joined_chroms'], res['facts']
    if ins:
        assert res['facts']['loop_domains']['n_loops_before'] == 1 and len(result_table(res, 'domains')) == 1, res['facts']
assert 'chroms' not in job(root / 'ref-given', 'reference_loops.py', {'calls': calls}, p)['facts']

# site_pair_contacts: the sites' call read chr1 of a chr1 + chrX map; the sites' bin share counts chr1's bins only
# (2 of 24, not 2 of 48), and the summary row says chrX was left out
toy(root / 'two.cool', ('chr1', 'chrX'))
pair_sites = root / 'pair-sites.bed'
pair_sites.write_text('chr1\t3500\t3600\nchr1\t12500\t12600\n')
sp = parameters('site_pair_contacts', resolution=1000, flank=2000, min_distance=2000, max_distance=12000,
                shift_controls=0, distance_classes=0)
for name, given, share, said in (('plain', None, 2 / 48, ''), ('scoped', {'sites': {'': {'chroms': None, 'read': ['chr1']}}},
                                                              2 / 24, 'chrX left out (sites read chr1)')):
    res = job(root / f'sp-{name}', 'site_pairs.py', {'maps': [{'label': 'A', 'path': str(root / 'two.cool'), 'group': 'a'}],
                                                    'sites': str(pair_sites)}, {**sp, 'chroms': 'all'},
              **({'input_chroms': given} if given else {}))
    row = result_table(res, 'summary').fillna('').iloc[0]
    assert np.isclose(row.site_bin_share, share) and row.chroms_left_out == said, (name, row.site_bin_share, row.chroms_left_out)
    assert row.n_pairs == 1, (name, row.n_pairs)

# domain_strength and domain_rescaled_pileup: domains on chr1 and chrX of a chr1 + chrX map, the domains' call read
# chr1 only (as a chrX-less call): the map is read on chr1, the summary row says chrX was left out; a given domain
# file (no scope) keeps both
dom_bed = root / 'two-domains.bed'
dom_bed.write_text(''.join(f'{c}\t{s * 1000}\t{(s + 6) * 1000}\n' for c in ('chr1', 'chrX') for s in (3, 9, 15)))
for measure, recipe, extra in (('domain_strength', 'domain_strength.py', {}),
                               ('domain_rescaled_pileup', 'domain_pileup.py', {'rescale_flank': 1,
                                                                               'pileup_expected': 'cis_expected'})):
    dp = parameters(measure, resolution=1000, chroms=['chr1', 'chrX'], view='chrom', **extra)
    for name, given, n, said in (('plain', None, 6, ''), ('scoped', {'domains': {'': {'chroms': None, 'read': ['chr1']}}},
                                                          3, 'chrX left out (domains read chr1)')):
        res = job(root / f'{measure}-{name}', recipe, {'map': str(root / 'two.cool'), 'domains': str(dom_bed)}, dp,
                  **({'input_chroms': given} if given else {}))
        row = result_table(res, 'summary').fillna('').iloc[0]
        assert (int(row.n_domains), row.chroms_left_out) == (n, said), (measure, name, row.n_domains, row.chroms_left_out)
        assert res['facts']['chroms'] == (['chr1', 'chrX'] if given is None else ['chr1']), (measure, res['facts'])
        assert ('parts' in res['tables']) == (given is None), (measure, name, res['tables'])

        if measure == 'domain_rescaled_pileup':
            matrix = result_table(res, 'pileup').pivot(index='row', columns='col', values='value').to_numpy()
            inside = np.nanmean(matrix[33:66, 33:66])
            flank = np.nanmean([matrix[:33, 33:66], matrix[33:66, 66:]])
            assert np.isclose(row.domain_over_flank, inside / flank), row

# Arrowhead's corner rule: domains on chr1 and chrX, loops called on chr1 only (one at the first chr1 domain's
# corner): the chrX domains are left out of the fraction (1 of 3, not 1 of 6), their loop columns empty
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'recipes'))
import arrowhead  # noqa: E402
dom = pd.DataFrame([(c, s * 10_000, (s + 6) * 10_000) for c in ('chr1', 'chrX') for s in (3, 9, 15)],
                   columns=['chrom', 'start', 'end'])
corner_loop = pd.DataFrame([('chr1', 30_000, 35_000, 'chr1', 85_000, 90_000)],
                           columns=['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'])
for name, given, frac, left in (('plain', {}, 1 / 6, ''),
                                ('scoped', {'input_chroms': {'loops': {'': {'chroms': 'autosomes', 'read': ['chr1']}}}},
                                 1 / 3, "chrX 3 domains left out (loops's chroms is autosomes)")):
    d = dom.copy()
    corner, joined, counts = arrowhead.corner_rule(d, corner_loop.copy(), given, 20_000, 0.2)
    assert len(corner) == 1 and counts['n_loop_domains'] == 1, (name, corner, counts)
    assert np.isclose(counts['loop_domain_fraction'], frac) and counts['chroms_left_out'] == left, (name, counts)
    assert d.n_corner_loops.isna().sum() == (3 if given else 0) and d.loop_domain.isna().sum() == (3 if given else 0), d
    assert ('joined_chroms' in joined) == bool(given), joined

# the helper alone: no scope keeps every object; a pair counts only with both anchors covered
masks, facts = joined_chroms({}, {'x': pd.Series(['chr1', 'chrY'])})
assert masks['x'].all() and facts == {}
job_ = {'input_chroms': {'a': {'': {'chroms': 'autosomes', 'read': ['chr1', 'chr2']}}}}
masks, facts = joined_chroms(job_, {'pairs': (np.array(['chr1', 'chr1']), np.array(['chr1', 'chrX']))})
assert list(masks['pairs']) == [True, False] and facts['objects_left_out'] == {'pairs': 1}
assert joined_chroms_of(job_, ['chr1', 'chr2', 'chrX']) == (
    ['chr1', 'chr2'], {'joined_chroms': "read on the chromosomes every joined input covers: chrX left out (a's chroms "
                                        "is autosomes)"})
assert joined_chroms_of({}, ['chr1', 'chrX']) == (['chr1', 'chrX'], {})
print('ok')

# A per-sample domain result supplies every table. An interval shared by samples still counts once.
more_domains = root / 'more-domains.bed'
more_domains.write_text('chr1\t1000\t51000\nchr2\t1000\t51000\n')
domain_result = [
    {'label': 'A', 'group': 'A', 'path': str(domains)},
    {'label': 'B', 'group': 'B', 'path': str(more_domains)},
]
res = job(root / 'ref-domain-result', 'reference_loops.py', {'calls': calls, 'domains': domain_result}, p)
assert result_table(res, 'loops').chrom1.tolist() == ['chr1', 'chr2'], res
assert len(result_table(res, 'pairs')) == 2, res
