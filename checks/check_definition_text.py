"""Definition text that says what a reading answers and what a file must be. Reads YAML, and reads four
tiny gene files with recipes/_genes.py to show the named formats are the ones it reads.

- Gene inputs (class): every measure input or query parameter named `genes` names the formats the gene reader
  (recipes/_genes.py read_genes) takes: GTF or GFF3, or a tab-separated table (.tsv, .txt, .bed) with a header or a
  headerless BED6/BED12, with the strand. "GTF/GFF or gene table" sent agents to the source.
- Three comparisons of a set (compartment_edge_proximity, anchor_overlap): read_first says what each comparison
  answers (against chance or all sites, against a negative control, against the other sets of the same rule), and
  compartment_edge_proximity's negative_control source says what a set above the control means, not "say more than
  that".
- The rescaled block (adjacent_domain_contacts, domain_rescaled_pileup): the main reading names
  domain_rescaled_pileup flank_oe with the choices it differs in (flank of the domain's own length, one grid, mean of
  O/E against Bonev 2017's log O/E), not a bare pointer; flank_oe says the same against adjacent_domain_contacts.
"""
import glob
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
load = lambda rel: yaml.safe_load((root / rel).read_text())
bad = []

# gene inputs: every one names the formats; none is the vague "GTF/GFF or gene table"
FORMATS = ('GTF or GFF3', '.tsv, .txt or .bed', 'BED6', 'strand')
seen = 0
for f in sorted(glob.glob(str(root / 'measures' / '*.yaml'))) + sorted(glob.glob(str(root / 'queries' / '*.yaml'))):
    spec = yaml.safe_load(open(f)) or {}
    texts = [(spec.get('inputs') or {}).get('genes'), ((spec.get('parameters') or {}).get('genes') or {}).get('source')
             if 'queries' in f else None]
    for text in [t for t in texts if t]:
        seen += 1
        missing = [w for w in FORMATS if w not in text]
        if missing or 'GTF/GFF or gene' in text:
            bad.append(f'{Path(f).name}: genes does not name the gene formats (missing {missing}): {text[:120]}')
assert seen >= 8, f'only {seen} genes inputs found: the scan lost them'

# negative case for the gene lint: the vague wording is refused by the same test
vague = "optional: a GTF/GFF or gene table; axis=genes chooses and signs the vector"
assert [w for w in FORMATS if w not in vague], 'the gene lint would accept the vague wording'

# the formats named are the ones read_genes reads: a GTF, a headed TSV, a headerless BED6 and BED12 (gzipped too),
# each giving the TSS from the strand (a + gene's start, a - gene's end - 1, 0-based)
import gzip  # noqa: E402
sys.path.insert(0, str(root / 'recipes'))
from _genes import read_genes  # noqa: E402
work = Path(sys.argv[1])
gtf = ('chr1\tx\tgene\t101\t200\t.\t+\t.\tgene_id "g1"; gene_name "A";\n'
       'chr1\tx\tgene\t301\t400\t.\t-\t.\tgene_id "g2"; gene_name "B";\n')
bed6 = 'chr1\t100\t200\tg1\t0\t+\nchr1\t300\t400\tg2\t0\t-\n'
files = {'genes.gtf': gtf, 'genes.tsv': 'chrom\tstart\tend\tstrand\tgene_id\n' + bed6.replace('\tg1\t0', '').replace(
    '\tg2\t0', '').replace('+\n', '+\tg1\n').replace('-\n', '-\tg2\n'), 'genes.bed': bed6,
    'genes12.bed': ''.join(line + '\t100\t200\t0\t1\t100,\t0,\n' for line in bed6.splitlines())}
for name, text in files.items():
    (work / name).write_text(text)
    with gzip.open(work / (name + '.gz'), 'wt') as h:
        h.write(text)
    for path in (work / name, work / (name + '.gz')):
        g = read_genes(path)
        assert g.tss.tolist() == [100, 399] and g.strand.tolist() == ['+', '-'], (path.name, g.to_dict('list'))

# three comparisons of a set
edge = load('measures/compartment_edge_proximity.yaml')
first = ' '.join(edge['read_first'])
for w in ('Three comparisons answer three questions', 'against negative_control', 'selected by the same rule'):
    if w not in first:
        bad.append(f'compartment_edge_proximity read_first lacks "{w}"')
nc = edge['parameters']['negative_control']['source']
if 'say more than that' in nc or 'more than the screen' not in nc:
    bad.append(f'compartment_edge_proximity negative_control source: {nc[-160:]}')
anchor = ' '.join(load('measures/anchor_overlap.yaml')['read_first'])
for w in ('Three comparisons answer three questions', 'against all sites', 'negative-control set', 'the same rule'):
    if w not in anchor:
        bad.append(f'anchor_overlap read_first lacks "{w}"')

# the rescaled block, both pages
adj = load('measures/adjacent_domain_contacts.yaml')['readings']['main']['answers']
for w in ('domain_rescaled_pileup flank_oe', 'rescale_flank', 'one grid', 'Bonev 2017 averages log O/E'):
    if w not in adj:
        bad.append(f'adjacent_domain_contacts main answers lack "{w}"')
if adj.rstrip().endswith('for the rescaled aggregate of domains and their flanks'):
    bad.append('adjacent_domain_contacts main answers end on the bare pointer to domain_rescaled_pileup')
flank = next(b for b in load('measures/domain_rescaled_pileup.yaml')['readings']['beside'] if b['column'] == 'flank_oe')
for w in ('Against adjacent_domain_contacts', 'one domain length', 'log O/E'):
    if w not in flank['answers']:
        bad.append(f'domain_rescaled_pileup flank_oe answers lack "{w}"')

# the O/E text names the expected of both models, not T_i T_j / 2N alone
cpe = load('measures/chromosome_pair_enrichment.yaml')
for where, text in (('says', cpe['says']), ('pairs expected column', cpe['outputs']['pairs']['columns']['expected'])):
    if 'quasi' not in text or 'T_i T_j / 2N' not in text:
        bad.append(f'chromosome_pair_enrichment {where} does not name the expected of both models')

if bad:
    print('\n'.join(bad))
    sys.exit(1)
print(f'ok: {seen} genes inputs name their formats; set comparisons and the rescaled block say what they answer')
