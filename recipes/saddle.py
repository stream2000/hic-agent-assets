"""compartment_strength: saddle, saddle strength and class contact means of one map (cooltools 0.7.0 expected_cis + saddle, one read per region).

Inputs: map (cooler URI); track: a table with chrom/start/end and the grouping column (an E1 track: the sample's own,
or a shared baseline so every sample is grouped by the same bins).
Params: chroms, view, weight, classes (corners | sign), n_groups, qrange, corner_fraction, min_diag, track_column,
distance_bands.

Which track. The grouping is named from the track's source, not given: a library job's table sits at
<measure>/<label>-<key>/out/ (the only part of it bound to this job). own = compartment_eigenvector of this sample;
baseline = one shared track: the E1 of another sample (a control's borrowed), or compartment_baseline pooled within one
condition (its pooled_conditions column); pooled = compartment_baseline pooled over two or more conditions; unknown =
a file of no library job. facts grouping and grouping_from.

Grouping. corners (default): the track, aligned to the map with the map's bad bins masked, is digitized over the
whole view for the genome row and over each region alone for that region's row (mainline T31) into n_groups quantile groups (cooltools digitize, qrange); cooltools adds an out-of-range group on each side,
dropped before the corners are taken (as in the cooltools tutorial); A = the corner_fraction highest groups, B = the
lowest. sign: two classes by the sign of the track (A = value > 0, B = value < 0; 0 or missing = no class), as Gu et al.
2026 class bins by the sign of PC1.

Saddle. The saddle of cooltools 0.7.0 (cooltools.saddle with expected_cis balanced.avg and the map's balancing
ignore_diags) per region of the view with the same digitized track, summed over regions (the genome-wide saddle;
cooltools sums regions the same way). It is computed from one read of each region's balanced matrix: the expected is
that matrix's mean balanced value per diagonal over pixels whose two bins have a weight (expected_cis, smooth off), the
observed/expected matrix is the balanced matrix over that Toeplitz expected (saddle's _make_cis_obsexp_fetcher), and
the sums and counts of every grouping and distance band are a bincount over (row group, column group) of the finite
pixels at the band's diagonals (cooltools _accumulate loops over every pair of the n_groups + 2 groups, and reading every
pixel again for expected_cis and each region twice would double the cost). Counts are the same integers and sums agree to
floating-point rounding (the reference run: every output table equal at 10 significant digits).
min_diag (null) = the same ignore_diags. Each distance band [lo, hi) is another pass with min_diag = max(ignore_diags,
ceil(lo / bin)) and max_diag = ceil(hi / bin) - 1 (hi -1 = no limit).

Outputs: strength.tsv (one row, all distances, genome: strength = (AA+BB)/(AB+BA) pixel-weighted (cooltools
saddle_strength), AA, BB, AB, strength_product = AA x BB / AB^2 (Gu 2026)); classes.tsv (per region and band: corner
sums, counts, means, AA/AB, BB/AB, product, strength); saddle.tsv (mean O/E matrix, groups from B to A);
strength_by_extent.tsv (genome strength, corner means and product with the corners at a tenth to a half of the track
a side and at the call's corner_fraction, each k = round(fraction x n_groups) groups whose A and B corners do not
overlap; empty with sign classes); strength_by_distance.tsv (genome strength, corner means and product over all cis
distances (band all) and in each decade band, below 1 Mb, 1-10 Mb and 10 Mb and more, read on every call: the same
corners, contacts at those distances only); by_chrom.tsv (per chromosome, all
distances, the sum of its regions' own saddles, so a chromosome's corners come from its own quantile groups: strength,
class means, product)."""
import re

import cooler
import pandas as pd

from _hic import Timer, read_job, write_result
from _saddle import saddle_tables

SOURCE = re.compile(r'/(compartment_eigenvector|compartment_baseline)/(.+)-[0-9a-f]{16}/out/[^/]+$')


def grouping_of(path, track, label):
    """(grouping, where from) of the track at `path` read by the map of `label` (see Which track)."""
    m = SOURCE.search(str(path))
    if not m:
        return 'unknown', 'a given file'
    measure, source = m.groups()
    if measure == 'compartment_eigenvector':
        return ('own', 'its own E1') if source == label else ('baseline', f'the E1 of {source}')
    pooled = str(track['pooled_conditions'].iloc[0]) if 'pooled_conditions' in track and len(track) else ''
    conds = [c for c in pooled.split(' | ') if c and c != 'nan']
    if not conds:
        return 'unknown', 'compartment_baseline that does not name its conditions'
    return ('pooled' if len(conds) > 1 else 'baseline'), f'compartment_baseline pooled over {", ".join(conds)}'


FILES = ('strength', 'classes', 'saddle', 'strength_by_extent', 'strength_by_distance', 'by_chrom', 'parts')


def main():
    job, out = read_job()
    p = job['params']
    timer = Timer()
    clr = cooler.Cooler(job['inputs']['map'])
    track = pd.read_csv(job['inputs']['track'], sep='\t')
    tables, facts, notes = saddle_tables(clr, track, p, job['references'].get('arms'))
    facts['grouping'], facts['grouping_from'] = grouping_of(job['inputs']['track'], track, job.get('label'))
    paths = {}
    for name in FILES:
        paths[name] = out / f'{name}.tsv'
        tables[name].to_csv(paths[name], sep='\t', index=(name == 'saddle'), float_format='%.10g')
    facts['seconds'] = timer.seconds()
    write_result(job, tables=paths, facts=facts, notes=notes)


if __name__ == '__main__':
    main()
