"""The chromosome scopes (autosomes, autosomes+X, all_nuclear) on maps not named like a mammal's: roman numerals
(budding yeast I..XVI, where X is the tenth autosome; I..V with X, where X is the X chromosome) and numbered arms
(2L, 3R); numbered names keep their scopes; all_nuclear leaves the UCSC contigs and W out and keeps a bird's Z. The R
copy of the rule (diffhic_genome.R) gives the same autosomes. The chromosome parts match a chromosome across its
spellings ('X' and 'chrX')."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'recipes'))
import _hic as H


class Map:
    def __init__(self, names):
        self.chromnames = names


def scope(names, spec):
    return H.select_chroms(Map(names), spec)


yeast = ['chr' + H._roman(i) for i in range(1, 17)] + ['chrM']
assert scope(yeast, 'autosomes') == yeast[:-1] and scope(yeast, 'all_nuclear') == yeast[:-1], scope(yeast, 'all_nuclear')
worm = ['chrI', 'chrII', 'chrIII', 'chrIV', 'chrV', 'chrX', 'chrM']
assert scope(worm, 'autosomes') == worm[:5] and scope(worm, 'all_nuclear') == worm[:6]
fly = ['chr2L', 'chr2R', 'chr3L', 'chr3R', 'chr4', 'chrX', 'chrY', 'chrM']
assert scope(fly, 'autosomes') == fly[:5] and scope(fly, 'all_nuclear') == fly[:6]
human = [f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY', 'chrM', 'chrUn_KI270302v1']
assert scope(human, 'autosomes') == human[:22] and scope(human, 'all_nuclear') == human[:23]
assert scope(human, 'autosomes+X') == human[:23] and scope(['1', '2', 'X', 'MT'], 'all_nuclear') == ['1', '2', 'X']
# all_nuclear, the loop measures' default: the UCSC contigs (_random, _alt, chrUn_, chrEBV) left out; a bird keeps Z
ucsc = human[:23] + ['chr1_KI270706v1_random', 'chr6_GL000250v2_alt', 'chrUn_GL000220v1', 'chrEBV', 'chrY', 'chrM']
assert scope(ucsc, 'all_nuclear') == human[:23], scope(ucsc, 'all_nuclear')
chicken = ['chr1', 'chr2', 'chr3', 'chrZ', 'chrW', 'chrM']
assert scope(chicken, 'all_nuclear') == ['chr1', 'chr2', 'chr3', 'chrZ'], scope(chicken, 'all_nuclear')

# the R copy: its bare / is_autosome / roman_numerals / autosome_names lines, run on the same names
lines = (Path(__file__).resolve().parents[2] / 'recipes' / 'diffhic_genome.R').read_text().splitlines()
rule = lines[next(i for i, l in enumerate(lines) if l.startswith('# --- chromosome scopes')):
             next(i for i, l in enumerate(lines) if l.startswith('# --- end chromosome scopes'))]
for names in (yeast, worm, fly, human, ['1', '2', 'X', 'MT']):
    vector = 'c(' + ', '.join(f'"{n}"' for n in names) + ')'
    out = subprocess.run(['Rscript', '-e', '\n'.join(rule + [f'x <- {vector}', 'cat(x[autosome_names(x)], sep = "\\n")'])],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == sorted(H.autosome_names(names), key=names.index), (names, out)
# parts across spellings: one chromosome spelled two ways is one member of one part, and a table that spells it the
# other way falls in that part (a fixed boundary table's 'X' against a track's 'chrX')
parts = H.split_parts(['chr1', 'chr2', 'chrX', '1', 'X'])
assert parts == {'autosomes': ['chr1', 'chr2'], 'chrX': ['chrX']}, parts
assert H.part_of(['X', '1', 'chrX', 'chrY', 'MT'], parts) == ['chrX', 'autosomes', 'chrX', '', ''], parts
assert H.part_of(['chrX_mat'], H.split_parts(['chr1', 'chrX_mat', 'chrX_pat'])) == ['chrX_mat']
print('chromosome scopes on roman-numeral, arm and numbered names ok')
