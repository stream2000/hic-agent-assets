"""Balanced HiCRep: smooth each sample once, preserving the locked weight path."""
from itertools import combinations
from importlib.metadata import version
import cooler
import numpy as np
import pandas as pd
from hicreppy import hicrep
from ._common import output, short_of, write_table, write_json
from . import _chromnames

# HiCRep's smoothing radius per resolution (bins), trained on deep H1 ESC replicates with HiCRep's own procedure
# (Yang et al. 2017, Genome Res 27:1939, Methods "Selection of smoothing parameter": the smallest h at which SCC
# rises by less than 0.01, mode of ten 10% subsamples; "h = 20, 11, 5, 3, 1, and 0 for the resolution of 10, 25, 40,
# 100, 500 kb, and 1 Mb"; one h per resolution for every data set, so SCCs compare on the same basis). hicreppy's
# command-line default -v 10 is a placeholder: its README asks for the htrain value.
H_BY_RESOLUTION = {10_000: 20, 25_000: 11, 40_000: 5, 100_000: 3, 500_000: 1, 1_000_000: 0}


def h_for(bin_size):
    """(h, how it was chosen) at a resolution: the trained value of the nearest trained resolution on a log scale."""
    nearest = min(H_BY_RESOLUTION, key=lambda r: abs(np.log(r) - np.log(bin_size)))
    how = (f"Yang 2017 trained value at {nearest // 1000} kb" if nearest == bin_size
           else f"Yang 2017 trained value at {nearest // 1000} kb, the nearest trained resolution to {bin_size // 1000} kb")
    return H_BY_RESOLUTION[nearest], how


def run(ctx, inputs, params):
    matrices = sorted(inputs["matrices"], key=lambda x:x.facts["sample"])
    names = [m.facts["sample"] for m in matrices]
    res, h, maximum = params["bin_size"], params["h"], params["max_dist"]
    h, h_rule = (h, "given") if h is not None else h_for(res)
    # The chromosomes as the first matrix spells them; each matrix is read under its own name (a map spelling 1
    # and one spelling chr1 are one chromosome when the lengths agree: _chromnames), and the rows carry the first's.
    coolers=[cooler.Cooler(m.uri) for m in matrices]
    sizes=[{str(k):int(v) for k,v in c.chromsizes.items()} for c in coolers]
    first=sizes[0]
    chroms = [_chromnames.rename([c],first).get(c,c) for c in params["chroms"]] or list(coolers[0].chromnames)
    weight = params["weight"]
    rows=[]; lengths={}; short={}
    window=maximum//res
    for chrom in chroms:
        smoothed=[]; bins=None
        for m,c,own_sizes in zip(matrices,coolers,sizes):
            own=_chromnames.rename([chrom],own_sizes,{chrom:first[chrom]} if chrom in first else None).get(chrom,chrom)
            if own not in own_sizes:
                raise ValueError(f"{m.facts['sample']} has no chromosome {chrom} (it has {_chromnames.show(own_sizes, 30)})")
            axis=c.bins().fetch(own)[["start","end"]].reset_index(drop=True)
            if bins is not None and not axis.equals(bins):
                raise ValueError("SCC axes differ")
            bins=axis
            n=int(own_sizes[own])
            lengths[chrom]=n
            # SCC takes a Pearson correlation on every diagonal up to the window; a chromosome with no more bins than
            # the window leaves a diagonal with fewer than two pixels, which has none. Such a chromosome is not computable
            # at this window: its rows say so (n_bins, min_n, not_evaluable) and the genome-wide row leaves it out.
            short[chrom]=short_of(len(axis),window+1,"bins",f"SCC over a {maximum:,} bp window at {res:,} bp bins")
            if short[chrom]:
                continue
            a=c.matrix(balance=weight,sparse=True).fetch(own).tocsr()
            a.data[~np.isfinite(a.data)]=0
            a.eliminate_zeros()
            a=hicrep.cu.diag_trim(a.todia(),window+1).tocoo()
            smoothed.append(hicrep.cu.smooth(a,h))
        values=np.eye(len(names))
        if short[chrom]:
            values=np.full((len(names),len(names)),np.nan)
        else:
            for i,j in combinations(range(len(names)),2):
                values[i,j]=values[j,i]=float(hicrep.get_scc(smoothed[i],smoothed[j],window))
        detail=short[chrom] or dict(n=len(bins),min_n=window+1,not_evaluable="")
        rows.extend(dict(sample_a=a,sample_b=b,chrom=chrom,scc=values[i,j],chrom_length=n,n=detail["n"],n_unit="bins",
                         min_n=detail["min_n"],not_evaluable=detail["not_evaluable"],left_out="")
                    for i,a in enumerate(names) for j,b in enumerate(names))
    frame=pd.DataFrame(rows)
    # genome-wide: the chromosomes that were computed, weighted by length; the ones left out are named on the row
    left_out=[c for c in chroms if short[c]]
    used=[c for c in chroms if not short[c]]
    left=("; ".join(f"{c} ({short[c]['n']} bins)" for c in left_out)+f" have no more bins than the {window}-bin window"
          if left_out else "")
    for (a,b), part in frame.groupby(["sample_a","sample_b"],sort=False):
        part=part.loc[part.chrom.isin(used)]
        rows.append(dict(sample_a=a,sample_b=b,chrom="ALL",
                         scc=float(np.average(part.scc,weights=part.chrom_length)) if used else np.nan,
                         chrom_length=sum(lengths[c] for c in used),n=len(used),n_unit="chromosomes",min_n=1,
                         not_evaluable="" if used else f"1 chromosomes needed for a genome-wide SCC, none computed: {left}",
                         left_out=left))
    meta=dict(bin_size=res,h=h,h_rule=h_rule,max_dist=maximum,chroms=chroms,chroms_left_out={c:short[c]["not_evaluable"] for c in left_out},weight=weight,samples=names,
              implementation={"hicreppy":version("hicreppy")},aggregation="chromosome_length_weighted_mean",downsample=False,missing_weight_policy="zero before smoothing",
              chrom_spelling="as the first matrix (by sample name) spells them; each matrix read under its own name")
    write_json(ctx,"scc_settings.json",meta)
    return output("scc",write_table(ctx,"scc.parquet",pd.DataFrame(rows),meta,tsv=True),facts=meta,
                  stats={"settings": {"hicreppy missing input pixels": 0}})
