"""Balanced HiCRep: smooth each sample once, preserving the locked weight path."""
from itertools import combinations
from importlib.metadata import version
import cooler
import numpy as np
import pandas as pd
from hicreppy import hicrep
from ._common import output, write_table, write_json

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
    chroms = params["chroms"] or list(cooler.Cooler(matrices[0].uri).chromnames)
    weight = params["weight"]
    rows=[]; lengths={}
    for chrom in chroms:
        smoothed=[]; bins=None
        for m in matrices:
            c=cooler.Cooler(m.uri)
            axis=c.bins().fetch(chrom)[["chrom","start","end"]].reset_index(drop=True)
            if bins is not None and not axis.equals(bins):
                raise ValueError("SCC axes differ")
            bins=axis
            n=int(c.chromsizes[chrom])
            lengths[chrom]=n
            a=c.matrix(balance=weight,sparse=True).fetch(chrom).tocsr()
            a.data[~np.isfinite(a.data)]=0
            a.eliminate_zeros()
            a=hicrep.cu.diag_trim(a.todia(),maximum//res+1).tocoo()
            smoothed.append(hicrep.cu.smooth(a,h))
        values=np.eye(len(names))
        for i,j in combinations(range(len(names)),2):
            values[i,j]=values[j,i]=float(hicrep.get_scc(smoothed[i],smoothed[j],maximum//res))
        rows.extend(dict(sample_a=a,sample_b=b,chrom=chrom,scc=values[i,j],chrom_length=n)
                    for i,a in enumerate(names) for j,b in enumerate(names))
    frame=pd.DataFrame(rows)
    for (a,b), part in frame.groupby(["sample_a","sample_b"],sort=False):
        rows.append(dict(sample_a=a,sample_b=b,chrom="ALL",scc=float(np.average(part.scc,weights=part.chrom_length)),chrom_length=sum(lengths.values())))
    meta=dict(bin_size=res,h=h,h_rule=h_rule,max_dist=maximum,chroms=chroms,weight=weight,samples=names,
              implementation={"hicreppy":version("hicreppy")},aggregation="chromosome_length_weighted_mean",downsample=False,missing_weight_policy="zero before smoothing")
    write_json(ctx,"scc_settings.json",meta)
    return output("scc",write_table(ctx,"scc.parquet",pd.DataFrame(rows),meta,tsv=True),facts=meta,
                  stats={"settings": {"hicreppy missing input pixels": 0}})
