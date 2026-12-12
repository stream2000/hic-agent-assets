"""Synthetic input files for the two compartment figures that used to be drawn in recipes."""
import matplotlib.pyplot as plt
import numpy as np
from hicrun import figures


def profile_fixtures(job, write, load):
    def profiles():
        j = job('profiles', params={'chrom': 'genome'})
        j.inputs = {'reference': 'baseline.tsv', 'tracks': [{'label': 'a2', 'group': 'A'}, {'label': 'b', 'group': 'B'},
                                                            {'label': 'a1', 'group': 'A'}]}
        write(j.out / 'profiles.tsv', [dict(chrom=c, start=i * 100000, baseline=0.1, a2=0.4, b=-0.5, a1=v)
                                      for c, ys in [('chr2', [0.1, -0.2, 0.3]), ('chr4', [0.9, -0.2, -0.1])]
                                      for i, v in enumerate(ys)])
        fig, left = load('profiles').draw([j], {}, plt, figures._read)
        assert not left and [ax.get_ylabel() for ax in fig.axes] == ['baseline', 'a1\nA', 'a2\nA', 'b\nB']
        assert [tick.get_text() for tick in fig.axes[-1].get_xticklabels()] == ['chr2', 'chr4']
        # The first value of the second chromosome survives the gap between the two.
        vertices = np.vstack([path.vertices for artist in fig.axes[1].collections for path in artist.get_paths()])
        np.testing.assert_allclose([vertices[:, 1].min(), vertices[:, 1].max()], [-0.2, 0.9])

    def log2fc():
        j = job('log2fc', params={'reference': 'Control', 'condition': 'KO'})
        j.inputs = {'classes': {'control': 'unused.tsv', 'treated': 'unused.tsv'}}
        j.out.mkdir(parents=True, exist_ok=True)
        data = dict(log2fc=np.array([[np.nan, 3, -1], [3, np.nan, 0], [-1, 0, np.nan]], dtype=np.float32),
                    chrom='chr2', starts=[0, 1000000, 2000000])
        tracks = [[1, 0, -1], [1, 1, -1]]
        path = j.out / 'log2fc.npz'
        np.savez_compressed(path, **data, class_names=['control', 'treated'], classes=tracks)
        draw = load('log2fc').draw
        fig, left = draw([j], {}, plt, figures._read)
        assert not left and 'KO / Control, chr2' in fig.axes[2].get_title()
        for ax, values in zip(fig.axes[:2], tracks):
            np.testing.assert_array_equal(ax.images[0].get_array(), [values])
        np.testing.assert_allclose(fig.axes[2].images[0].get_array().filled(np.nan), data['log2fc'])
        # Earlier NPZs have no classes. Keep the matrix, report the missing tracks.
        np.savez_compressed(path, **data)
        fig, left = draw([j], {}, plt, figures._read)
        assert left == 2 and 'tracks unavailable' in fig.axes[0].get_title()
        np.testing.assert_allclose(fig.axes[0].images[0].get_array().filled(np.nan), data['log2fc'])

    return {'profiles': profiles, 'log2fc': log2fc}
