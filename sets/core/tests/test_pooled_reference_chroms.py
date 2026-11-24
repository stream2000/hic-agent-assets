import cooler
import numpy as np
import pandas as pd
import pytest

from hicagent.compiler import compile_query
from tests.helpers.engine import Dataset, Store
from tests.helpers.library import context, defaults, matrix_input, operator_module, shipped


def test_pooled_reference_balance_inherits_analysis_chromosomes():
    library, dataset, store = shipped(), Dataset(), Store()
    for sample in ('c1', 'c2'):
        store.add('mat-' + sample, 'matrix', sample, 'Control', binning={'bin_size': 25_000})
    query = {
        'name': 'scoped-pool',
        'parameters': {
            'reference_condition': {'type': 'condition', 'default': 'Control'},
            'chroms': {'type': 'list[string]', 'default': ['chr1', 'chr2']},
        },
        'inputs': {'matrices': {'type': 'matrix', 'select': {'conditions': ['$reference_condition']}}},
        'steps': [{'include': 'pooled-reference', 'as': 'pooled'}],
        'outputs': {'matrix': {'type': 'matrix', 'from': 'pooled.matrix'}},
    }
    plan = compile_query(library, dataset, store, query)
    assert not plan['errors'] and not plan['needs'], (plan['errors'], plan['needs'])
    balance = next(step for step in plan['steps'] if step['operator'] == 'rebalance_matrix')
    assert balance['params']['chroms'] == ['chr1', 'chr2']


@pytest.fixture
def whole_genome(tmp_path):
    path = tmp_path / 'whole-genome.cool'
    bins = pd.DataFrame(
        [(chrom, i * 100_000, (i + 1) * 100_000) for chrom, n in [('chr1', 20), ('chr2', 20), ('chrM', 3)]
         for i in range(n)],
        columns=['chrom', 'start', 'end'],
    )
    pairs = [(i, j, 10 + (i * 3 + j) % 9) for i in range(40) for j in range(i, 40)]
    pairs += [(40, 42, 3)]
    cooler.create_cooler(str(path), bins, pd.DataFrame(pairs, columns=['bin1_id', 'bin2_id', 'count']), ordered=True)
    return matrix_input(path, sample='whole-genome', internal=False)


def run_balance(tmp_path, matrix, **params):
    ctx = context(tmp_path, 'balance')
    rebalance = operator_module('rebalance_matrix')
    result = rebalance.run(ctx, {'matrix': [matrix]}, defaults(shipped(), 'rebalance_matrix', **params))
    return result, ctx.staging


def assert_masked_mitochondria(result, staging):
    bins = cooler.Cooler(str(result.files['matrix'])).bins()[:]
    assert bins.loc[bins.chrom.eq('chrM'), 'weight'].isna().all()
    assert bins.loc[bins.chrom.ne('chrM')].groupby('chrom', observed=True).weight.count().gt(0).all()
    status = pd.read_parquet(staging / 'result/rebalance_matrix/whole-genome/balance_status.parquet')
    assert dict(zip(status.chrom, status.analysed)) == {'chr1': True, 'chr2': True, 'chrM': False}


def test_explicit_autosomes_exclude_fully_filtered_chromosome(tmp_path, whole_genome):
    result, staging = run_balance(tmp_path, whole_genome, chroms=['chr1', 'chr2'], cis_only=True)
    assert_masked_mitochondria(result, staging)


@pytest.mark.parametrize('cis_only', [True, False])
def test_empty_scope_keeps_usable_chromosomes_and_reports_fully_filtered_chromosome(tmp_path, whole_genome, cis_only):
    result, staging = run_balance(tmp_path, whole_genome, cis_only=cis_only, tol=1e-30, max_iters=1)
    notes = result.stats['data_notes']
    assert any('did not converge' in note for note in notes)
    assert any('chrM' in note and 'filtered out' in note for note in notes)
    if cis_only:
        assert_masked_mitochondria(result, staging)
    else:
        bins = cooler.Cooler(str(result.files['matrix'])).bins()[:]
        assert bins.loc[bins.chrom.eq('chrM'), 'weight'].isna().all()
        assert np.isfinite(bins.loc[bins.chrom.ne('chrM'), 'weight']).any()
        status = pd.read_parquet(staging / 'result/rebalance_matrix/whole-genome/balance_status.parquet')
        assert not status.set_index('chrom').loc['chrM', 'analysed']


def test_a_listed_chromosome_with_every_bin_filtered_is_left_out_with_a_note_and_the_others_are_balanced(tmp_path, whole_genome):
    # (4b lane H, E3) a default list of every chromosome of the genome reached the pooled reference, and one tiny contig
    # with every bin filtered made the whole pooled map unavailable. The engine says a default filled the list
    # (chroms_given false), and then the contig is left out. A list the caller named is left out the same way (a pilot
    # named all nuclear chromosomes, and the refusal took the compartment part); the note says the call named it.
    for given in (False, True):
        (tmp_path / str(given)).mkdir()
        result, staging = run_balance(tmp_path / str(given), whole_genome, cis_only=True, chroms=['chr1', 'chr2', 'chrM'],
                                      chroms_given=given)
        assert_masked_mitochondria(result, staging)
        [note] = [n for n in result.stats['data_notes'] if 'chrM' in n and 'filtered out' in n and 'skipped' in n]
        assert ('the call named it' in note) == given


def test_balance_refuses_a_map_with_no_chromosome_left_to_balance(tmp_path, whole_genome):
    with pytest.raises(operator_module('_limits').DataUnavailable, match='chrM'):
        run_balance(tmp_path, whole_genome, cis_only=True, chroms=['chrM'])
    with pytest.raises(operator_module('_limits').DataUnavailable, match='chrM'):
        run_balance(tmp_path, whole_genome, cis_only=True, chroms=[], min_nnz=100)
