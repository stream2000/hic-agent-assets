"""Identify pipeline outputs beside a registered map. The runtime owns file identity and registry writes."""
import re
from pathlib import Path


# the folders a pipeline writes a sample's map into, below the sample's own folder (CustardPy: <sample>/cool/*.mcool,
# <sample>/hic/*.hic; Juicer: <sample>/aligned/inter_30.hic)
MAP_FOLDERS = ('cool', 'hic', 'aligned')
# the pipeline QC a sample folder holds, first found first: pairtools dedup's own stats (CustardPy's cooler branch
# writes it with `pairtools dedup --output-stats`), else CustardPy's table made from them (get_qc.py). Juicer writes
# its statistics beside each map it makes, and they are the QC of a map in aligned/: inter.txt (juicer.sh:477-480,
# the sequencing, duplicate and LibraryComplexity lines), copied to inter_30.txt, to which `pre -s` adds the contacts
# of inter_30.hic (MAPQ >= 30, juicer.sh:516-518)
QC_FILES = ('qc_report/pairtools_dedup.stats.txt', 'qc_report/mapping_stats.txt')


# Juicer writes two maps in a sample's aligned/: inter.hic (every unique pair) and inter_30.hic (MAPQ >= 30,
# juicer.sh:516-518), which CustardPy's Juicer branch and its downstream steps read: a folder gives inter_30.hic
JUICER_MAP = 'inter_30.hic'


# folder names a pipeline gives its output, which say nothing of the study (CustardPyResults_3.5.1/Cooler_hg38/...)
GENERIC_FOLDER = re.compile(r'(?:custardpyresults.*|cooler_.*|juicer_.*|hi-?c|micro-?c|results?|output|data|maps|'
                            r'cool|hic|aligned|mcool)', re.I)

PREFERENCE_NOTE = f"; of Juicer's, {JUICER_MAP}"


def sample_folder(path):
    return path.parent.parent if path.parent.name in MAP_FOLDERS else None


def preferred(paths):
    return [p for p in paths if p.name == JUICER_MAP] or paths


# the kinds of calls beside() records, by the start of their role: what they are, and the library call that makes the
# same kind of calls on maps drawn to equal depth (none for Fit-Hi-C's significant contacts)
FEATURE_KINDS = (('arrowhead', 'contact domains (Arrowhead)', 'arrowhead_domains'),
                 ('fithic', 'significant contacts (Fit-Hi-C)', None),
                 ('hiccups', 'loop calls', 'loop_calls caller=hiccups'),
                 ('', 'loop calls', 'loop_calls'))


def kind_order(role):
    """Loop calls first, then domains, then significant contacts (the order the registration names them in)."""
    return {'loop calls': 0, 'contact domains (Arrowhead)': 1}.get(feature_kind(role)[0], 2)


def feature_kind(role):
    """(what the calls of a registered feature role are, the library call that makes them at equal depth or None)."""
    return next((words, again) for start, words, again in FEATURE_KINDS if str(role).startswith(start))


def beside(path, file_record):
    """(folder, alignment_stats, {role: feature record}) found in the sample folder of a pipeline that writes one
    folder a sample (CustardPy; the map in its cool/, hic/ or aligned/): its pipeline QC (pairtools stats, or Juicer's
    statistics beside a map in aligned/), the loop calls it made
    (HiCCUPS merged_loops.bedpe per normalization, Mustache loops) and Fit-Hi-C's significant contacts per bin size
    (bin pairs, many a few bins from the diagonal: not loop calls, and named apart), and Arrowhead's contact domains
    (TAD/<norm>/<bin size>_blocks.bedpe), which reference_loops domains= and the domain measures read. The pipeline's
    compartment tracks (Eigen/) and insulation scores and boundaries (InsulationScore/) are per chromosome, and no
    measure reads such a set, so they are not recorded. Nothing for a map outside such a folder. The files are recorded, not read: the measures read them
    (library_batches the QC, the loop measures a list given to them)."""
    path = Path(path)
    folder = sample_folder(path)
    if not folder:
        return None, None, {}
    written = lambda p: p.is_file() and p.stat().st_size > 0        # a step that failed can leave an empty file
    qc = next((q for q in [*(folder / name for name in QC_FILES),
                           *([path.with_suffix('.txt')] if path.parent.name == 'aligned' else [])] if written(q)), None)
    loops = folder / 'loops'
    found = {}
    for bedpe in sorted(filter(written, loops.glob('*/merged_loops.bedpe'))):
        norm = bedpe.parent.name
        layers = sorted(int(m[1]) for p in bedpe.parent.glob('postprocessed_pixels_*.bedpe')
                        if (m := re.fullmatch(r'postprocessed_pixels_(\d+)\.bedpe', p.name)))
        found[f'hiccups_{norm}'] = dict(
            algorithm=f'Juicer HiCCUPS merged loops, {norm} normalization (CustardPy call_HiCCUPS.sh, juicer_tools '
                      'defaults)', normalization=norm, **({'resolution': layers} if layers else {}), file=bedpe)
    for merged in sorted(filter(written, loops.glob('fithic/*/*.merged.gz'))):
        size = merged.parent.name
        found[f'fithic_contacts_{size}'] = dict(
            algorithm=f'Fit-Hi-C significant contacts at {size} bp bins, {size} bp to 1 Mb apart, merged by '
                      "Fit-Hi-C's merge-filter (CustardPy run_fithic.sh, q <= 0.01 by default)",
            **({'resolution': int(size)} if size.isdigit() else {}), file=merged)
    for tsv in sorted(filter(written, loops.glob('mustache/*.tsv'))):
        scale = re.search(r'(\d+(?:kb|mb|bp))', tsv.name)
        found[f'mustache_{scale[1] if scale else tsv.stem}'] = dict(
            algorithm='Mustache loops' + (f' at {scale[1]}' if scale else '') + ' (as CustardPy\'s QuickStart runs '
                      'Mustache: weight normalization, p threshold 0.05; the settings are not read from the file)',
            file=tsv)
    for blocks in sorted(filter(written, folder.glob('TAD/*/*_blocks.bedpe'))):
        norm, size = blocks.parent.name, blocks.name[:-len('_blocks.bedpe')]
        found[f'arrowhead_{norm}_{size}'] = dict(
            algorithm=f'Juicer Arrowhead contact domains at {size} bp, {norm} normalization (CustardPy '
                      'juicer_callTAD.sh, juicer_tools arrowhead -m 2000)', normalization=norm,
            **({'resolution': int(size)} if size.isdigit() else {}), file=blocks)
    features = {role: {**file_record(spec.pop('file')), **spec} for role, spec in found.items()}
    return folder, (file_record(qc) if qc else None), features


# the folders of the pipeline's own analyses in a sample folder (CustardPy, cooler and Juicer branches alike):
# compartments (Eigen/<bin>/), insulation scores and boundaries (InsulationScore/<norm>/<bin>/), Arrowhead domains
# (TAD/<norm>/)
PIPELINE_OUTPUTS = ('Eigen', 'InsulationScore', 'TAD')


def pipeline_outputs(path):
    """{folder name: path} of the pipeline's own analyses beside a map in a pipeline's sample folder (PIPELINE_OUTPUTS
    that exist and hold a file), {} elsewhere. Recorded so that the agent and the person find the lab's own results
    and set them beside the library's; no measure reads them."""
    path = Path(path)
    folder = sample_folder(path)
    if not folder:
        return {}
    return {name: str(folder / name) for name in PIPELINE_OUTPUTS
            if (folder / name).is_dir() and next((folder / name).iterdir(), None) is not None}


def hints(name, samples):
    messages = []
    if any(r['files'].get('features') for r in samples.values()):
        messages.append(f'these lists are registered as feature files (hic samples {name} --detail gives their '
                        'paths); give a loop list to reference_loops calls={name: path} or loop_strength loops=, a '
                        'domain list to reference_loops domains= or compartment_quartile_classes domains=')
    if any(r.get('pipeline_outputs') for r in samples.values()):
        messages.append(f'the pipeline\'s own results (compartments, insulation, domains) are recorded as folders '
                        f'(hic samples {name} --detail gives their paths): read them as files to set the lab\'s '
                        'results beside the library\'s')
    if any(r.get('alignment_stats') for r in samples.values()):
        messages.append('library_batches prints the pipeline QC (mapping, duplicates, valid pairs; pair orientation '
                        'by distance where pairtools stats carry it) beside the composition it reads from the maps')
    return messages
