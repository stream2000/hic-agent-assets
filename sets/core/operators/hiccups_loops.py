#!/usr/bin/env python3
"""Call a sample's intra-chromosomal loops with Juicer Tools 1.22.01 HiCCUPS.

An optional .mcool is exported as cis pixels and prepared with Juicer pre. The Java heap of that route is sized from
the input (heap_plan): Juicer computes a normalization vector for a chromosome and resolution only when its pixel
records times 1000 bytes fit the heap, and otherwise prints `Not enough memory, skipping <chrom>` and writes none.
HiCCUPS then reports `Data not available for <chrom> at <resolution> resolution` and calls no loops there. Every skip
is read from Juicer's output and stated (data_notes, the loop facts), never dropped.
A script entry (D72): it runs directly in the CustardPy image as `python3 hiccups_loops.py <job.json>`. The call is
CustardPy's call_HiCCUPS.sh (`juicertools.sh hiccups -r <res> -k <norm> <hic> <dir> --ignore-sparsity`, the lab
pipeline's own) on an assigned CUDA device. Otherwise use the jar's `--cpu` path, which searches within 8 Mb of
the diagonal. The loop set is Juicer's merged_loops.bedpe (all resolutions merged by Juicer), as a TSV loop table.
Standard library only (the image's python3 has no pandas)."""
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _chromnames  # noqa: E402  (the set's one spelling rule)

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
GB = 2 ** 30
MIN_HEAP_GB = 16          # the heap this operator has always used; the floor unless the memory the job can see forces less
BYTES_PER_RECORD = 1000   # Juicer 1.22.01 NormalizationCalculations.isEnoughMemory: records * 1000 < Runtime.maxMemory()
MAX_MEMORY_SHARE = 1.04   # Runtime.maxMemory() is 0.967 x -Xmx under the Serial GC the image's JDK 17 picks for one CPU (measured: -Xmx1g,
                          # 16g and 126g all give 0.9667), and equal to -Xmx under G1 (two or more CPUs); the heap allows for the lower
MARGIN_GB = 2             # on top of the records' bytes: the JVM needs room of its own
HEADROOM_GB = 2           # left to the rest of the job (the exporter, gzip, the script) when the heap is capped by the memory seen
HICTK = '/opt/micromamba/envs/hictk/bin/hictk'
RENAME = {'#chr1': 'chrom1', 'x1': 'start1', 'x2': 'end1', 'chr2': 'chrom2', 'y1': 'start2', 'y2': 'end2'}
DROP = {'name', 'score', 'strand1', 'strand2', 'color'}
PRE_NOTE = 'Juicer pre had too little heap to compute'
HICCUPS_LINES = 5   # error-like HiCCUPS lines stated one by one; the rest are counted


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def run_capture(command):
    """Run and print as run() does, and also return what the command wrote: (exit code, text)."""
    print(' '.join(command), flush=True)
    seen = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace') as proc:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            seen.append(line)
    return proc.returncode, ''.join(seen)


def visible_memory_bytes(cgroup_file='/proc/self/cgroup', cgroup_root='/sys/fs/cgroup', meminfo='/proc/meminfo'):
    """The memory this job can still use, read now (just before Juicer pre starts): on the cgroup (v2) path and its
    ancestors, the least of memory.max minus what is in use (memory.current minus the page cache, which the kernel gives
    back on demand) over the levels that have a finite memory.max; else the machine's MemAvailable. The least, not
    the first finite level: a parent unit can be tighter than the child's own limit. Other jobs of the same unit count
    as in use, so a heap sized from this does not sit on top of them."""
    least = None
    try:
        relative = Path(cgroup_file).read_text().strip().splitlines()[-1].split('::', 1)[-1].lstrip('/')
        here = Path(cgroup_root) / relative
        for directory in [here, *here.parents]:
            try:
                limit = (directory / 'memory.max').read_text().strip()
            except OSError:
                limit = 'max'
            if limit != 'max':
                free = int(limit) - _in_use(directory)
                least = free if least is None else min(least, free)
            if directory == Path(cgroup_root):
                break
    except (OSError, ValueError, IndexError):
        pass
    if least is not None:
        return max(least, 0)
    with open(meminfo) as handle:
        return int(next(line.split()[1] for line in handle if line.startswith('MemAvailable:'))) * 1024


def _in_use(directory):
    """Bytes in use in a cgroup: memory.current less its file pages (active_file + inactive_file of memory.stat)."""
    try:
        current = int((directory / 'memory.current').read_text())
    except (OSError, ValueError):
        return 0
    try:
        stat = dict(line.split() for line in (directory / 'memory.stat').read_text().splitlines())
        current -= int(stat.get('active_file', 0)) + int(stat.get('inactive_file', 0))
    except (OSError, ValueError):
        pass
    return max(current, 0)


def heap_plan(max_records, visible_bytes):
    """The Java heap for Juicer pre and HiCCUPS, in GB: what the largest chromosome's pixel records need (records x
    1000 bytes, allowing for maxMemory() being under -Xmx, plus a margin), at least MIN_HEAP_GB, and at most the memory the job can see minus HEADROOM_GB (the cap
    wins: a heap above the memory is killed, not served). {'need_gb', 'cap_gb', 'heap_gb'}; max_records is the largest
    per-chromosome cis pixel count of the finest layer, an upper bound for every coarser zoom (None for a native .hic,
    whose vectors are stored: the heap is MIN_HEAP_GB, or less when the memory seen is less)."""
    need = None if max_records is None else math.ceil(max_records * BYTES_PER_RECORD * MAX_MEMORY_SHARE / GB) + MARGIN_GB
    cap = max(1, int(visible_bytes // GB) - HEADROOM_GB)
    return {'need_gb': need, 'cap_gb': cap, 'heap_gb': max(1, min(max(need or 0, MIN_HEAP_GB), cap))}


ZOOM = re.compile(r'Calculating norms for zoom BP_(\d+)')
SKIPPED = re.compile(r'Not enough memory, skipping (\S+?)(?=Calculating norms for zoom|\s|$)')
FAILED = re.compile(r'FAILED (\w+) normalization of (\S+) at BP_(\d+)')   # printed by `pre -v` only
ZOOM_SKIPPED = re.compile(r'skipping zoom ?(\w+)')
MEMORY_LINE = re.compile(r'memory', re.IGNORECASE)


def parse_pre_output(text):
    """What Juicer pre said that costs a chromosome or a resolution its normalization vector, in order:
    (memory skips [(chromosome, resolution bp)], failed balances [(norm, chromosome, resolution bp)],
    skipped zooms [resolution as printed], unrecognised memory lines).
    Juicer prints the zoom and what follows on one line (`Calculating norms for zoom BP_25000Not enough memory, skipping
    chr1`, `...BP_25000c1 chr1 c2 chr1`), so each pattern is searched anywhere in a line and the zoom in force for a
    memory skip is the last one seen; a failed balance names its own chromosome and zoom (`FAILED KR normalization of
    chr4 at BP_5000 took 812 milliseconds`). A line that mentions memory or OutOfMemory and is none of these is
    returned whole."""
    skips, failed, zooms, odd, resolution = [], [], [], [], None
    for line in text.splitlines():
        found = False
        for hit in re.finditer('|'.join(r.pattern for r in (ZOOM, SKIPPED, FAILED, ZOOM_SKIPPED)), line):
            found = True
            zoom, chrom, norm, fchrom, fres, skipped = hit.groups()
            if zoom:
                resolution = int(zoom)
            elif chrom:
                skips.append((chrom, resolution))
            elif norm:
                failed.append((norm, fchrom, int(fres)))
            else:
                zooms.append(skipped.removeprefix('BP_'))
        if not found and MEMORY_LINE.search(line):
            odd.append(line.strip())
    return skips, failed, zooms, odd


NO_VECTOR = re.compile(r'Data not available for (\S+) at (\d+) resolution')
FILTER_FAILED = re.compile(r'Unable to remove low mapQ entries for (\S+)')
NO_DATA_REGION = 'No data in map region'
# Lines of HiCCUPS 1.22.01 that mean something went wrong or was given up, apart from the two above (read from the
# jar's strings): "You do not have X normalized maps", stack traces and `Error in calculateFDR`, `Invalid distance
# while merging centroid`, "Resolution N not available", `Discarding invalid configuration`, "Data not available at N
# resolution", "Warning Hi-C map is too sparse", "lists not found" and `Exiting`. Any other line that reads like one is
# stated as printed.
SUSPECT = re.compile(r'error|exception|fail|unable|invalid|not available|not found|do not have|discard|exiting|'
                     r'too sparse|cannot|could not|memory|warn|no data', re.IGNORECASE)
HARMLESS = re.compile(r'sun\.reflect|Development mode|You are using the CPU version|You are restricting the regions|'
                      r'Unable to assess map sparsity|^at \S+\(|^\.\.\. \d+ more')


def scan_hiccups_output(text):
    """What HiCCUPS printed about a chromosome or resolution it gave up on:
    ([(chromosome, resolution bp)] it had no usable normalization vector for (`Data not available for chr4 at 5000
    resolution`: it adds no region there and calls no loops), [chromosome] whose loops its post-processing filter
    dropped (`Unable to remove low mapQ entries for chr4`: on any exception the filter returns an empty list),
    number of `No data in map region` lines (a region where it called nothing; it names no chromosome), [other
    lines that read like an error or a warning, once each, as printed])."""
    missing = list(dict.fromkeys((m.group(1), int(m.group(2))) for m in NO_VECTOR.finditer(text)))
    dropped = list(dict.fromkeys(m.group(1) for m in FILTER_FAILED.finditer(text)))
    regions, other = 0, []
    for line in text.splitlines():
        line = line.strip()
        if NO_VECTOR.search(line) or FILTER_FAILED.search(line):
            continue
        if NO_DATA_REGION in line:
            regions += 1
        elif SUSPECT.search(line) and not HARMLESS.search(line) and line not in other:
            other.append(line)
    return missing, dropped, regions, other


def kb(resolution):
    return 'an unknown resolution' if resolution is None else f'{resolution / 1000:g} kb'


def by_resolution(pairs):
    grouped = {}
    for chrom, resolution in pairs:
        grouped.setdefault(resolution, []).append(chrom)
    return grouped


def pre_notes(skips, failed, zooms, odd, norm, heap_gb, counts):
    """Data notes for what Juicer pre cost the run, said on the run page and the cards: one per resolution for the
    chromosomes that had too little heap (each with the heap its records need at the finest layer), one per resolution
    and norm for the balances that failed, one for each skipped zoom, one for each unrecognised memory line."""
    notes = []
    for resolution, chroms in by_resolution(skips).items():
        each = ', '.join(f"{c} (about {math.ceil(counts.get(c, 0) * BYTES_PER_RECORD / GB)} GB)" if c in counts else c
                         for c in chroms)
        notes.append(f"{PRE_NOTE} {norm} for {each} at {kb(resolution)}: the heap was {heap_gb} GB and Juicer needs "
                     "about 1000 bytes per pixel of a chromosome (the figure is for the finest layer, an upper bound "
                     "at this one). Juicer wrote no vector there, so HiCCUPS called no loops on "
                     f"{'it' if len(chroms) == 1 else 'them'} at {kb(resolution)}.")
    kinds = dict.fromkeys(n for n, _, _ in failed)
    for kind in kinds:
        for resolution, chroms in by_resolution([(c, r) for n, c, r in failed if n == kind]).items():
            notes.append(f"Juicer pre could not compute {kind} for {', '.join(chroms)} at {kb(resolution)} (its balancing "
                         f"failed: Juicer prints `FAILED {kind}`). It wrote no vector there, so HiCCUPS called no loops "
                         f"on {'it' if len(chroms) == 1 else 'them'} at {kb(resolution)}.")
    notes += [f"Juicer pre skipped zoom {zoom} and wrote no normalization vectors at it, so HiCCUPS called no loops at it."
              for zoom in dict.fromkeys(zooms)]
    notes += [f"Juicer pre printed a memory message that this operator does not read: {line!r}. Its normalization "
              "vectors may be missing for some chromosomes and resolutions; read the step log." for line in odd]
    return notes


def hiccups_notes(missing, dropped, regions, other, stated, norm):
    """Data notes for what HiCCUPS itself gave up on. A chromosome and resolution Juicer pre's own notes explain
    (`stated`) is not said twice."""
    notes = []
    for resolution, chroms in by_resolution([(c, r) for c, r in missing if (c, r) not in stated]).items():
        notes.append(f"HiCCUPS found no {norm} vector in the map for {', '.join(chroms)} at {kb(resolution)} and called no "
                     f"loops there (it printed `Data not available for <chromosome> at {resolution} resolution`).")
    if dropped:
        notes.append(f"HiCCUPS dropped every loop of {', '.join(dropped)}: its post-processing filter failed there (it "
                     "prints `Unable to remove low mapQ entries for <chromosome>` and keeps an empty list). It does not "
                     "say at which resolution.")
    if regions:
        notes.append(f"HiCCUPS printed `{NO_DATA_REGION}` {regions} times: it called nothing in those regions. It names "
                     "neither the chromosome nor the resolution.")
    notes += [f"HiCCUPS printed a line that reads like an error or a warning: {line!r}." for line in other[:HICCUPS_LINES]]
    if len(other) > HICCUPS_LINES:
        notes.append(f"HiCCUPS printed {len(other) - HICCUPS_LINES} more lines like it; read the step log.")
    return notes


def oom_statement(stage, sample, plan, skips):
    """The one failure that ends a run whose Java heap was too small (the trace stays in the log): what the input holds,
    what Juicer's rule needs, what the heap and the memory seen were, and what was skipped before it died."""
    need = plan.get('need_gb')
    held = (f"the input has {plan['cis_pixels']:,} cis pixels at {kb(plan['resolution'])}, the largest chromosome "
            f"({plan['largest']}) {plan['largest_pixels']:,}; Juicer needs about "
            f"{math.ceil(plan['largest_pixels'] * BYTES_PER_RECORD / GB)} GB for it (pixel records x {BYTES_PER_RECORD} bytes, "
            f"{need} GB of heap with the margin), and it loads a chromosome's whole record list even when it then "
            f"skips the chromosome. " if plan.get('largest') else '')
    done = '; '.join(f"{c} at {kb(r)}" for c, r in skips)
    return (f"{stage} ran out of Java heap for {sample}: {held}The heap was {plan['heap_gb']} GB; the job could use "
            f"{plan['cap_gb']} GB when it started (free memory less 2 GB). "
            + (f"Skipped before it stopped: {done}. " if done else 'Nothing had been skipped before it stopped. ')
            + "Run it where more memory is free, or give a coarser or smaller map. The Java trace is in the step log.")


def prepare_cooler(source, tmp, resolutions, norm, sample, wanted=(), visible=visible_memory_bytes):
    """Juicer 1.22 reads its own v8 .hic; hictk convert writes v9. The cis pixels of the finest layer are counted per
    chromosome while they are exported; the heap is sized from the largest count, and Juicer pre runs with it.
    Returns (hic, java, heap plan, skips as [(chromosome, resolution)], data notes)."""
    hic = tmp / 'converted.hic'
    resolution = min(resolutions)
    uri = f'{source}::/resolutions/{resolution}' if source.suffix == '.mcool' else str(source)
    layer = ['--resolution', str(resolution)] if source.suffix == '.hic' else []
    chrom_sizes = tmp / 'chrom.sizes'
    with chrom_sizes.open('w') as chrom_file:
        subprocess.run([HICTK, 'dump', uri, '--table', 'chroms', *layer], stdout=chrom_file, check=True)
    pixels = tmp / 'weighted-pixels.gz'
    counted = tmp / 'cis-pixels-per-chromosome.tsv'
    dump = [HICTK, 'dump', uri, '--cis-only', '--join', '--sorted', *layer]
    short_format = ('BEGIN { OFS="\t" } {n[$1]++; print 0,$1,$2,0,1,$4,$5,1,$7} '
                    'END { for (c in n) print c, n[c] > counts }')
    print(' | '.join((' '.join(dump), f"awk -v counts={counted} '{short_format}'", 'gzip -1')), flush=True)
    with pixels.open('wb') as sink, subprocess.Popen(dump, stdout=subprocess.PIPE) as raw:
        with subprocess.Popen(['awk', '-v', f'counts={counted}', short_format], stdin=raw.stdout,
                              stdout=subprocess.PIPE) as weighted:
            raw.stdout.close()
            compressed = subprocess.run(['gzip', '-1'], stdin=weighted.stdout, stdout=sink)
            weighted.stdout.close()
        if raw.wait() or weighted.wait() or compressed.returncode:
            fail(f"could not export the raw cis pixels of {sample}")
    counts = {}
    for line in counted.read_text().splitlines():
        name, number = line.rsplit(None, 1)
        counts[name] = int(number)
    largest = max(counts, key=counts.get, default=None)
    plan = {**heap_plan(counts[largest] if largest else 0, visible()), 'cis_pixels': sum(counts.values()),
            'largest': largest, 'largest_pixels': counts[largest] if largest else 0, 'resolution': resolution}
    java = java_command(tmp, plan['heap_gb'])
    code, text = run_capture([*java, 'pre', '-d', '-v', '-k', norm, '-r', ','.join(map(str, resolutions)), '-t', str(tmp),
                              str(pixels), str(hic), str(chrom_sizes)])
    skips, failed, zooms, odd = parse_pre_output(text)
    if 'OutOfMemoryError' in text:
        fail(oom_statement('Juicer pre', sample, plan, skips))
    if code or not hic.is_file():
        fail(f"Juicer pre failed for {sample}")
    # a chromosome the call does not ask for is no limit of it
    skips = [(c, r) for c, r in skips if not wanted or c in wanted]
    failed = [(n, c, r) for n, c, r in failed if not wanted or c in wanted]
    gaps = [{'chrom': c, 'resolution': r, 'because': 'heap'} for c, r in skips]
    gaps += [{'chrom': c, 'resolution': r, 'because': f'{n} failed'} for n, c, r in failed]
    gaps += [{'chrom': None, 'resolution': int(z) if z.isdigit() else None, 'because': 'zoom skipped'} for z in zooms]
    return hic, java, plan, gaps, pre_notes(skips, failed, zooms, odd, norm, plan['heap_gb'], counts)


def java_command(tmp, heap_gb):
    return ['java', f'-Djava.io.tmpdir={tmp}', f'-Xmx{heap_gb}g', '-jar', JAR]


def main(job_path, visible=visible_memory_bytes):
    job = json.loads(Path(job_path).read_text())
    params = job['params']
    inputs = job['inputs'].get('hic', []) + job['inputs'].get('matrix', [])
    if len(inputs) != 1:
        fail("bind one native .hic or one multi-resolution cooler")
    matrix = inputs[0]
    facts = matrix['facts']
    resolutions = [int(r) for r in params['resolutions']]
    norm = params['normalization']
    sizes = {str(c): int(n) for c, n in facts['reference']['chroms']}
    chroms = [str(c) for c in params['chroms']]
    unknown = [c for c in chroms if c not in sizes]
    if unknown:
        fail(f"chromosomes {unknown} are not in the map of {facts['sample']} ({', '.join(sizes)})")
    tmp, out = Path(job['tmp']), Path(job['output_dir'])
    source = Path(matrix['path'])
    gaps, notes, plan = [], [], None
    if matrix['type'] == 'matrix':
        if source.suffix not in ('.mcool', '.cool', '.hic'):
            fail(f"HiCCUPS preparation needs cooler or .hic raw pixels for {facts['sample']}")
        if facts['binning']['bin_size'] != min(resolutions) and source.suffix == '.cool':
            fail(f"HiCCUPS preparation needs a {min(resolutions)} bp cooler for {facts['sample']}")
        hic, java, plan, gaps, notes = prepare_cooler(source, tmp, resolutions, norm, facts['sample'], chroms, visible)
    else:
        missing = sorted(set(resolutions) - {int(r) for r in facts['resolutions']})
        if missing:
            fail(f"HiCCUPS resolutions {missing} are not in the .hic of {facts['sample']}")
        if norm not in facts['normalizations']:
            fail(f"the .hic of {facts['sample']} has no normalization {norm} (it has {facts['normalizations']})")
        hic = source
        plan = heap_plan(None, visible())
        java = java_command(tmp, plan['heap_gb'])
    calls = tmp / 'hiccups'
    cpu = job.get('accelerator') != 'cuda'
    command = [*java, 'hiccups', *(['--cpu'] if cpu else []), '--threads', str(job['nproc']),
               *(['-c', ','.join(chroms)] if chroms else []), '-r', ','.join(map(str, resolutions)), '-k', norm,
               '--ignore-sparsity', str(hic), str(calls)]
    code, said = run_capture(command)
    if 'OutOfMemoryError' in said:
        fail(oom_statement('HiCCUPS', facts['sample'], plan, [(g['chrom'], g['resolution']) for g in gaps
                                                              if g['because'] == 'heap']))
    missing, dropped, regions, other = scan_hiccups_output(said)
    missing = [(c, r) for c, r in missing if not chroms or c in chroms]
    dropped = [c for c in dropped if not chroms or c in chroms]
    stated = {(g['chrom'], g['resolution']) for g in gaps}
    notes = [*notes, *hiccups_notes(missing, dropped, regions, other, stated, norm)]
    gaps = [*gaps, *({'chrom': c, 'resolution': r, 'because': 'no vector'} for c, r in missing if (c, r) not in stated),
            *({'chrom': c, 'resolution': None, 'because': 'filter failed'} for c in dropped)]
    merged = calls / 'merged_loops.bedpe'
    if code or not merged.is_file():
        fail(f'juicer_tools hiccups exited with code {code}' + ('' if merged.is_file() else ' and wrote no merged_loops.bedpe')
             + ''.join(f'\n{note}' for note in notes))   # what it gave up on is said even when it called nothing
    lines = merged.read_text().splitlines()
    header = lines[0].split('\t')
    keep = [i for i, name in enumerate(header) if name not in DROP]
    where = 'result/hiccups_loops/' + str(facts['sample']) + '/'
    (out / where).mkdir(parents=True, exist_ok=True)
    aliases = (_chromnames.rename({line.split('\t')[i] for line in lines[1:] if line.strip() and not line.startswith('#')
                                  for i in (0, 3)}, list(sizes)) if matrix['type'] == 'matrix' else {})
    lengths = []
    with (out / where / 'loops.tsv').open('w') as sink, (out / where / 'loops.bedpe').open('w') as bedpe:
        sink.write('\t'.join(RENAME.get(header[i], header[i]) for i in keep) + '\n')
        for line in lines[1:]:
            if line.startswith('#') or not line.strip():
                continue
            fields = line.split('\t')
            for anchor in (0, 3):
                fields[anchor] = aliases.get(fields[anchor], fields[anchor])
            if fields[0] != fields[3]:
                continue   # HiCCUPS is intra-chromosomal; kept for safety
            sink.write('\t'.join(fields[i] for i in keep) + '\n')
            bedpe.write('\t'.join(fields[:6]) + '\n')
            lengths.append((int(fields[4]) + int(fields[5]) - int(fields[1]) - int(fields[2])) / 2)
    summary_path = (f"result/call_loops/fixed_reference/{facts['sample']}/summary.tsv"
                    if params.get('fixed_reference') else where + 'summary.tsv')
    (out / summary_path).parent.mkdir(parents=True, exist_ok=True)
    with (out / summary_path).open('w') as summary:
        view_header, view_value = ('\tview', '\tchrom') if params.get('fixed_reference') else ('', '')
        summary.write(f'sample\tcondition\tmetric\tvalue{view_header}\n')
        pair = f"{facts['sample']}\t{facts.get('condition') or ''}"
        summary.write(f"{pair}\tloop_count\t{len(lengths)}{view_value}\n")
        summary.write(f"{pair}\tloop_length_median_bp\t{median(lengths) if lengths else ''}{view_value}\n")
    version = next((l.split('version', 1)[1].strip() for l in lines[1:3] if 'version' in l), '1.22.01')
    detector = 'HiCCUPS'
    loop_facts = {'sample': facts['sample'], 'condition': facts.get('condition'), 'detector': detector,
                  'resolution': resolutions, 'binning': {'bin_size': int(params['bin_size'])},
                  'called_on': [{'sample': facts['sample'], 'condition': facts.get('condition'), 'matrix' if matrix['type'] == 'matrix' else 'hic': matrix['object_id'],
                                 'members': facts.get('members', [facts['sample']])}],
                  'derivation': {'method': 'juicer_tools hiccups', 'detector': detector, 'version': version,
                                 'resolutions': resolutions, 'bin_size': resolutions, 'normalization': norm, 'cpu': cpu,
                                 'input_format': source.suffix[1:],
                                 'coordinate_system': '0-based half-open',
                                 **({'not_called': gaps} if gaps else {})}}
    Path(job['result']).write_text(json.dumps({
        'files': {'loops': where + 'loops.tsv', 'summary': summary_path}, 'facts': {'loops': loop_facts},
        'stats': {'n_loops': len(lengths), 'command': ' '.join(command[:-2]) + ' <hic> <dir>',
                  'settings': {'backend': 'cpu' if cpu else 'cuda', **heap_settings(plan),
                               **({'not_called': gaps} if gaps else {})},
                  **({'not_called': gaps} if gaps else {}),
                  **({'data_notes': notes} if notes else {})}}))


def heap_settings(plan):
    """The heap the job ran with, and on the cooler route the need it was sized from and the cap it was held to (a
    native .hic reads stored vectors: it has no per-pixel need)."""
    return {'java_heap': f"-Xmx{plan['heap_gb']}g", 'java_heap_cap_gb': plan['cap_gb'],
            **({'java_heap_need_gb': plan['need_gb']} if plan['need_gb'] is not None else {})}


if __name__ == '__main__':
    main(sys.argv[1])
