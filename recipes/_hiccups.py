"""Juicer Tools 1.22.01 HiCCUPS in the CustardPy 3.6.1 image (loop_calls): the commands, the heap rule and
what is read from Juicer's output.

- native .hic: `java -jar juicer_tools.1.22.01.jar hiccups [--cpu] --threads N [-c chroms] -r <res> -k <norm>
  --ignore-sparsity <hic> <dir>` (CustardPy call_HiCCUPS.sh calls the same jar with -r 5000,10000,25000 and
  --ignore-sparsity, on the GPU). With a CUDA device in the job (hicrun HICRUN_GPU; job.json backend cuda) the jar's
  GPU path runs; otherwise `--cpu`, which searches within 8 Mb of the diagonal. Both paths
  read the same pixels; a few calls at the FDR edge differ (GPU single precision);
- a cooler: the raw cis pixels of the finest requested layer are dumped with hictk, Juicer pre builds the requested
  resolutions with KR (`pre -d -v -k KR -r <res>`), then HiCCUPS as above. Juicer pre computes a chromosome's vector only
  when its pixel records x 1000 bytes fit the heap, so the heap is sized from the largest chromosome;
- the loop list is Juicer's merged_loops.bedpe (all resolutions merged by Juicer).
Every chromosome and resolution Juicer gave up on is read from its output and returned as gaps with a sentence."""
import math
import re
import subprocess
from pathlib import Path

JAR = '/opt/juicer/juicer_tools.1.22.01.jar'
HICTK = '/opt/micromamba/envs/hictk/bin/hictk'
GB = 2 ** 30
MIN_HEAP_GB = 16
BYTES_PER_RECORD = 1000   # Juicer 1.22.01 NormalizationCalculations.isEnoughMemory: records * 1000 < Runtime.maxMemory()
MAX_MEMORY_SHARE = 1.04   # maxMemory() is 0.967 x -Xmx under the Serial GC
MARGIN_GB = 2
HEADROOM_GB = 2
RENAME = {'#chr1': 'chrom1', 'x1': 'start1', 'x2': 'end1', 'chr2': 'chrom2', 'y1': 'start2', 'y2': 'end2'}
DROP = {'name', 'score', 'strand1', 'strand2', 'color'}

ZOOM = re.compile(r'Calculating norms for zoom BP_(\d+)')
SKIPPED = re.compile(r'Not enough memory, skipping (\S+?)(?=Calculating norms for zoom|\s|$)')
FAILED = re.compile(r'FAILED (\w+) normalization of (\S+) at BP_(\d+)')
ZOOM_SKIPPED = re.compile(r'skipping zoom ?(\w+)')
MEMORY_LINE = re.compile(r'memory', re.IGNORECASE)
NO_VECTOR = re.compile(r'Data not available for (\S+) at (\d+) resolution')
FILTER_FAILED = re.compile(r'Unable to remove low mapQ entries for (\S+)')
NO_DATA_REGION = 'No data in map region'
SUSPECT = re.compile(r'error|exception|fail|unable|invalid|not available|not found|do not have|discard|exiting|'
                     r'too sparse|cannot|could not|memory|warn|no data', re.IGNORECASE)
HARMLESS = re.compile(r'sun\.reflect|Development mode|You are using the CPU version|You are restricting the regions|'
                      r'Unable to assess map sparsity|^at \S+\(|^\.\.\. \d+ more')


def run_capture(command, log):
    """Run, copy its output to the job log, return (exit code, text)."""
    print(' '.join(map(str, command)), flush=True)
    seen = []
    with subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors='replace') as proc:
        for line in proc.stdout:
            if not line.startswith(('\tat ', '    at ')) and not re.match(r'^\d+% $', line):
                log.write(line)
            seen.append(line)
    log.flush()
    return proc.returncode, ''.join(seen)


def visible_memory_bytes(cgroup_file='/proc/self/cgroup', cgroup_root='/sys/fs/cgroup', meminfo='/proc/meminfo'):
    """The memory the job can still use: the least over the cgroup path of memory.max minus memory in use (less page
    cache); else MemAvailable."""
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
    need = None if max_records is None else math.ceil(max_records * BYTES_PER_RECORD * MAX_MEMORY_SHARE / GB) + MARGIN_GB
    cap = max(1, int(visible_bytes // GB) - HEADROOM_GB)
    return {'need_gb': need, 'cap_gb': cap, 'heap_gb': max(1, min(max(need or 0, MIN_HEAP_GB), cap))}


def parse_pre_output(text):
    """(memory skips [(chrom, res)], failed balances [(norm, chrom, res)], skipped zooms, other memory lines)."""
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


def scan_hiccups_output(text):
    """([(chrom, res)] without a vector, [chrom] whose loops the post-processing filter dropped, number of 'No data in
    map region' lines, [other error-like lines])."""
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


def java_command(tmp, heap_gb):
    return ['java', f'-Djava.io.tmpdir={tmp}', f'-Xmx{heap_gb}g', '-jar', JAR]


def prepare_cooler(uri, tmp, resolutions, norm, log, visible=visible_memory_bytes):
    """Raw cis pixels of the cooler layer `uri` (the finest requested resolution) -> Juicer pre .hic with `norm`.
    Returns (hic path, heap plan, gaps, notes)."""
    hic = tmp / 'converted.hic'
    chrom_sizes = tmp / 'chrom.sizes'
    with chrom_sizes.open('w') as handle:
        subprocess.run([HICTK, 'dump', uri, '--table', 'chroms'], stdout=handle, check=True)
    pixels = tmp / 'pixels.short.gz'
    counted = tmp / 'cis-pixels-per-chromosome.tsv'
    dump = [HICTK, 'dump', uri, '--cis-only', '--join', '--sorted']
    short = ('BEGIN { OFS="\t" } {n[$1]++; print 0,$1,$2,0,1,$4,$5,1,$7} END { for (c in n) print c, n[c] > counts }')
    print(' | '.join((' '.join(dump), f"awk -v counts={counted} '{short}'", 'gzip -1')), flush=True)
    with pixels.open('wb') as sink, subprocess.Popen(dump, stdout=subprocess.PIPE) as raw:
        with subprocess.Popen(['awk', '-v', f'counts={counted}', short], stdin=raw.stdout, stdout=subprocess.PIPE) as w:
            raw.stdout.close()
            zipped = subprocess.run(['gzip', '-1'], stdin=w.stdout, stdout=sink)
            w.stdout.close()
        if raw.wait() or w.wait() or zipped.returncode:
            raise RuntimeError(f'could not export the raw cis pixels of {uri} with hictk dump')
    counts = {}
    for line in counted.read_text().splitlines():
        name, number = line.rsplit(None, 1)
        counts[name] = int(number)
    largest = max(counts, key=counts.get, default=None)
    plan = {**heap_plan(counts[largest] if largest else 0, visible()), 'cis_pixels': sum(counts.values()),
            'largest': largest, 'largest_pixels': counts[largest] if largest else 0}
    code, text = run_capture([*java_command(tmp, plan['heap_gb']), 'pre', '-d', '-v', '-k', norm, '-r',
                              ','.join(map(str, resolutions)), '-t', tmp, pixels, hic, chrom_sizes], log)
    skips, failed, zooms, odd = parse_pre_output(text)
    if 'OutOfMemoryError' in text:
        raise MemoryError(f'Juicer pre ran out of Java heap ({plan["heap_gb"]} GB; the largest chromosome '
                          f'{largest} has {plan["largest_pixels"]:,} cis pixels, Juicer needs about 1000 bytes per pixel; '
                          f'the job could use {plan["cap_gb"]} GB). Run where more memory is free.')
    if code or not hic.is_file():
        raise RuntimeError(f'Juicer pre failed (exit {code}); see log.txt')
    pixels.unlink()
    gaps = [{'chrom': c, 'resolution': r, 'because': f'Juicer pre had too little heap for {norm} '
             f'({plan["heap_gb"]} GB; about {math.ceil(counts.get(c, 0) * BYTES_PER_RECORD / GB)} GB needed)'}
            for c, r in skips]
    gaps += [{'chrom': c, 'resolution': r, 'because': f'Juicer pre: {n} balancing failed'} for n, c, r in failed]
    gaps += [{'chrom': None, 'resolution': int(z) if z.isdigit() else None, 'because': 'Juicer pre skipped this zoom'}
             for z in dict.fromkeys(zooms)]
    notes = [f'Juicer pre printed a memory message: {line!r}' for line in odd]
    return hic, plan, gaps, notes


def call(hic, out_dir, tmp, resolutions, norm, chroms, threads, log, plan=None, visible=visible_memory_bytes, gpu=False):
    """Run HiCCUPS on a .hic (on the GPU when `gpu`, else `--cpu`); returns (loops rows as dicts with the merged_loops
    columns, gaps, notes, command). The heap rule is the same on both paths."""
    plan = plan or heap_plan(None, visible())
    command = [*java_command(tmp, plan['heap_gb']), 'hiccups', *([] if gpu else ['--cpu']), '--threads', str(threads),
               *(['-c', ','.join(chroms)] if chroms else []), '-r', ','.join(map(str, resolutions)), '-k', norm,
               '--ignore-sparsity', hic, out_dir]
    code, said = run_capture(command, log)
    if 'OutOfMemoryError' in said:
        raise MemoryError(f'HiCCUPS ran out of Java heap ({plan["heap_gb"]} GB); run where more memory is free')
    if gpu and 'GPU/CUDA Installation Not Detected' in said:
        raise RuntimeError('HiCCUPS found no CUDA device (Juicer: GPU/CUDA Installation Not Detected): HICRUN_GPU '
                           'names a device this host or job cannot use; unset HICRUN_GPU for the CPU path (--cpu)')
    missing, dropped, regions, other = scan_hiccups_output(said)
    missing = [(c, r) for c, r in missing if not chroms or c in chroms]
    dropped = [c for c in dropped if not chroms or c in chroms]
    gaps = [{'chrom': c, 'resolution': r, 'because': f'HiCCUPS found no {norm} vector'} for c, r in missing]
    gaps += [{'chrom': c, 'resolution': None, 'because': 'HiCCUPS post-processing filter failed; every loop of the '
              'chromosome dropped'} for c in dropped]
    notes = []
    if regions:
        notes.append(f'HiCCUPS printed `{NO_DATA_REGION}` {regions} times: it called nothing in those regions (it names '
                     'neither the chromosome nor the resolution)')
    notes += [f'HiCCUPS printed: {line!r}' for line in other[:5]]
    if len(other) > 5:
        notes.append(f'HiCCUPS printed {len(other) - 5} more error-like lines; see log.txt')
    merged = Path(out_dir) / 'merged_loops.bedpe'
    if code or not merged.is_file():
        raise RuntimeError(f'juicer_tools hiccups exited with code {code}'
                           + ('' if merged.is_file() else ' and wrote no merged_loops.bedpe') + '; '
                           + '; '.join(f'{g["chrom"]} {kb(g["resolution"])}: {g["because"]}' for g in gaps))
    lines = merged.read_text().splitlines()
    if not lines or not lines[0].strip():
        # Juicer writes an empty merged_loops.bedpe (no header) when it calls nothing: zero loops, not a failure
        return [], gaps, notes + ['HiCCUPS wrote an empty merged_loops.bedpe: it called no loop'], \
            ' '.join(map(str, command[:-2])) + ' <hic> <dir>'
    header = lines[0].split('\t')
    keep = [i for i, name in enumerate(header) if name not in DROP]
    rows = []
    for line in lines[1:]:
        if line.startswith('#') or not line.strip():
            continue
        f = line.split('\t')
        if f[0] != f[3]:
            continue
        rows.append({RENAME.get(header[i], header[i]): f[i] for i in keep})
    return rows, gaps, notes, ' '.join(map(str, command[:-2])) + ' <hic> <dir>'
