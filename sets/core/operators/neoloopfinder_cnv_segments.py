"""Deliver seeded NeoLoopFinder segments in the input map's coordinates."""
from collections import Counter
from pathlib import Path
import csv
import json
import os
import subprocess
import sys


def segment_tables(native, segments, states, summary, sample, chroms, lengths, spelling, ploidy):
    counts, spans = Counter(), Counter()
    with native.open() as rows, segments.open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample", "chrom", "start", "end", "copy_number_state"])
        for chrom, start, end, state in csv.reader(rows, delimiter="\t"):
            name = spelling.get(chrom, chrom)
            if chroms and name not in chroms:
                continue
            start, end, state = int(start), min(int(end), lengths[name]), int(state)
            writer.writerow([sample, name, start, end, state])
            counts[state] += 1
            spans[state] += end - start

    with states.open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample", "copy_number_state", "n_segments", "span_bp"])
        for state in sorted(counts):
            writer.writerow([sample, state, counts[state], spans[state]])
    non_neutral = sum(span for state, span in spans.items() if state not in (0, ploidy))
    nonzero = sum(spans.values()) - spans[0]
    with summary.open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["sample", "neutral_state", "state_zero_bp", "non_neutral_bp",
                         "nonzero_state_bp", "fraction_non_neutral"])
        writer.writerow([sample, ploidy, spans[0], non_neutral, nonzero,
                         non_neutral / nonzero if nonzero else ""])


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    (profile,) = job["inputs"]["profile"]
    facts, params = profile["facts"], job["params"]
    sample = facts["sample"]
    lengths = dict(facts["reference"]["chroms"])
    output, log = (Path(job["tmp"]) / name for name in ("segments.bedGraph", "segment-cnv.log"))
    command = [
        sys.executable, str(Path(__file__).with_name("seed_segment_cnv.py")), "--seed", str(params["cnv_seed"]),
        "--cnv-file", profile["path"], "--binsize", str(facts["binning"]["bin_size"]),
        "--ploidy", str(params["cnv_ploidy"]), "--cbs-pvalue", "1e-5",
        "--max-dist", "4", "--min-diff", "0.4", "--min-segment-size", "3",
        "--nproc", "1", "--output", str(output), "--logFile", str(log),
    ]
    code = subprocess.run(command, env={**os.environ, "PYTHONHASHSEED": "0"}).returncode
    if code or not output.is_file():
        if log.is_file():
            print(log.read_text(), file=sys.stderr)
        raise RuntimeError(f"segment-cnv exited with code {code} and produced no usable segments")
    directory = Path("result", "hic_cnv_profile", sample)
    files = {name: directory / f"{name}.tsv" for name in ("segments", "segment_states", "segment_summary")}
    staging = Path(job["output_dir"])
    (staging / directory).mkdir(parents=True)
    segment_tables(output, *(staging / path for path in files.values()), sample, params["chroms"],
                   lengths, facts["track_spelling"], params["cnv_ploidy"])
    Path(job["result"]).write_text(json.dumps({
        "files": {key: str(value) for key, value in files.items()},
        "stats": {"command": command},
    }))


if __name__ == "__main__":
    main(sys.argv[1])
