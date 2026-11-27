"""Run calculate-cnv on one raw map and deliver the native CNV column."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import shutil
import sys
from posixpath import join

import cooler
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _chromnames  # noqa: E402  (the set's one spelling rule)


def uri_for_tracks(uri, gc, scratch):
    """Give the tool the track spelling of each chromosome using a read-only view."""
    import pyBigWig

    matrix = cooler.Cooler(uri)
    with pyBigWig.open(str(gc)) as track:
        names = track.chroms()
    renamed = _chromnames.rename(matrix.chromsizes.index, names, matrix.chromsizes.to_dict())
    if not renamed:
        return uri, {}
    if set(renamed.values()) & set(matrix.chromnames):
        raise ValueError("The map uses two spellings of the same chromosome.")
    view = scratch / "track-chromosomes.cool"
    with matrix.open() as source, h5py.File(view, "w") as sink:
        sink.attrs.update(source.attrs)
        chroms = sink.create_group("chroms")
        encoded = [renamed.get(name, name).encode() for name in matrix.chromnames]
        # Cooler decodes fixed-width chromosome names as text.
        chroms.create_dataset("name", data=encoded, dtype=f"S{max(map(len, encoded))}")
        chroms.create_dataset("length", data=source["chroms/length"][:])
        bins = sink.create_group("bins")
        # Strip the source ENUM metadata so Cooler reads names from the new chromosome table.
        bins.create_dataset("chrom", data=source["bins/chrom"][:], dtype="int32")
        for column in ("start", "end"):
            bins[column] = h5py.ExternalLink(matrix.filename, join(matrix.root, "bins", column))
        for group in ("pixels", "indexes"):
            sink[group] = h5py.ExternalLink(matrix.filename, join(matrix.root, group))
    return str(view), {value: name for name, value in renamed.items()}


def profile_tables(native, profile, summary, sample, chroms, spelling):
    """Copy the native numeric text verbatim and count the delivered profile bins."""
    counts = Counter()
    with native.open() as rows, profile.open("w") as out:
        out.write("sample\tchrom\tstart\tend\tCNV\n")
        for row in rows:
            chrom, start, end, value = row.rstrip("\n").split("\t")
            name = spelling.get(chrom, chrom)
            if not chroms or name in chroms:
                counts[name] += 1
                out.write(f"{sample}\t{name}\t{start}\t{end}\t{value}\n")
    with summary.open("w") as out:
        out.write("sample\tchrom\tn_profile_bins\n")
        for chrom in chroms or counts:
            out.write(f"{sample}\t{chrom}\t{counts[chrom]}\n")


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    (matrix,) = job["inputs"]["matrix"]
    params, facts = job["params"], matrix["facts"]
    assembly = facts["reference"]["assembly"]
    scratch = Path(job["tmp"])
    cache = scratch / "tracks"
    cache.mkdir()
    gc, *other_tracks = [Path(file["path"]) for file in job["references"][assembly]["registered_files"]]
    for track in (gc, *other_tracks):
        (cache / track.name).symlink_to(track)
    uri = str(matrix["path"]) + ("::" + matrix["internal"] if matrix["internal"] else "")
    uri, spelling = uri_for_tracks(uri, gc, scratch)
    native, log = scratch / "profile.bedGraph", scratch / "calculate-cnv.log"
    command = ["calculate-cnv", "-H", uri, "-g", assembly, "-e", params["cnv_enzyme"],
               "--cachefolder", str(cache), "--output", str(native), "--logFile", str(log)]
    code = subprocess.run(command).returncode
    if code or not native.is_file():
        if log.is_file():
            print(log.read_text(), file=sys.stderr)
        raise RuntimeError(f"calculate-cnv exited with code {code} and produced no usable profile")
    sample = facts["sample"]
    directory = Path("result", "hic_cnv_profile", sample)
    files = {name: directory / f"{name}.tsv" for name in ("profile", "summary")}
    staging = Path(job["output_dir"])
    (staging / directory).mkdir(parents=True)
    profile_tables(native, staging / files["profile"], staging / files["summary"],
                   sample, params["chroms"], spelling)
    files["native"] = Path("native", "profile.bedGraph")
    (staging / files["native"]).parent.mkdir()
    shutil.move(native, staging / files["native"])
    Path(job["result"]).write_text(json.dumps({
        "files": {key: str(value) for key, value in files.items()},
        "facts": {"native": {"track_spelling": spelling}},
        "stats": {"command": command},
    }))


if __name__ == "__main__":
    main(sys.argv[1])
