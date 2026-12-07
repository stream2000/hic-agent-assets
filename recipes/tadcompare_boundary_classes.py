"""Run the original Bioconductor operator on two raw cis maps in the TADCompare image. A named chromosome scope
(autosomes, all_nuclear, ...) is resolved here on each map's names by the set's one rule (_chroms.scope_names; the
image's Python has no third-party package), and the R program reads the chromosomes it gives."""
import csv
import json
import subprocess
import sys
from pathlib import Path

from _chroms import _bare, part_of, scope_names, set_contig_base, split_parts


# Inline the R program so its source is included in the Python recipe's job key.
_TADCOMPARE = r"""
suppressPackageStartupMessages({library(jsonlite); library(rhdf5); library(TADCompare); library(parallel)})
job <- fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
p <- job$params
maps <- job$inputs$maps
if (length(maps) < 2L) stop("TADCompare needs at least two registered maps")

groups <- vapply(maps, function(m) m$group, "")
condition <- unique(groups)
if (length(maps) == 2L && is.null(p$reference_condition)) {
  first <- 1L
  second <- 2L
} else {
  if (length(condition) != 2L) stop("select two maps or maps of exactly two conditions")
  reference <- if (is.null(p$reference_condition)) condition[1] else p$reference_condition
  if (!(reference %in% condition)) stop("reference_condition is absent from the selected maps")
  first <- which(groups == reference)
  second <- which(groups != reference)
}

read_map <- function(m) {
  uri <- strsplit(m$path, "::", fixed = TRUE)[[1]]
  m$file <- uri[1]
  m$root <- if (length(uri) == 1L) "" else sub("/$", "", uri[2])
  read <- function(path) h5read(m$file, paste0(m$root, "/", path))
  names <- as.character(read("chroms/name"))
  m$keys <- bare(names)
  if (anyDuplicated(m$keys)) stop("ambiguous chromosome aliases in ", m$label)
  attrs <- h5readAttributes(m$file, if (m$root == "") "/" else m$root, bit64conversion = "double")
  if (!isTRUE(as.numeric(attrs[["bin-size"]]) == p$resolution)) {
    stop("expected fixed ", p$resolution, " bp bins in ", m$label)
  }
  m$lengths <- setNames(as.numeric(read("chroms/length")), m$keys)
  m$offset <- as.numeric(read("indexes/chrom_offset"))
  m
}

bare <- function(x) {
  x <- sub("^chr", "", x, ignore.case = TRUE)
  x[tolower(x) %in% c("m", "mt")] <- "MT"
  x
}

# Keep the upper triangle and give TADCompare bin-start coordinates in bp.
# A full-square cooler stores the same upper triangle, so b2 >= b1 applies to both storage modes.
read_pixels <- function(m, k) {
  read <- function(path, ids) {
    as.numeric(h5read(m$file, paste0(m$root, "/", path), index = list(ids), bit64conversion = "double"))
  }
  lo <- m$offset[k]
  hi <- m$offset[k + 1L]
  starts <- read("bins/start", seq.int(lo + 1, hi))
  offset <- read("indexes/bin1_offset", c(lo + 1, hi + 1))
  rows <- seq_len(offset[2] - offset[1]) + offset[1]
  if (!length(rows)) return(data.frame(start1 = numeric(), start2 = numeric(), count = numeric()))
  b1 <- read("pixels/bin1_id", rows)
  b2 <- read("pixels/bin2_id", rows)
  count <- read("pixels/count", rows)
  keep <- b2 >= b1 & b2 < hi
  data.frame(start1 = starts[b1[keep] - lo + 1], start2 = starts[b2[keep] - lo + 1], count = count[keep])
}

pool_pixels <- function(side, key) {
  pixels <- lapply(maps[side], function(m) read_pixels(m, match(key, m$keys)))
  if (length(pixels) == 1L) return(pixels[[1]])
  combined <- do.call(rbind, pixels)
  if (!nrow(combined)) return(combined)
  pooled <- aggregate(count ~ start1 + start2, data = combined, FUN = sum)
  pooled[order(pooled$start1, pooled$start2), ]
}

maps <- lapply(maps, read_map)
chrom_names <- as.character(h5read(maps[[first[1]]]$file, paste0(maps[[first[1]]]$root, "/chroms/name")))
key_names <- setNames(chrom_names, bare(chrom_names))
common <- Reduce(intersect, lapply(maps, function(m) m$keys))
requested <- unlist(p$chroms)
scope <- unique(bare(requested))
missing <- setdiff(scope, common)
if (length(missing)) stop("chromosomes missing from at least one selected map: ", paste(missing, collapse = ", "))
if (!length(scope)) stop("the selected maps share no chromosomes to score")

pre_tads <- p$pre_tads
if (!is.null(pre_tads)) {
  if (length(pre_tads) != 2L) stop("pre_tads needs one list of intervals for each side")
  pre_tads <- lapply(pre_tads, function(rows) {
    table <- if (length(rows)) do.call(rbind, lapply(rows, as.data.frame)) else
      data.frame(chr = character(), start = numeric(), end = numeric())
    if (!all(c("chr", "start", "end") %in% names(table))) stop("pre_tads rows need chr, start and end")
    table[, c("chr", "start", "end")]
  })
}
min_bins <- 2L * p$window_size + 1L
skipped <- list()
for (key in unlist(job$scope_absent)) skipped[[key]] <- "absent from at least one selected map"
# Chromosomes are independent TADCompare calls: run them on job$nproc cores (mclapply forks; each child reads its own
# pixels), then keep the results in chromosome order, so the tables are the same as the serial loop gives.
score_chrom <- function(key) {
  chrom <- key_names[[key]]
  lengths <- vapply(maps, function(m) m$lengths[[key]], 0)
  if (length(unique(lengths)) != 1L) stop(chrom, ": chromosome lengths differ across maps")
  n_bins <- ceiling(lengths[1] / p$resolution)
  if (n_bins < min_bins) {
    return(list(chrom = chrom, skip = sprintf("%d bins, at least %d needed for the scoring window", n_bins, min_bins)))
  }
  a <- pool_pixels(first, key)
  b <- pool_pixels(second, key)
  if (!nrow(a) || !nrow(b)) return(list(chrom = chrom, skip = "one or both maps have no cis pixels on this chromosome"))
  regions <- if (is.null(pre_tads)) NULL else lapply(pre_tads, function(x) x[bare(x$chr) == key, , drop = FALSE])
  if (!is.null(regions) && !any(vapply(regions, nrow, 1L))) regions <- NULL
  res <- tryCatch(
    TADCompare(a, b, resolution = p$resolution, z_thresh = p$z_thresh, window_size = p$window_size,
               gap_thresh = p$gap_thresh, pre_tads = regions)$TAD_Frame,
    error = function(e) {
      if (grepl("too small", conditionMessage(e), fixed = TRUE)) return(conditionMessage(e))
      stop(chrom, ": ", conditionMessage(e), call. = FALSE)
    }
  )
  if (is.character(res)) return(list(chrom = chrom, skip = res))
  res$chrom <- rep(chrom, nrow(res))
  list(chrom = chrom, frame = res)
}
cores <- max(1L, min(length(scope), as.integer(if (is.null(job$nproc)) 1L else job$nproc)))
scored <- if (cores > 1L) mclapply(scope, score_chrom, mc.cores = cores, mc.preschedule = FALSE) else
  lapply(scope, score_chrom)
frames <- list()
for (r in scored) {
  if (inherits(r, "try-error")) stop(as.character(r), call. = FALSE)
  if (!is.null(r$skip)) skipped[[r$chrom]] <- r$skip else frames[[r$chrom]] <- r$frame
}
if (!length(frames)) {
  stop("TADCompare could score no chromosomes: ", paste(names(skipped), skipped, collapse = "; "))
}
table <- do.call(rbind, frames)
table$condition_a <- rep(groups[first[1]], nrow(table))
table$condition_b <- rep(groups[second[1]], nrow(table))
table <- table[, c("condition_a", "condition_b", "chrom", "Boundary", "Type", "Differential",
                   "Enriched_In", "Gap_Score", "TAD_Score1", "TAD_Score2")]
types <- c("Non-Differential", "Shifted", "Merge", "Split", "Complex", "Strength Change")
counts <- as.data.frame(table(factor(table$Type, levels = union(types, na.omit(table$Type))), useNA = "ifany"),
                        responseName = "Count", stringsAsFactors = FALSE)
names(counts)[1] <- "Type"
counts$share <- if (nrow(table)) counts$Count / nrow(table) else NA_real_
# which map each class's rows are stronger in (the package's Enriched_In: the map with the larger boundary score)
side <- function(m) vapply(seq_len(nrow(counts)), function(i)
  sum(table$Type %in% counts$Type[i] & table$Enriched_In %in% m), 0L)
counts$n_stronger_in_matrix1 <- side("Matrix 1")
counts$n_stronger_in_matrix2 <- side("Matrix 2")
counts$condition_a <- groups[first[1]]
counts$condition_b <- groups[second[1]]
counts$n_boundaries <- nrow(table)

dir.create(job$out_dir, recursive = TRUE, showWarnings = FALSE)
files <- list(boundaries = file.path(job$out_dir, "boundaries.tsv"),
              counts = file.path(job$out_dir, "type_counts.tsv"))
write_tsv <- function(frame, path) write.table(frame, path, sep = "	", row.names = FALSE, quote = FALSE, na = "")
write_tsv(table, files$boundaries)
write_tsv(counts, files$counts)
labels <- vapply(maps, function(m) m$label, "")
type_names <- ifelse(is.na(counts$Type), "unclassified", as.character(counts$Type))
type_notes <- paste(type_names, counts$Count, sep = " = ", collapse = ", ")
notes <- c(sprintf("TADCompare matrix 1 (%s) uses %s. Matrix 2 (%s) uses %s.",
                   groups[first[1]], paste(labels[first], collapse = ", "),
                   groups[second[1]], paste(labels[second], collapse = ", ")),
           sprintf("%d boundary rows on %d chromosomes. Counts include each returned row.",
                   nrow(table), length(frames)),
           paste0("Rows by package class: ", type_notes, "."))
for (c in names(skipped)) notes <- c(notes, sprintf("%s: %s.", c, skipped[[c]]))
facts <- list(matrix1 = as.list(labels[first]), matrix2 = as.list(labels[second]), tool = "TADCompare 1.20.0",
              chroms = job$scope_spec,
              chromosomes_scored = as.list(names(frames)), chromosomes_skipped = skipped, n_boundaries = nrow(table))
write(toJSON(list(tables = files, facts = facts, notes = as.list(notes)), auto_unbox = TRUE), job$result)
"""


# Each map's chromosome names, in its own order (rhdf5; the R program reads them again with the pixels).
_NAMES = r"""
suppressPackageStartupMessages({library(jsonlite); library(rhdf5)})
job <- fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
names <- lapply(job$inputs$maps, function(m) {
  uri <- strsplit(m$path, "::", fixed = TRUE)[[1]]
  root <- if (length(uri) == 1L) "" else sub("/$", "", uri[2])
  as.character(h5read(uri[1], paste0(root, "/chroms/name")))   # a JSON array of strings, also for one name
})
cat(toJSON(names))
"""


def shared_scope(names_per_map, spec, nuclear=None, notes=None):
    """(the chromosomes of `spec` that every map has, in the first map's names; those the scope selects on some map but
    not on every one): each map resolves the scope on its own names (scope_names), matched by bare name ('1' ~ 'chr1').
    A list is passed on as given (the R program says which names a map lacks)."""
    if isinstance(spec, (list, tuple)):
        return list(spec), []
    per_map = [{_bare(n) for n in scope_names(names, spec, nuclear, notes)} for names in names_per_map]
    every = set.intersection(*per_map)
    chosen = [n for n in names_per_map[0] if _bare(n) in every]
    some = set.union(*per_map) - every
    absent = [n for names in names_per_map for n in names if _bare(n) in some]
    return chosen, list(dict.fromkeys(_bare(n) for n in absent))


def finish(job, notes):
    """After R: the scope notes (the registration's nuclear chromosomes taken for a map whose chromosomes are not
    numbered) join the result's notes, and parts.tsv gives type_counts.tsv per chromosome part (the autosomes and X
    apart) where the chromosomes R scored or skipped fall in more than one part. The parts are taken on the names R
    wrote (the reference map's spelling), so a scope given as '1', 'X' on a 'chr1' map counts every row; each part's
    shares have its own rows as the denominator, and a part names the chromosomes scored (with or without boundary
    rows) apart from those skipped."""
    result = json.loads(Path(job['result']).read_text())
    result['notes'] = list(result.get('notes') or []) + notes
    facts = result.get('facts') or {}
    scored = [str(c) for c in facts.get('chromosomes_scored') or []]
    skipped = {str(c): why for c, why in (facts.get('chromosomes_skipped') or {}).items()}
    with open(result['tables']['boundaries']) as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    with open(result['tables']['counts']) as handle:
        types = [r['Type'] for r in csv.DictReader(handle, delimiter='\t')]
    absent = {_bare(c) for c in job.get('scope_absent') or []}   # out of scope: not every map has it
    parts = split_parts(scored + [c for c in skipped if _bare(c) not in absent])
    if parts:
        of = part_of([r['chrom'] for r in rows], parts)
        if '' in of:
            raise RuntimeError(f"boundary rows on chromosomes in no part: {sorted({r['chrom'] for r, p in zip(rows, of) if not p})}")
        out = []
        for name, members in parts.items():
            mine = [r for r, p in zip(rows, of) if p == name]
            done = [c for c in members if c in scored]
            for kind in types:
                n = sum(r['Type'] == kind for r in mine)
                out.append({'part': name, 'chroms': ', '.join(done),
                            'chroms_skipped': ', '.join(c for c in members if c not in scored),
                            'Type': kind, 'Count': n, 'share': n / len(mine) if mine else '', 'n_boundaries': len(mine),
                            'n_stronger_in_matrix1': sum(r['Type'] == kind and r['Enriched_In'] == 'Matrix 1' for r in mine),
                            'n_stronger_in_matrix2': sum(r['Type'] == kind and r['Enriched_In'] == 'Matrix 2' for r in mine)})
        path = Path(job['out_dir']) / 'parts.tsv'
        with open(path, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out[0]), delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(out)
        result['tables']['parts'] = str(path)
    Path(job['result']).write_text(json.dumps(result))


if __name__ == '__main__':
    job = json.loads(Path(sys.argv[1]).read_text())
    set_contig_base(job.get('contig_base'))
    spec = job['params'].get('chroms', 'all_nuclear')
    names = json.loads(subprocess.run(['Rscript', '--vanilla', '-', sys.argv[1]], input=_NAMES, text=True, check=True,
                                      capture_output=True).stdout)
    notes = []
    chosen, absent = shared_scope(names, spec, job.get('nuclear_chromosomes'), notes)
    if not chosen:
        sys.exit(f'chroms {spec!r} selects no chromosome every selected map has (the first has {names[0][:12]})')
    job['params']['chroms'] = chosen
    job.update(scope_spec=spec if isinstance(spec, str) else list(spec), scope_absent=absent)
    scoped = Path(job.get('tmp') or job['out_dir']) / 'job.scoped.json'
    scoped.parent.mkdir(parents=True, exist_ok=True)
    scoped.write_text(json.dumps(job))
    subprocess.run(['Rscript', '--vanilla', '-', str(scoped)], input=_TADCOMPARE, text=True, check=True)
    finish(job, notes)
