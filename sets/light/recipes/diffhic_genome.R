# differential_contacts: genome-wide differential bin pairs between conditions with replicates, by diffHic's own
# procedure (diffHic User's Guide, Bioconductor diffHic 1.42.0, the copy shipped in the bioconductor-diffhic-1.42.0
# image: doc/diffHicUsersGuide.pdf). Runs as `Rscript diffhic_genome.R job.json` (images.yaml interpreter).
#
# Port of sets/core/operators/diffhic_bin_pairs.R (tag compile-final-20261126), which tested one region; here every
# bin pair of the chosen chromosomes, cis and trans, is in one fit and one BH family. Steps, as the guide gives them:
#   3.2  bin-pair counts: every bin pair with a count in some library (the cooler layer's raw `count`), the library
#        size `totals` = the library's summed counts over the chosen chromosomes (diagonal included)
#   4.2.1 filter direct: average abundance above log2(min_fold) + the median inter-chromosomal abundance (filterDirect);
#        filter average (guide 4.1.1, the old region measure): aveLogCPM >= aveLogCPM(min_mean_count)
#   4.6  filterDiag: bin pairs on the diagonal removed (drop_diagonal)
#   5.2.1 loess offsets: csaw normOffsets (in csaw 1.44, the version in this image, normOffsets is the loess method; TMM is normFactors)
#   6.2  estimateDisp (common, trended, tagwise NB dispersion); 6.3 glmQLFit(robust = TRUE)
#   7.1  glmQLFTest of each condition against the reference; 7.2.2 BH over every tested bin pair of a contrast
suppressMessages({library(diffHic); library(edgeR); library(csaw); library(jsonlite); library(rhdf5)})
options(digits = 15, scipen = 100)

job <- fromJSON(commandArgs(trailingOnly = TRUE)[1], simplifyVector = FALSE)
p <- job$params
out <- job$out_dir
dir.create(out, recursive = TRUE, showWarnings = FALSE)
maps <- job$inputs$maps
labels <- vapply(maps, function(m) m$label, "")
groups <- vapply(maps, function(m) m$group, "")
units <- vapply(maps, function(m) if (is.null(m$unit)) m$label else as.character(m$unit), "")
pairs <- vapply(maps, function(m) if (is.null(m$pair_with)) "" else as.character(m$pair_with), "")

ref <- p$reference_condition
if (is.null(ref)) stop("name reference_condition (the control every other condition is tested against); it is never guessed")
if (!(ref %in% groups)) stop("reference_condition ", ref, " is not among the selected maps' conditions (", paste(unique(groups), collapse = ", "), ")")
others <- setdiff(unique(groups), ref)
if (!length(others)) stop("select maps of at least two conditions")
n_per <- table(factor(groups, levels = c(ref, others)))
if (any(n_per < 2))
  stop("the test is replicate-aware (edgeR dispersion between replicates): every condition needs at least 2 libraries; ",
       paste(names(n_per), n_per, sep = " has ", collapse = ", "))

bare <- function(x) { x <- sub("^chr", "", x, ignore.case = TRUE); ifelse(toupper(x) %in% c("M", "MT"), "MT", x) }
is_autosome <- function(x) { b <- bare(x); grepl("^[0-9]+$", b) & suppressWarnings(as.numeric(b)) <= 200 }

read_cooler <- function(uri) {
  parts <- strsplit(uri, "::", fixed = TRUE)[[1]]
  file <- parts[1]; root <- if (length(parts) > 1) sub("/$", "", parts[2]) else ""
  get <- function(name) as.vector(h5read(file, paste0(root, "/", name), bit64conversion = "double"))
  chroms <- data.frame(name = as.character(get("chroms/name")), length = as.numeric(get("chroms/length")))
  bchrom <- h5read(file, paste0(root, "/bins/chrom"))
  bchrom <- if (is.factor(bchrom)) as.character(bchrom) else chroms$name[as.integer(bchrom) + 1L]
  bins <- data.frame(chrom = bchrom, start = as.numeric(get("bins/start")), end = as.numeric(get("bins/end")))
  pix <- data.frame(b1 = get("pixels/bin1_id") + 1, b2 = get("pixels/bin2_id") + 1, count = get("pixels/count"))
  h5closeAll()
  list(chroms = chroms, bins = bins, pixels = pix)
}

coolers <- lapply(maps, function(m) read_cooler(m$path))
grid <- coolers[[1]]$bins
for (i in seq_along(coolers)[-1])
  if (!identical(coolers[[i]]$bins, grid))
    stop("maps ", labels[1], " and ", labels[i], " have different bin grids; the test needs the same bins (one assembly, one resolution)")
if (any(vapply(coolers, function(cl) any(cl$pixels$count != round(cl$pixels$count)), TRUE)))
  stop("the maps hold non-integer pixel values; diffHic models raw read-pair counts (a corrected-signal map cannot be tested)")

names_all <- coolers[[1]]$chroms$name
spec <- p$chroms
chosen <- if (is.list(spec) || length(spec) > 1) {
  want <- bare(unlist(spec)); hit <- names_all[bare(names_all) %in% want]
  miss <- setdiff(want, bare(hit)); if (length(miss)) stop("chromosomes ", paste(miss, collapse = ", "), " are not in the maps")
  hit
} else if (identical(spec, "all")) names_all else if (identical(spec, "autosomes")) names_all[is_autosome(names_all)] else if (identical(spec, "all_nuclear")) {
  names_all[!(bare(names_all) %in% c("Y", "MT", "W")) & (is_autosome(names_all) | bare(names_all) %in% c("X", "Z"))]
} else stop("chroms is 'all', 'autosomes', 'all_nuclear' or a list, got ", spec)
if (!length(chosen)) stop("chroms ", spec, " selects no chromosome of the maps (they have ", paste(head(names_all, 12), collapse = ", "), "); give a list")

in_scope <- grid$chrom %in% chosen
new_id <- cumsum(in_scope); new_id[!in_scope] <- NA
regions <- GRanges(grid$chrom[in_scope], IRanges(grid$start[in_scope] + 1, grid$end[in_scope]))
tabs <- lapply(coolers, function(cl) {
  px <- cl$pixels
  a <- new_id[px$b1]; b <- new_id[px$b2]; ok <- !is.na(a) & !is.na(b) & px$count > 0
  data.frame(a1 = pmax(a[ok], b[ok]), a2 = pmin(a[ok], b[ok]), count = px$count[ok])
})
rm(coolers); invisible(gc())
ids <- unique(do.call(rbind, lapply(tabs, function(t) t[, c("a1", "a2")])))
ids <- ids[order(ids$a1, ids$a2), ]
pk <- ids$a1 * (length(regions) + 1) + ids$a2
mat <- sapply(tabs, function(t) { v <- numeric(nrow(ids)); v[match(t$a1 * (length(regions) + 1) + t$a2, pk)] <- t$count; v })
mat <- matrix(mat, ncol = length(maps)); colnames(mat) <- labels
totals <- colSums(mat)
data <- InteractionSet(list(counts = mat), GInteractions(ids$a1, ids$a2, regions, mode = "reverse"),
                       colData = DataFrame(totals = totals), metadata = List(width = as.numeric(p$resolution)))
rm(tabs, mat); invisible(gc())

# 4.2.1 / 4.1.1 filter, 4.6 diagonal
if (identical(p$filter, "direct")) {
  direct <- filterDirect(data)
  if (is.na(direct$threshold)) stop("too few inter-chromosomal bin pairs to estimate the direct-filter background; use filter average or give more chromosomes")
  abundance <- direct$abundances; threshold <- direct$threshold + log2(as.numeric(p$min_fold))
  filter_note <- sprintf("direct filter: average abundance above %.4f (median inter-chromosomal abundance %.4f + log2(%s)), guide 4.2.1",
                         threshold, direct$threshold, p$min_fold)
} else if (identical(p$filter, "average")) {
  abundance <- aveLogCPM(asDGEList(data)); threshold <- aveLogCPM(as.numeric(p$min_mean_count), lib.size = mean(totals))
  filter_note <- sprintf("count filter: aveLogCPM at least %.4f (mean count %s at the mean library size), guide 4.1.1", threshold, p$min_mean_count)
} else stop("filter is 'direct' or 'average', got ", p$filter)
keep_ab <- if (identical(p$filter, "direct")) abundance > threshold else abundance >= threshold
keep_diag <- if (isTRUE(p$drop_diagonal)) filterDiag(data) else rep(TRUE, nrow(data))
keep <- keep_ab & keep_diag
if (sum(keep) < 10) stop("only ", sum(keep), " bin pairs pass the filter; lower min_fold or use a finer layer")
n_bin_pairs <- nrow(data)
data <- data[keep, ]

# 5.2.1 loess offsets on the filtered bin pairs
data <- normOffsets(data, se.out = TRUE)

# design: condition; with block = registry, the registry's pairing (pair_with, else the unit) as a blocking factor
# when some pairing level holds libraries of more than one condition (guide 6.1, a paired design)
cond <- factor(groups, levels = c(ref, others))
block <- factor(ifelse(nzchar(pairs), pairs, units))
use_block <- identical(p$block, "registry") && nlevels(block) < length(block) &&
  any(tapply(as.character(cond), block, function(x) length(unique(x))) > 1)
design <- if (use_block) model.matrix(~block + cond) else model.matrix(~cond)
if (use_block && qr(design)$rank < ncol(design)) { use_block <- FALSE; design <- model.matrix(~cond) }
y <- asDGEList(data)
y <- estimateDisp(y, design)
fit <- glmQLFit(y, design, robust = TRUE)
gi <- as.data.frame(interactions(data))
coef_names <- colnames(design)
fdr <- as.numeric(p$fdr)
frames <- list(); summ <- list()
for (cn in others) {
  coef <- which(coef_names == paste0("cond", cn))
  tab <- glmQLFTest(fit, coef = coef)$table
  tab$FDR <- p.adjust(tab$PValue, method = "BH")
  f <- data.frame(condition = cn, reference_condition = ref,
                  chrom1 = as.character(gi$seqnames2), start1 = gi$start2 - 1, end1 = gi$end2,
                  chrom2 = as.character(gi$seqnames1), start2 = gi$start1 - 1, end2 = gi$end1,
                  contact = ifelse(as.character(gi$seqnames1) == as.character(gi$seqnames2), "cis", "trans"),
                  tab[, c("logFC", "logCPM", "F", "PValue", "FDR")],
                  trended_bcv = sqrt(y$trended.dispersion), tagwise_bcv = sqrt(y$tagwise.dispersion))
  f$direction <- ifelse(f$FDR <= fdr & f$logFC > 0, "increased", ifelse(f$FDR <= fdr & f$logFC < 0, "decreased", "not_at_fdr"))
  frames[[cn]] <- f
  summ[[cn]] <- data.frame(condition = cn, reference_condition = ref, resolution = as.numeric(p$resolution),
                           n_reference_libraries = as.integer(n_per[[ref]]), n_libraries = as.integer(n_per[[cn]]),
                           n_bin_pairs = n_bin_pairs, n_below_filter = sum(!keep_ab), n_diagonal = sum(!keep_diag),
                           n_tested = sum(keep), n_tested_cis = sum(f$contact == "cis"), n_tested_trans = sum(f$contact == "trans"),
                           n_increased = sum(f$direction == "increased"), n_decreased = sum(f$direction == "decreased"),
                           n_increased_trans = sum(f$direction == "increased" & f$contact == "trans"),
                           n_decreased_trans = sum(f$direction == "decreased" & f$contact == "trans"),
                           fdr = fdr, filter = p$filter, filter_threshold = threshold,
                           common_bcv = sqrt(y$common.dispersion), df_prior_median = median(fit$df.prior),
                           blocked_by_unit = use_block)
}
frame <- do.call(rbind, frames); summary <- do.call(rbind, summ)
# the trended BCV along abundance: 20 equal-count groups of logCPM
grp <- cut(y$AveLogCPM, unique(quantile(y$AveLogCPM, seq(0, 1, length.out = 21))), include.lowest = TRUE, labels = FALSE)
bcv <- do.call(rbind, lapply(split(seq_along(grp), grp), function(i) data.frame(
  abundance_group = grp[i[1]], n_bin_pairs = length(i), mean_logcpm = mean(y$AveLogCPM[i]),
  min_logcpm = min(y$AveLogCPM[i]), max_logcpm = max(y$AveLogCPM[i]),
  trended_bcv = mean(sqrt(y$trended.dispersion[i])), median_tagwise_bcv = median(sqrt(y$tagwise.dispersion[i])))))
slope <- unname(coef(lm(sqrt(y$trended.dispersion) ~ y$AveLogCPM))[2])
bcv$grouping <- "abundance"
# the common BCV per distance band: in cis the abundance groups are mostly distance groups (near-diagonal pairs are the
# most abundant), so the pooled trend above mixes distance with abundance. Cis bands double in bin distance (d = 1,
# 2-3, 4-7, ... bins; d = 0 when the diagonal is kept), trans is one band; each band's own estimateDisp with the same
# design and offsets (guide 6.2 on the band's bin pairs)
width <- as.numeric(p$resolution)
is_cis <- as.character(gi$seqnames1) == as.character(gi$seqnames2)
d_bins <- ifelse(is_cis, abs(gi$start1 - gi$start2) / width, NA)
band <- ifelse(is_cis, ifelse(d_bins < 1, 0, floor(log2(pmax(d_bins, 1))) + 1), -1)
band_bcv <- function(i) tryCatch(sqrt(estimateDisp(y[i, , keep.lib.sizes = TRUE], design)$common.dispersion),
                                 error = function(e) NA_real_)
bands <- do.call(rbind, lapply(sort(unique(band)), function(b) {
  i <- which(band == b)
  lo <- if (b <= 0) 0 else 2^(b - 1); hi <- if (b <= 0) 1 else 2^b
  data.frame(grouping = "distance", contact = if (b < 0) "trans" else "cis",
             min_distance_bp = if (b < 0) NA else lo * width, max_distance_bp = if (b < 0) NA else hi * width,
             n_bin_pairs = length(i), mean_logcpm = mean(y$AveLogCPM[i]),
             common_bcv = if (length(i) >= 2) band_bcv(i) else NA_real_,
             trended_bcv = mean(sqrt(y$trended.dispersion[i])), median_tagwise_bcv = median(sqrt(y$tagwise.dispersion[i])))
}))
bands <- bands[order(bands$contact, bands$min_distance_bp), ]
bcv_cols <- c("grouping", "abundance_group", "contact", "min_distance_bp", "max_distance_bp", "n_bin_pairs",
              "mean_logcpm", "min_logcpm", "max_logcpm", "common_bcv", "trended_bcv", "median_tagwise_bcv")
fill <- function(x) { for (k in setdiff(bcv_cols, names(x))) x[[k]] <- NA; x[, bcv_cols] }
bcv_all <- rbind(fill(bcv), fill(bands))
cis_b <- bands[bands$contact == "cis" & is.finite(bands$common_bcv), ]
fmt_bp <- function(x) ifelse(x >= 1e6, sprintf("%g Mb", x / 1e6), sprintf("%g kb", x / 1e3))
band_note <- if (nrow(cis_b)) sprintf(paste0(
  "Common BCV by distance band (bcv.tsv, grouping distance, each band its own estimateDisp): cis %s; trans %s. ",
  "In cis the abundance groups are mostly distance groups (near-diagonal pairs are the most abundant), so the pooled ",
  "abundance trend mixes distance with abundance; read the bands for how variability changes with distance."),
  paste(sprintf("%s-%s %.3f (%s pairs)", fmt_bp(cis_b$min_distance_bp), fmt_bp(cis_b$max_distance_bp), cis_b$common_bcv,
                format(cis_b$n_bin_pairs, big.mark = ",")), collapse = ", "),
  if (any(bands$contact == "trans")) sprintf("%.3f (%s pairs)", bands$common_bcv[bands$contact == "trans"],
                                             format(bands$n_bin_pairs[bands$contact == "trans"], big.mark = ",")) else "none tested") else NULL
write_tsv <- function(x, name) { path <- file.path(out, name); write.table(x, path, sep = "\t", quote = FALSE, row.names = FALSE, na = ""); path }
# 15 significant digits in scientific notation where needed (scipen = 100 keeps coordinates whole but would write
# p-values below 1e-15 in fixed notation and lose them)
for (col in c("logFC", "logCPM", "F", "PValue", "FDR", "trended_bcv", "tagwise_bcv"))
  frame[[col]] <- formatC(frame[[col]], digits = 15, format = "g")
files <- list(bin_pairs = write_tsv(frame, "bin_pairs.tsv"), summary = write_tsv(summary, "summary.tsv"),
              bcv = write_tsv(bcv_all, "bcv.tsv"),
              samples = write_tsv(data.frame(sample = labels, condition = groups, unit = units, library_size = totals), "samples.tsv"))
plot_file <- file.path(out, "bcv.png")
ok_plot <- tryCatch({ png(plot_file, width = 900, height = 700, res = 120); plotBCV(y, main = "BCV against abundance"); dev.off(); TRUE },
                    error = function(e) FALSE)
notes <- c(sprintf("%d bin pairs with a count, %d below the filter, %d on the diagonal; %d tested (%d cis, %d trans) in one fit and one BH family per contrast.",
                   n_bin_pairs, sum(!keep_ab), sum(!keep_diag), sum(keep), sum(frame$contact[frame$condition == others[1]] == "cis"),
                   sum(frame$contact[frame$condition == others[1]] == "trans")),
           filter_note,
           sprintf("Offsets: loess on the filtered bin pairs (csaw normOffsets, guide 5.2.1). Library size: the library's summed counts over %d chromosomes (diagonal included).",
                   length(chosen)),
           sprintf("Common BCV %.4f; the trended BCV runs from %.4f to %.4f over the abundance groups (bcv.tsv), a linear slope of %.4f per logCPM unit.",
                   sqrt(y$common.dispersion), min(bcv$trended_bcv), max(bcv$trended_bcv), slope),
           band_note,
           sprintf("Design: %s.", if (use_block) "~ unit + condition (registered units across conditions)" else "~ condition"))
for (cn in others) notes <- c(notes, sprintf("%s vs %s: %d increased, %d decreased at FDR <= %s of %d tested.", cn, ref,
                                             summ[[cn]]$n_increased, summ[[cn]]$n_decreased, fdr, sum(keep)))
facts <- list(tool = sprintf("diffHic %s, edgeR %s, csaw %s, %s", packageVersion("diffHic"), packageVersion("edgeR"),
                             packageVersion("csaw"), R.version.string),
              chromosomes = as.list(chosen), reference_condition = ref, conditions = as.list(others),
              library_sizes = as.list(setNames(totals, labels)), common_bcv = sqrt(y$common.dispersion),
              trended_bcv_range = c(min(bcv$trended_bcv), max(bcv$trended_bcv)), trended_bcv_slope_per_logcpm = slope,
              common_bcv_by_band = lapply(seq_len(nrow(bands)), function(k) as.list(bands[k, c("contact", "min_distance_bp", "max_distance_bp", "n_bin_pairs", "common_bcv")])),
              filter_threshold = threshold, blocked_by_unit = use_block)
result <- list(tables = files, files = if (ok_plot) list(plot = plot_file) else list(), facts = facts, notes = as.list(notes))
writeLines(toJSON(result, auto_unbox = TRUE, digits = NA), job$result)
