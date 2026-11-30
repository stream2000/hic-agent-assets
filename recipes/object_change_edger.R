# object_change (maps mode): the edgeR quasi-likelihood test of per-object raw contact counts, called by
# object_change.py as `Rscript object_change_edger.R <folder>` in the custardpy image (edgeR from Bioconductor).
#
# Reads <folder>/counts.tsv (one row per object, one column per library), <folder>/libraries.tsv (library, condition,
# block, stratum, lib_size) and <folder>/settings.json (reference, conditions, normalization, min_mean_count, fdr).
# Steps, as the diffHic User's Guide gives them for counts between pre-defined regions (3.3.1 connectCounts) and the
# edgeR User's Guide for a paired design:
#   library sizes: each library's summed counts over the chosen chromosomes (diffHic guide 3.2 `totals`)
#   normalization library: norm.factors = 1 (diffHic guide 5.1); tmm: calcNormFactors over the objects (assumes most
#     objects do not change)
#   filter: aveLogCPM >= aveLogCPM(min_mean_count) at the mean library size (diffHic guide 4.1.1; 4.5 for region pairs)
#   design: ~ [block] + [stratum] + condition, each extra term only when its levels hold libraries of more than one
#     condition and the design keeps full rank
#   estimateDisp, glmQLFit(robust = TRUE), glmQLFTest per condition against the reference, BH over the tested objects
suppressMessages({library(edgeR); library(jsonlite)})
options(digits = 15, scipen = 100)
dir <- commandArgs(trailingOnly = TRUE)[1]
s <- fromJSON(file.path(dir, "settings.json"))
counts <- as.matrix(read.delim(file.path(dir, "counts.tsv"), check.names = FALSE))
libs <- read.delim(file.path(dir, "libraries.tsv"), colClasses = "character")
lib_size <- as.numeric(libs$lib_size)
cond <- factor(libs$condition, levels = c(s$reference, s$conditions))
y <- DGEList(counts = counts, lib.size = lib_size, group = cond)
if (identical(s$normalization, "tmm")) y <- calcNormFactors(y) else y$samples$norm.factors <- 1
ab <- aveLogCPM(y)
threshold <- aveLogCPM(as.numeric(s$min_mean_count), lib.size = mean(lib_size))
keep <- ab >= threshold
if (sum(keep) < 3) stop("only ", sum(keep), " objects reach a mean count of ", s$min_mean_count, "; lower min_mean_count or use coarser bins")
y <- y[keep, , keep.lib.sizes = TRUE]
crosses <- function(f) nlevels(f) > 1 && any(tapply(as.character(cond), f, function(x) length(unique(x))) > 1)
block <- factor(libs$block); stratum <- factor(libs$stratum)
terms <- c(if (crosses(block)) "block", if (crosses(stratum)) "stratum")
build <- function(tt) model.matrix(as.formula(paste("~", paste(c(tt, "cond"), collapse = " + "))))
design <- build(terms)
while (length(terms) && (qr(design)$rank < ncol(design) || nrow(design) - ncol(design) < 1)) {
  terms <- terms[-length(terms)]; design <- build(terms)
}
if (nrow(design) - ncol(design) < 1) stop("no residual degrees of freedom for the dispersion (", nrow(design), " libraries, ", ncol(design), " coefficients)")
y <- estimateDisp(y, design)
fit <- glmQLFit(y, design, robust = TRUE)
rows <- list()
for (cn in s$conditions) {
  tab <- glmQLFTest(fit, coef = which(colnames(design) == paste0("cond", cn)))$table
  rows[[cn]] <- data.frame(object = which(keep), condition = cn, logFC = tab$logFC, logCPM = tab$logCPM, F = tab$F,
                           PValue = tab$PValue, FDR = p.adjust(tab$PValue, method = "BH"))
}
tests <- do.call(rbind, rows)
# 15 significant digits in scientific notation where needed: scipen = 100 (kept for whole numbers) would write p-values
# below 1e-15 in fixed notation and lose them
for (col in c("logFC", "logCPM", "F", "PValue", "FDR")) tests[[col]] <- formatC(tests[[col]], digits = 15, format = "g")
write.table(tests, file.path(dir, "tests.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
info <- list(design = paste("~", paste(c(terms, "condition"), collapse = " + ")), n_filtered = sum(!keep),
             filter_threshold = threshold, common_bcv = sqrt(y$common.dispersion), df_prior_median = median(fit$df.prior),
             residual_df = nrow(design) - ncol(design), norm_factors = as.list(setNames(y$samples$norm.factors, colnames(counts))),
             tool = sprintf("edgeR %s, %s", packageVersion("edgeR"), R.version.string))
writeLines(toJSON(info, auto_unbox = TRUE, digits = NA), file.path(dir, "fit.json"))
