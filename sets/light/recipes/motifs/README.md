# Motif matrices of the motif family

| file | what | from |
|---|---|---|
| MA0139.1.jaspar | JASPAR CTCF count matrix MA0139.1 | the old library's sets/core/references/motifs/MA0139.1.jaspar (tag compile-final-20261126), sha256 620a615d... |
| MA0139.1.meme | the same matrix in MEME format, read by _motifs.Fimo | `jaspar2meme -bundle MA0139.1.jaspar` (MEME suite 5.5.1 image, sha256 342369cb...), the old reference core-set/C/references/anchor_motif_orientation/out/MA0139.1.meme |

anchor_motif_orientation reads `motifs/<motif>.meme`. To add a motif, convert its JASPAR matrix with jaspar2meme -bundle
(MEME 5.5.1) and add both files here.
