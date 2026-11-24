# Motif matrices

Count matrices scanned by the `motif_scan` operator (`references/motifs/<id>.jaspar`, JASPAR format). Each file is
listed in the operator's `sources`, so a change to it changes the operator's version.

| id | factor | file | sha256 | source |
|---|---|---|---|---|
| MA0139.1 | CTCF | MA0139.1.jaspar | 620a615d5b2c106e80c2e2cb41fac72c0d516e1c186c54e61295e5752dcebd83 | JASPAR, https://jaspar.elixir.no/api/v1/matrix/MA0139.1.jaspar (571 bytes, retrieved for the evaluation, kept in the lab's dataset store) |

MA0139.1 is written in the orientation Rao et al. 2014 call forward (5'-CCACNAGGTGGCAG-3' on the + strand), so a site on
`+` at the left anchor and `-` at the right anchor is convergent.
