# HiCAgent asset set

The library of Hi-C analyses that [hicrun](https://github.com/stream2000/hic-agent) runs: measures, verified queries,
recipes, method notes and the image registry. Each measure is one YAML definition and one recipe that calls the
standard tool (or the lab's script) in a registered image, and it was compared with a direct run of that tool. In the
core repository this repository is the `assets/` submodule; hicrun can also read it from any path (`HICRUN_ASSETS`).

| Path | What it holds |
|---|---|
| `measures/<name>.yaml` | A measure: the question it answers and what it is not for, its inputs, parameters (each with a level and a source), readings, problems and decision points, and the reference it was compared with |
| `queries/<name>.yaml` | A verified query: several measures run together for one analysis, with the readings it gives and the forks it declares |
| `recipes/` | The code each measure runs inside its image (`_*.py` are shared helpers) |
| `methods/<name>.yaml` | Method notes: a decision that applies across measures |
| `images.yaml`, `images/` | The registered images and how each is built |
| `keywords.yaml` | The analysis keywords that group the catalog below |
| `parameters.yaml` | Shared parameter definitions: one name, one meaning, written once (`hic describe` prints this text where a measure leaves it out) |
| `tests/`, `scripts/test/integration.sh` | The set's tests: recipe rows on small inputs against archived outputs (`tests/cases.yaml`), scripts, and the definition checks (`scripts/test/integration.sh <images> <core checkout> [pytest options]`; `--references` also runs the reference scripts, before a release) |

How a measure, query or recipe is written: [AUTHORING.md](AUTHORING.md). Why the measures are built the way they
are: [MEASURE-DESIGN.md](MEASURE-DESIGN.md). With hicrun installed, `hic list [keyword]`, `hic describe <names>` and
`hic describe <name> --detail` show the same catalog with each asset's full definition page.

## Catalog

The catalog as `hic list` prints it, grouped by analysis keyword (an asset that serves several analyses is listed
under each).

### TADs and their boundaries

- [`boundary_comparison`](queries/boundary_comparison.yaml) (query): TAD boundaries compared between conditions (shared and specific, change classes, insulation at fixed boundaries, domain contrast)
- [`adjacent_domain_contacts`](measures/adjacent_domain_contacts.yaml): O/E contact between adjacent domains
- [`arrowhead_domains`](measures/arrowhead_domains.yaml): Contact domains called by Juicer Arrowhead on a sample's .hic, and which are loop domains
- [`boundary_clustering`](measures/boundary_clustering.yaml): Insulation change at fixed boundaries with CustardPy's labels and Ward clusters (custardpy_clustering_boundary)
- [`boundary_consensus_retention`](measures/boundary_consensus_retention.yaml): Shared and condition-specific consensus boundaries
- [`boundary_count_change`](measures/boundary_count_change.yaml): Number of insulation boundaries, and of domains and their size, per sample
- [`boundary_insulation_change`](measures/boundary_insulation_change.yaml): Insulation depth at fixed boundaries, per sample
- [`boundary_per_boundary_change`](measures/boundary_per_boundary_change.yaml): Per-boundary insulation change with the design's test
- [`boundary_retention`](measures/boundary_retention.yaml): Retention of one sample's boundaries in another
- [`dihmm_domains`](measures/dihmm_domains.yaml): Dixon DI-HMM domains and boundaries
- [`directionality_index`](measures/directionality_index.yaml): Dixon directionality index per bin
- [`domain_rescaled_pileup`](measures/domain_rescaled_pileup.yaml): Aggregate rescaled map of a set of domains (observed/expected)
- [`domain_score`](measures/domain_score.yaml): Share of a domain's cis contacts that stay inside it
- [`domain_strength`](measures/domain_strength.yaml): Mean O/E contact inside fixed domains
- [`feature_association`](measures/feature_association.yaml): Correlation of two per-object quantities across the same objects (Spearman, Pearson, strata, partial)
- [`genes_near_boundaries`](measures/genes_near_boundaries.yaml): Share of test genes (DEGs) near a boundary set by distance, against random background boundaries (CustardPy DEG_boundary_analysis)
- [`insulation_profile`](measures/insulation_profile.yaml): Mean insulation score around a set of positions (1D track profile)
- [`insulation_track`](measures/insulation_track.yaml): Insulation score track and boundary calls (cooltools insulation)
- [`insulation_track_correlation`](measures/insulation_track_correlation.yaml): Correlation of insulation tracks between samples
- [`insulation_variance`](measures/insulation_variance.yaml): Variance of the insulation score track
- [`multiscale_insulation`](measures/multiscale_insulation.yaml): CustardPy insulation score at 100 kb to 1 Mb, its boundaries and domains (lab pipeline)
- [`object_change`](measures/object_change.yaml): Per-object change between conditions (per loop, per domain or TAD, per region pair, per bin or gene), with the share that falls or rises and an edgeR count test per object
- [`reference_boundaries`](measures/reference_boundaries.yaml): Fixed boundaries and domains of one condition's pooled map
- [`tadcompare_boundary_classes`](measures/tadcompare_boundary_classes.yaml): TADCompare boundary classes between two contact maps

### Genomic objects associated with expression, marks or other features

- [`subcompartment_profile`](queries/subcompartment_profile.yaml) (query): Subcompartments of a sample and how its classes differ in marks, replication, lamina and nucleolus association, and expression
- [`compartment_edge_proximity`](measures/compartment_edge_proximity.yaml): Objects at A/B compartment edges (segments or boundaries against rotated compartments)
- [`expression_by_compartment`](measures/expression_by_compartment.yaml): Gene expression (or any per-gene value) of A against B compartment genes, per sample
- [`expression_change_by_compartment_switch`](measures/expression_change_by_compartment_switch.yaml): Expression change of genes in bins that switch compartment against genes in stable bins
- [`feature_association`](measures/feature_association.yaml): Correlation of two per-object quantities across the same objects (Spearman, Pearson, strata, partial)
- [`genes_near_boundaries`](measures/genes_near_boundaries.yaml): Share of test genes (DEGs) near a boundary set by distance, against random background boundaries (CustardPy DEG_boundary_analysis)
- [`interval_class_overlap`](measures/interval_class_overlap.yaml): Overlap of interval annotations (NADs, LADs, peaks) with each class of a partition
- [`interval_mark_change`](measures/interval_mark_change.yaml): A mark's change per interval, as differential events counted and peak coverage compared (bedtools)
- [`object_change`](measures/object_change.yaml): Per-object change between conditions (per loop, per domain or TAD, per region pair, per bin or gene), with the share that falls or rises and an edgeR count test per object
- [`oci_feature_association`](measures/oci_feature_association.yaml): Association of the OCI change with a per-window feature (accessibility, GC)
- [`pseudobulk_expression`](measures/pseudobulk_expression.yaml): Pseudobulk log-CPM of single-nucleus counts and its difference between two conditions
- [`signal_by_class`](measures/signal_by_class.yaml): 1D signals (ChIP-seq, replication timing, lamin, ATAC) of compartment or subcompartment bins
- [`site_track_profile`](measures/site_track_profile.yaml): Average of a per-bin track around sets of sites or over sets of intervals (meta-profile)
- [`track_peaks`](measures/track_peaks.yaml): Peaks of 1D signal tracks (ChIP coverage bigWig or bedGraph) called with MACS3, as a site set, at several cutoffs

### A/B compartments and subcompartments

- [`compartment_comparison`](queries/compartment_comparison.yaml) (query): A/B compartments compared between conditions, both questions in one call (switching and segregation)
- [`compartment_segment_change`](queries/compartment_segment_change.yaml) (query): Whether a compartment change sits in A and B segment centres or at their edges, between two conditions, on held-out halves
- [`compartment_segregation`](queries/compartment_segregation.yaml) (query): A/B compartment segregation compared between conditions (saddle strength, A/B contact ratio, class contacts)
- [`compartment_switching`](queries/compartment_switching.yaml) (query): A/B compartment switching between conditions (which bins switch, beyond the samples' own variation)
- [`subcompartment_profile`](queries/subcompartment_profile.yaml) (query): Subcompartments of a sample and how its classes differ in marks, replication, lamina and nucleolus association, and expression
- [`ab_contact_ratio`](measures/ab_contact_ratio.yaml): A/B contact ratio per bin (compartment mixing)
- [`class_contact_change`](measures/class_contact_change.yaml): Contact change between conditions by A/B class pair
- [`compartment_baseline`](measures/compartment_baseline.yaml): Shared A/B baseline (E1 of one condition's pooled map)
- [`compartment_edge_proximity`](measures/compartment_edge_proximity.yaml): Objects at A/B compartment edges (segments or boundaries against rotated compartments)
- [`compartment_eigenvector`](measures/compartment_eigenvector.yaml): A/B compartment eigenvector (E1) per bin
- [`compartment_profiles`](measures/compartment_profiles.yaml): Compartment profiles along one chromosome (plot)
- [`compartment_quartile_classes`](measures/compartment_quartile_classes.yaml): Compartment classes Strong A / Weak A / Weak B / Strong B by PC1 quartiles, and the class of fixed domains (CustardPy)
- [`compartment_segments`](measures/compartment_segments.yaml): A and B compartment segments, each cut into a centre and two edges (intervals to read a track over)
- [`compartment_split_half`](measures/compartment_split_half.yaml): Split-half reproducibility of a map's A/B compartments (E1 sign agreement, held-out saddle)
- [`compartment_strength`](measures/compartment_strength.yaml): Compartment strength (saddle strength)
- [`compartment_track_mean`](measures/compartment_track_mean.yaml): Mean E1 track of several samples
- [`contact_correlation_map`](measures/contact_correlation_map.yaml): Pearson correlation map of a region per condition
- [`e1_concordance`](measures/e1_concordance.yaml): Compartment concordance and switching between samples (PC1 correlation, A/B switches)
- [`expression_by_compartment`](measures/expression_by_compartment.yaml): Gene expression (or any per-gene value) of A against B compartment genes, per sample
- [`expression_change_by_compartment_switch`](measures/expression_change_by_compartment_switch.yaml): Expression change of genes in bins that switch compartment against genes in stable bins
- [`signal_by_class`](measures/signal_by_class.yaml): 1D signals (ChIP-seq, replication timing, lamin, ATAC) of compartment or subcompartment bins
- [`subcompartment_states`](measures/subcompartment_states.yaml): Subcompartment classes from trans contact profiles (Gaussian HMM, Rao et al. 2014)

### Chromatin loops, their anchors and stripes

- [`anchor_motif_orientation`](measures/anchor_motif_orientation.yaml): CTCF motif orientation at loop anchors (convergent, tandem, divergent)
- [`anchor_overlap`](measures/anchor_overlap.yaml): Sites at loop anchors, or loops with an anchor on intervals, with Fisher's exact test between sets
- [`loop_anchor_pair_contacts`](measures/loop_anchor_pair_contacts.yaml): Contacts from fixed loop anchors to alternate distal anchors (extended loops)
- [`loop_calls`](measures/loop_calls.yaml): Loop calls of each sample (number and lengths)
- [`loop_recovery`](measures/loop_recovery.yaml): How far loop strength came back after a treatment is removed (per sample and per loop)
- [`loop_retention`](measures/loop_retention.yaml): Loops of a fixed set that each sample calls, and its calls outside the set
- [`loop_span_features`](measures/loop_span_features.yaml): Features inside each loop, between its anchors (count, density per Mb, signal mean)
- [`loop_strength`](measures/loop_strength.yaml): Loop strength at a fixed loop set (centre O/E, donut, APA P2LL)
- [`reference_loops`](measures/reference_loops.yaml): Fixed loop set from the samples' calls (reference, union, condition-specific, loop domains)
- [`site_pair_contacts`](measures/site_pair_contacts.yaml): Contacts between pairs of 1D sites over shifted controls (pileup centred on each pair)
- [`site_stripe_profile`](measures/site_stripe_profile.yaml): Directional stripe profiles at 1D anchors (how far contacts reach upstream and downstream)
- [`track_peaks`](measures/track_peaks.yaml): Peaks of 1D signal tracks (ChIP coverage bigWig or bedGraph) called with MACS3, as a site set, at several cutoffs

### Contact decay with distance, and local against distal contacts

- [`decay_curve`](measures/decay_curve.yaml): Contact decay curve P(s) and its derivative
- [`decay_ratio`](measures/decay_ratio.yaml): Raw P(s) per log distance bin and cis share per distance band
- [`decay_slope`](measures/decay_slope.yaml): P(s) slope over distance ranges
- [`distal_local_ratio`](measures/distal_local_ratio.yaml): Distal-to-local ratio (DLR) and inter-chromosomal fraction (ICF) per bin (HOMER compaction scores)
- [`open_chromatin_index`](measures/open_chromatin_index.yaml): Open chromatin index (OCI) per window, distal percentage

### Chromosome territories, trans contacts and contacts between named regions

- [`anchor_set_partners`](measures/anchor_set_partners.yaml): Windows outside a set of anchor regions that contact the set in trans, per map, and stretches that gain contact with it between conditions
- [`chromosome_pair_enrichment`](measures/chromosome_pair_enrichment.yaml): Observed / expected contacts between chromosomes
- [`cis_trans_probability`](measures/cis_trans_probability.yaml): Cis contact probability by distance against trans contact probability
- [`common_mask`](measures/common_mask.yaml): The bins with no balancing weight in any map of a comparison, so that every map is read on the same pixels
- [`interval_class_contacts`](measures/interval_class_contacts.yaml): Contacts within and between classes of intervals (heterochromatin domains, chromosome ends), cis and trans, against a shifted null
- [`region_pair_contacts`](measures/region_pair_contacts.yaml): Contacts between named pairs of regions (centromere flanks, the two ends of a chromosome, flanks of a heterochromatin block), cis and trans, O/E and whole-map share

### Map depth, preparation and reproducibility

- [`hic_to_cool`](measures/hic_to_cool.yaml): A .hic map at one bin size as a cooler (hictk convert, cooler ICE)
- [`library_batches`](measures/library_batches.yaml): Library composition and library groups (batch hint)
- [`map_depth`](measures/map_depth.yaml): Contacts per sample and the finest bin size the map supports
- [`map_draw`](measures/map_draw.yaml): A map drawn per chromosome to given cis contacts (equal-depth draw)
- [`map_weights`](measures/map_weights.yaml): A map's ICE weights checked and recovered once (prepare_weights), for every measure that reads it
- [`replicate_reproducibility`](measures/replicate_reproducibility.yaml): GenomeDISCO, HiC-Spector and QuASAR-Rep between maps, and QuASAR-QC per map (3DChromatin_ReplicateQC)
- [`replicate_scc`](measures/replicate_scc.yaml): HiCRep SCC between maps

### Contact maps of regions, and differential contacts

- [`common_mask`](measures/common_mask.yaml): The bins with no balancing weight in any map of a comparison, so that every map is read on the same pixels
- [`contact_map`](measures/contact_map.yaml): Contact map of a region per condition
- [`contact_map_ratio`](measures/contact_map_ratio.yaml): Log2 ratio contact map of a region against a reference condition
- [`differential_contacts`](measures/differential_contacts.yaml): Genome-wide differential bin pairs between conditions (diffHic)
- [`drf`](measures/drf.yaml): Directional relative frequency (DRF) against a reference map, and the segments where a treated group departs from controls (CustardPy)
- [`region_contact_counts`](measures/region_contact_counts.yaml): Raw Hi-C contacts within a region and across its borders (cis and trans)
- [`virtual_4c_profile`](measures/virtual_4c_profile.yaml): Virtual 4C profile of one viewpoint from the Hi-C map

### Method notes (a decision that applies across measures)

- [`depth_dependent_readings`](methods/depth_dependent_readings.yaml): Readings that follow depth are compared at equal depth
- [`genomic_objects_not_independent`](methods/genomic_objects_not_independent.yaml): Genomic objects are not independent
- [`replicates_are_the_unit`](methods/replicates_are_the_unit.yaml): A condition difference is tested over biological replicates
- [`selected_on_the_same_data`](methods/selected_on_the_same_data.yaml): Positions chosen on one map are read on data that did not choose them
