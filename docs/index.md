# Medulloblastoma methylation: regulation or label?

When DNA methylation identifies a medulloblastoma subgroup, are the marks it relies on still linked to
gene activity, or are they mostly labels? Five pages on public data, with an appendix. Code and tables:
[github.com/robinson-vidva/mb-methylation-xai](https://github.com/robinson-vidva/mb-methylation-xai).

- [1. The question](01_question.html): Are the marks that identify a subgroup linked to gene activity, and why the usual check misleads.
- [2. The classifier works](02_classifier.html): Four subgroups at about 0.97 balanced accuracy, in two cohorts.
- [3. The fair test](03_fair_test.html): Methylation against expression within subtypes: 9 percent linked, 69 percent labels.
- [4. Linked genes and label genes](04_linked_and_label_genes.html): Which genes hold up, which do not, and the known medulloblastoma genes.
- [5. Accuracy is not biology](05_conclusions.html): Labels alone make the diagnosis. Answer, limits and next step.

## Appendix

- [A1. Quality control](a1_quality_control.html): Probe filtering, beta distributions, failed probes, sex check and PCA.
- [A2. Classification in full](a2_classification.html): Three models, two tasks, calibration, external cohort and sparse coverage.
- [A3. Explainability](a3_explainability.html): Integrated gradients and the top CpGs per subgroup.
- [A4. Methylation versus expression, all tumours together](a4_methylation_vs_expression.html): The usual check, differential genes and the expression layer.
- [A5. Pathways and therapy](a5_pathways_and_therapy.html): Pathway enrichment and Open Targets.
- [A6. Gene clusters and pathway flow](a6_gene_clusters_and_pathway_flow.html): Gene clusters, co-methylation network and pathway flow.
- [A7. Genes: names, cancer roles and literature](a7_genes_roles_and_literature.html): Every gene annotated.
- [A8. Literature check and reproducibility](a8_literature_and_reproducibility.html): Earlier observations checked against PubMed, and Linux against Windows.

Data: GSE85212, GSE85217 (Cavalli et al. 2017), GSE54880 (Hovestadt et al. 2013), GPL13534.
