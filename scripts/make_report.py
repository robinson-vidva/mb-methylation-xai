"""Generate the report notebooks, five main pages and an appendix, in notebooks/ and the page index docs/index.md.

The notebooks do not recompute anything. They read results/tables and results/figures written by
the numbered scripts. run_all.sh executes them and exports each one to docs/<name>.html.
"""
import nbformat as nbf

from common import ROOT

PAGES_URL = "https://robinson-vidva.github.io/mb-methylation-xai/"

PAGES = [
    ("01_question", "1. The question"),
    ("02_classifier", "2. The classifier works"),
    ("03_fair_test", "3. The fair test"),
    ("04_linked_and_label_genes", "4. Linked genes and label genes"),
    ("05_conclusions", "5. Accuracy is not biology"),
    ("a1_quality_control", "A1. Quality control"),
    ("a2_classification", "A2. Classification in full"),
    ("a3_explainability", "A3. Explainability"),
    ("a4_methylation_vs_expression", "A4. Methylation versus expression, all tumours together"),
    ("a5_pathways_and_therapy", "A5. Pathways and therapy"),
    ("a6_gene_clusters_and_pathway_flow", "A6. Gene clusters and pathway flow"),
    ("a7_genes_roles_and_literature", "A7. Genes: names, cancer roles and literature"),
    ("a8_literature_and_reproducibility", "A8. Literature check and reproducibility"),
]
N_MAIN = 5

SETUP = ("import json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "from pathlib import Path\nTAB = Path('../results/tables')\nFIG = Path('../results/figures')\n"
         "pd.set_option('display.width', 160)\npd.set_option('display.max_columns', 30)\n"
         "pd.set_option('display.max_colwidth', 90)")


def nav(i):
    prev_ = f"[previous: {PAGES[i-1][1]}]({PAGES_URL}{PAGES[i-1][0]}.html)" if i > 0 else ""
    next_ = f"[next: {PAGES[i+1][1]}]({PAGES_URL}{PAGES[i+1][0]}.html)" if i < len(PAGES) - 1 else ""
    parts = [p for p in (prev_, f"[index]({PAGES_URL})", next_) if p]
    where = f"Page {i+1} of {N_MAIN}" if i < N_MAIN else "Appendix"
    return f"*{where}.* " + " | ".join(parts)


def build(i, cells):
    stem, title = PAGES[i]
    nb = nbf.v4.new_notebook()
    out = [nbf.v4.new_markdown_cell(f"# {title}\n\n{nav(i)}")]
    for kind, text in cells:
        out.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    out.append(nbf.v4.new_markdown_cell(nav(i)))
    nb["cells"] = out
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = ROOT / "notebooks" / f"{stem}.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


# ----------------------------------------------------------------------------------------------
P1 = [
    ("md", """## The question

> **When DNA methylation identifies a medulloblastoma subgroup, are the marks it relies on still linked
> to gene activity, or are they mostly labels?**

Methylation classifiers are used to diagnose brain tumours. The genes behind a classifier are often read as
biology, and sometimes as drug targets. That reading assumes the methylation mark has something to do
with the activity of its gene. This project tests the assumption.

## Background

Medulloblastoma is a malignant brain tumour of the cerebellum, mostly of childhood. It has four molecular
subgroups: WNT, SHH, Group 3 and Group 4. Cavalli et al. 2017 split them further into twelve subtypes.

**DNA methylation** is a chemical mark on CpG sites. Its pattern is set during development and is
stable, so a tumour keeps traces of the cell it came from. The Illumina 450k array gives each site a
**beta value** from 0 (unmethylated) to 1 (methylated). Methylation at a promoter often goes with a silent
gene, but not always. **Expression** is the amount of messenger RNA a gene produces.

## Why the usual check misleads

The usual check correlates methylation with expression across all tumours. But any two things that
differ between subgroups will correlate in that comparison, even if they have nothing to do with each
other. The fair check is made between similar tumours: **within one subtype, when a promoter is
more methylated in one tumour than in another, is the gene less active?**

In the figure, VRK2 passes the fair check and RCVRN does not. Left: all tumours together. Right: the same
tumours after removing the mean of each subtype."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'within_subtype_examples.png'))"),
    ("md", """## Data

| Source | Content | Role here |
|---|---|---|
| GSE85212, Cavalli et al. 2017 | 763 medulloblastomas, 450k beta values | methylation, training and test |
| GSE85217, Cavalli et al. 2017 | the same 763 tumours, Affymetrix array | expression |
| GSE54880, Hovestadt et al. 2013 | 276 medulloblastomas, 450k | external test of the classifiers |
| GPL13534 | Illumina 450k manifest | CpG to gene annotation |

The 763 tumours are split into 610 for training and 153 for testing, stratified by subtype."""),
    ("code", "lab = pd.read_csv('../data/processed/labels.csv', index_col=0)\n"
             "pd.crosstab(lab['subtype'], lab['split'], margins=True)"),
    ("md", """## What is known

- Benfatto et al. 2025 (https://doi.org/10.1038/s41467-025-57078-0) explained the clinical brain tumour
  classifier. Expression is shown for three example genes, compared between tumour classes.
- Hovestadt et al. 2014 (https://doi.org/10.1038/nature13268) related methylation to expression in
  medulloblastoma from whole-genome bisulfite sequencing.
- Sharif Rahmani et al. 2023 (https://doi.org/10.3389/fgene.2023.1233657) classified the four subgroups from the
  same cohort and explained the models with Shapley values.
- That subtype has to be accounted for is known from breast cancer studies. The principle is not new.

To our knowledge, no study has tested the marks of a medulloblastoma classifier against expression within
subtypes. The literature search behind this statement was limited."""),
]

# ----------------------------------------------------------------------------------------------
P2 = [
    ("md", """Before asking what the marks mean, the classifier has to work. Three models were trained on the
10,000 most variable CpGs of the training tumours. **Balanced accuracy** is the mean recall over the classes,
so a rare class counts as much as a common one."""),
    ("code", SETUP),
    ("code", "t = pd.read_csv(TAB / 'test_metrics.csv')\n"
             "t = t[t['task'] == 'group'].set_index('model')['balanced_accuracy'].rename('held-out test, n=153')\n"
             "e = pd.read_csv(TAB / 'external_validation.csv')\n"
             "e = e.pivot(index='model', columns=e.columns[1], values='balanced_accuracy')\n"
             "pd.concat([t, e.add_prefix('Hovestadt, ')], axis=1)"),
    ("md", """All three models identify the four subgroups with balanced accuracy of about 0.97, on held-out tumours
and on tumours from another laboratory. The twelve subtypes are harder and are covered in appendix A2.

The labels were themselves derived from methylation and expression, so this reproduces a known structure.

## Which CpGs carry the decision

Integrated gradients give each CpG a score for how much it pushes a tumour towards its subgroup. The
figure shows the strongest CpGs of the neural network. Several sit in genes with a plausible
role in the brain, which is where the usual interpretation would start. The next page tests it."""),
    ("code", "display(Image(FIG / 'top_cpgs_per_group.png'))"),
]

# ----------------------------------------------------------------------------------------------
P3 = [
    ("md", """## Method

- **Subgroup mark:** a promoter whose mean methylation differs by at least 0.2 between one subgroup and the
  rest, in the training tumours. 1,203 of 15,331 genes qualify.
- **Fair test:** Spearman correlation (rho) between promoter methylation and expression after subtracting the mean
  of each of the 12 subtypes from both.

Each mark then gets one of three names.

| Name | Rule |
|---|---|
| **linked** | rho of 0.3 or stronger in training tumours, and at least 0.2 in the same direction both in the test tumours and after removing global effects |
| **label** | the 95 percent interval of rho lies between -0.2 and 0.2, also weak after removing global effects, and no link inside any single subgroup |
| **unclear** | everything else |

Global effects, such as the share of normal cells in a sample, are approximated by five principal
components of each data type. "Label" means that no link of relevant size was found here. It does not
prove that the mark does nothing."""),
    ("code", SETUP),
    ("md", """## Most correlations shrink within subtypes

Each dot is one subgroup mark. A dot on the dashed line has the same correlation in both comparisons."""),
    ("code", "display(Image(FIG / 'within_subtype_pooled_vs_within.png'))"),
    ("code", "s = json.load(open(TAB / 'within_subtype_summary.json'))\n"
             "pd.Series({k: s[k] for k in ['marks', 'marks_linked', 'marks_unclear', 'marks_label', 'marks_pooled_ge_0.3',\n"
             "                             'train_links', 'train_links_confirmed_in_test']}, name='genes').to_frame()"),
    ("md", """**112 marks (9 percent) are linked, 828 (69 percent) are labels and 263 (22 percent) are unclear.**
Of the 251 marks that look linked across all tumours, 102 are linked within subtypes. The links that
are found are repeatable: 112 of 118 found in training tumours hold in the test tumours. When expression
is shuffled within each subtype, no gene reaches 0.3.

## The model's own CpGs

The first version of this project reported a median correlation of -0.49 for the 22 genes under the
model's top promoter CpGs. It compared all tumours together. Within subtypes the median is -0.19."""),
    ("code", "pd.read_csv(TAB / 'within_subtype_gene_sets.csv', index_col=0).iloc[:, :5]"),
    ("md", """The last two rows test single CpGs rather than promoter means. Of the model's top CpGs, 47 percent
correlate with their gene at 0.3 or stronger across all tumours, and 13 percent do within subtypes. The model's other
inputs reach 15 percent. **The CpGs the model relies on most are not more often linked to expression than the
rest of its inputs.**

## Are subgroup marks special?

Marks were compared with non-mark genes that vary equally in methylation and expression. The linked share is 9
percent for marks and 8 percent for matched genes, which is no detectable difference (Fisher p = 0.43). Being
a subgroup mark does not by itself make a gene more likely to be linked.

Many labels belong to genes with little variation in expression, where no link could be seen. Among the 551 marks
whose expression varies more than the median gene, 106 (19 percent) are linked, 235 (43 percent) are labels
and 210 are unclear.

## Do the thresholds matter?

The share of linked marks moves between 5 and 13 percent over the thresholds below. The share of labels stays
between 68 and 69 percent."""),
    ("code", "pd.read_csv(TAB / 'within_subtype_sensitivity.csv').pivot(index='delta_beta', columns='link_threshold', values='share_linked')"),
]

# ----------------------------------------------------------------------------------------------
P4 = [
    ("md", """## By subgroup

Every subgroup is identified mostly by labels. WNT and SHH have more linked marks than Group 3
and Group 4."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'within_subtype_by_group.png'))"),
    ("md", """## The strongest linked marks

`pooled` is the correlation across all tumours and `within_subtype` the fair test. The full list is in
`results/tables/within_subtype_marks.csv`."""),
    ("code", "m = pd.read_csv(TAB / 'within_subtype_marks.csv', index_col=0)\n"
             "cols = ['marks_group', 'direction', 'pooled', 'within_subtype', 'within_test', 'within_adjusted']\n"
             "m[m['status'] == 'linked'].groupby('marks_group').head(6).sort_values(['marks_group', 'within_subtype'])[cols].round(2)"),
    ("md", """## Labels that look linked

These marks correlate with expression at 0.3 or stronger across all tumours, their expression varies, and the
link is absent within subtypes. They are the genes the usual check would get wrong."""),
    ("code", "x = m[(m['status'] == 'label') & (m['pooled'].abs() >= 0.3) & m['expression_varies']]\n"
             "x.sort_values('pooled')[cols].round(2).head(20)"),
    ("md", """## Known medulloblastoma genes

The last four columns repeat the test inside each subgroup."""),
    ("code", "a = pd.read_csv(TAB / 'within_subtype_all_genes.csv', index_col=0)\n"
             "g = ['OTX2', 'GLI2', 'CRX', 'NRL', 'IMPG2', 'AIPL1', 'RCVRN', 'GNAT1', 'RNF43', 'ZNRF3', 'MYC', 'MYCN']\n"
             "a.loc[g, ['status', 'subgroup_mark', 'pooled', 'within_subtype', 'within_WNT', 'within_SHH', 'within_Group3', 'within_Group4']].round(2)"),
    ("md", """- **OTX2** is linked. The link is strongest inside SHH and weak inside Group 3 and Group 4.
- **The photoreceptor program is not one block.** IMPG2, AIPL1 and CRX are linked. NRL is linked inside
  Group 3 and unclear overall. RCVRN and GNAT1 show no link. The first version of this project said the
  program was switched on by demethylation along the whole chain. The fair test does not support that.
- **RNF43** follows its methylation in WNT and SHH only. **ZNRF3** shows no link.
- **MYC** shows no link and **MYCN** is unclear. Neither differs in promoter methylation between subgroups.

Genes with `subgroup_mark` False differ by less than 0.2 in methylation between subgroups."""),
]

# ----------------------------------------------------------------------------------------------
P5 = [
    ("md", """## Can labels alone make the diagnosis?

Two classifiers were trained, one on linked promoters only and one on label promoters only. The two sets hold the
same number of genes and are matched on the size of the methylation difference. Genes were chosen from
the training tumours only, 50 random draws per size: linked means a training rho of 0.3 or stronger, label a
training rho weaker than 0.1. This is simpler than the page 3 rule, which also uses the test tumours."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'within_subtype_swap.png'))\n"
             "pd.read_csv(TAB / 'within_subtype_swap_summary.csv', index_col=[0, 1])[['test_mean', 'test_std', 'external_mean', 'external_std']]"),
    ("md", """With few genes, linked promoters do better: 0.84 against 0.76 on the external tumours with 5 genes. With
100 genes the gap is small: 0.975 against 0.959 on the test tumours and 0.969 against 0.971 on the external
tumours. **A classifier that sees only labels still identifies the subgroup.** High accuracy therefore does
not show that the genes behind it are regulated by the marks.

## Answer

Mostly labels. Of the promoters that identify a subgroup, 9 percent are linked to the activity
of their gene between similar tumours, 69 percent show no link, and 22 percent cannot be decided. The linked set
is small and repeatable.

**What follows for reading a methylation classifier:**

1. A gene behind a methylation classifier is not a biological finding until it passes a test within subtypes.
2. Correlation across all tumours is not that test. Fewer than half of the marks that pass it hold up.
3. The linked marks are the ones worth following up. They are listed in
   `results/tables/within_subtype_marks.csv`.

## Limits

- This shows association, not cause. A linked mark may follow expression rather than drive it.
- "Label" means no link of relevant size was found in this cohort, at promoters, with array data.
  Enhancers were not tested.
- The purity correction is a proxy. No measured tumour purity is available here.
- Common genetic variants can change methylation and expression together. Probes on known SNPs were removed, but
  variants outside the probes were not tested.
- The links were confirmed in held-out tumours of the same cohort. The external cohort has no expression data
  here, so it tests the classifiers and not the links.
- The subtypes were defined from the same two data types, so centring on them may remove some real signal.
- The thresholds are choices. Page 3 shows how the result moves with them.

## What would come next

Test the 112 linked marks in an independent cohort with methylation and expression from the same tumours."""),
]

# ----------------------------------------------------------------------------------------------
A1 = [
    ("md", """Quality control answers one question before any modelling: is the data what it claims to be?
Four checks are run. Each is standard for methylation arrays and each is explained once.

## 1. Which CpG sites are kept, and why

Not every probe on the array is usable. Probes on the X and Y chromosomes track sex, not tumour biology.
Probes that overlap a common SNP measure the genotype, not methylation. The 450k array also carries
about 3,000 "ch" probes that measure non-CpG methylation. Probes with a missing value in any tumour
would need imputation. The table counts what survives each step."""),
    ("code", SETUP),
    ("code", "pd.read_csv(TAB / 'qc_probe_funnel.csv')"),
    ("md", """The deposited matrix already lacked the X and Y chromosomes and most of the array. The authors
had filtered it before upload. Removing SNP probes and ch probes leaves 308,020 CpGs, all complete,
all present in the external cohort as well. Modelling uses the 10,000 most variable of these,
chosen on the training split only so that the test split cannot leak into feature selection.

## 2. Does every tumour look like a methylation profile?

A healthy array gives a bimodal beta distribution: most sites are either unmethylated (near 0) or
methylated (near 1). A flat or shifted distribution signals a failed hybridisation or degraded DNA.
The figure overlays 15 random tumours per subgroup. The table summarises every tumour."""),
    ("code", "display(Image(FIG / 'qc_beta_density.png'))\n"
             "stats = pd.read_csv(TAB / 'qc_sample_stats.csv', index_col=0)\n"
             "stats.groupby('group')[['mean_beta', 'median_beta', 'sd_beta', 'fraction_below_0.2', 'fraction_above_0.8']].agg(['mean', 'min', 'max']).round(3)"),
    ("code", "display(Image(FIG / 'qc_sample_medians.png'))"),
    ("md", """All 763 tumours are bimodal and no tumour stands apart. Group 3 tumours have a slightly lower
mean beta than the other groups, which fits the known global hypomethylation of Group 3.

## 3. The external cohort: failed probes and FFPE

Hovestadt et al. 2013 deposited detection p-values alongside the beta values. A detection p-value
tests whether a probe's signal is above background. Probes with p above 0.01 are treated as missing
and were imputed with the training median before classification. Formalin-fixed material (FFPE)
fragments DNA and raises the failure rate, so the check is split by material."""),
    ("code", "det = pd.read_csv(TAB / 'qc_external_detection.csv', index_col=0)\n"
             "display(Image(FIG / 'qc_external_detection.png'))\n"
             "det.groupby('material')['fraction_failed_of_modelled_cpgs'].describe().round(4)"),
    ("md", """Frozen samples lose almost nothing. FFPE samples lose a median of 0.2 percent of the modelled CpGs,
and the worst sample loses 4.4 percent, below the 5 percent line at which a sample would be dropped.
Imputing these few sites with the training median is a small intervention. Section 3 of
appendix A2 shows that FFPE samples classify as well as frozen ones.

## 4. Sex check

Females carry two X chromosomes and one is inactivated by methylation. Mean methylation over X
chromosome CpGs is therefore higher in females. This is a cheap check that samples and metadata were
not swapped. The Cavalli deposit has no X probes and no sex annotation, so the check runs on the
external cohort, which has both."""),
    ("code", "display(Image(FIG / 'qc_external_sex_check.png'))\n"
             "pd.read_csv(TAB / 'qc_external_sex_check.csv', index_col=0).groupby('sex')['mean_beta_chrX'].describe().round(3)"),
    ("md", """Reported sex and X methylation agree for the large majority. A few FFPE samples sit between the two
clusters, which is expected with degraded DNA. No sample is on the wrong side by a clear margin.

## 5. Does the main structure of the data match the labels?

Principal component analysis (PCA) finds the directions of largest variation in the 10,000 modelled
CpGs. If the subgroups are real and the labels are right, they should separate along the first
components without any model. The right panel projects the external cohort onto the same axes to see
whether a different laboratory, and FFPE material, lands in the same place."""),
    ("code", "display(Image(FIG / 'qc_pca.png'))\npd.read_csv(TAB / 'qc_pca_variance.csv').T"),
    ("md", """The first two components carry almost half of the variance and separate the four subgroups
without supervision. WNT and SHH are tight. Group 3 and Group 4 touch, which is the known difficulty.
The external tumours, frozen and FFPE alike, fall on top of their Cavalli subgroups. There is no
visible laboratory or material batch effect on these axes, so a classifier trained on Cavalli has a
fair chance on Hovestadt."""),
]

# ----------------------------------------------------------------------------------------------
A2 = [
    ("md", """Three classifiers were trained on the 10,000 selected CpGs of the 610 training tumours: logistic
regression, a random forest, and a small neural network (a multilayer perceptron, MLP, two hidden
layers, dropout). Each was trained for two tasks: the four subgroups and the twelve subtypes.

**Balanced accuracy** is the mean of the per-class recalls. It weights every class equally, so a
rare subtype counts as much as a common one. Plain accuracy would be dominated by Group 4.
**Macro F1** is the mean of the per-class F1 scores. Both are reported.

## 1. Cross-validation and the held-out test split

Five-fold cross-validation on the training split gives an estimate of performance with a spread.
The held-out test split, 153 tumours never used for feature selection or training, gives one final
number per model."""),
    ("code", SETUP),
    ("code", "pd.read_csv(TAB / 'cv_summary.csv', header=[0, 1], index_col=[0, 1])"),
    ("code", "pd.read_csv(TAB / 'test_metrics.csv')"),
    ("md", """The four subgroups are close to solved by any model. This matches the literature.
The twelve subtypes are harder and the three models are within a few points of each other.
The confusion matrices show where the errors sit. Rows are the published label, columns the call."""),
    ("code", "display(Image(FIG / 'confusion_group_mlp.png'))\ndisplay(Image(FIG / 'confusion_subtype_mlp.png'))"),
    ("code", "rep = pd.read_csv(TAB / 'test_per_class.csv')\n"
             "rep[rep['model'] == 'mlp'].set_index(['task', 'class'])[['precision', 'recall', 'f1-score', 'support']]"),
    ("md", """Almost all subtype errors are inside SHH and WNT: SHH gamma against SHH alpha and beta, and WNT beta,
which has four test tumours. Group 3 and Group 4 subtypes are called well despite the overlap of the
two groups in the PCA.

## 2. Calibration

A classifier outputs a probability for each class. It is **calibrated** when a tumour called with
90 percent confidence is right 90 percent of the time. The expected calibration error (ECE) is the
average gap between confidence and observed accuracy across confidence bins. This matters in a
clinic: an overconfident model gives no warning on the cases it gets wrong."""),
    ("code", "display(Image(FIG / 'calibration_mlp.png'))\njson.load(open(TAB / 'train_summary.json'))"),
    ("md", """For the four subgroups the MLP is well calibrated: nearly all calls carry a confidence above 0.9 and
are nearly always right. For the twelve subtypes most calls still carry a confidence above 0.9 while
clearly fewer are right. The subtype model is overconfident. Before anyone trusted its scores it would
need temperature scaling or a similar correction.

## 3. External cohort, Hovestadt 2013

The models were trained on Cavalli only and applied to 276 tumours from a different laboratory,
with the four-group labels. The cohort is split by material."""),
    ("code", "pd.read_csv(TAB / 'external_validation.csv')"),
    ("code", "display(Image(FIG / 'confusion_group_mlp_external.png'))"),
    ("md", """Performance on the external cohort matches the internal test split. FFPE material classifies as well
as frozen material. This is the property that makes methylation usable on archival pathology blocks,
and it is the reason methylation, not expression, is the clinical reference for brain tumour classification.

## 4. Sparse coverage

Shallow nanopore sequencing is a cheaper and faster way to read methylation, with a result in hours
rather than days. It covers a random, sparse subset of CpGs. The simulation removes CpGs at random at
test time, 10 repeats per level, and measures four-group balanced accuracy. Missing CpGs are filled
with the training mean for the standard models. A third model, the same MLP, was trained with random
input masking, so that it learned to decide from whatever subset of CpGs is present."""),
    ("code", "display(Image(FIG / 'sparse_coverage.png'))"),
    ("md", """A model trained on complete arrays degrades at half coverage and collapses to chance once fewer than
a fifth of the CpGs are seen. The masked-input model keeps high balanced accuracy with a few hundred
of the 10,000 CpGs. The idea is simple and the effect is large. Two caveats: real nanopore coverage is
not uniform, and nanopore calls come from sequencing reads, not from array beta values.

## 5. Representation learning

A 16-dimensional autoencoder was trained on the training split. It compresses 10,000 beta values into
16 numbers and back. A linear classifier on the 16 numbers is compared with one on the raw CpGs, and
the 16 dimensions are drawn with UMAP."""),
    ("code", "display(Image(FIG / 'umap_latent.png'))\npd.read_csv(TAB / 'latent_vs_raw.csv')"),
    ("md", """The latent space separates the four subgroups cleanly and shows the subtypes as sub-clusters.
A linear classifier on 16 dimensions comes close to the raw CpGs for the subgroups and loses more for
the subtypes. The compression keeps the subgroup structure and drops some of the finer subtype signal."""),
]

# ----------------------------------------------------------------------------------------------
A3 = [
    ("md", """A classifier that is right is not yet useful for biology. The question here is which CpG sites
carry each subgroup call, and whether those sites sit in genes that make sense.

**Integrated gradients** attribute a prediction to the input features. The method moves the input from
a baseline (here the mean training profile) to the actual tumour in small steps and sums the gradient
of the predicted class along the path. The result is one number per CpG: positive when the tumour's
methylation at that site pushes the call towards the class, negative when it pushes away.
Attributions were computed on the four-group MLP and averaged over the correctly classified training
tumours of each subgroup.

Each CpG is annotated from the Illumina manifest with its gene, its position relative to the gene
(promoter regions TSS200, TSS1500, 5'UTR and first exon; or gene body), and whether the subgroup is
hyper- or hypomethylated at that site relative to the other subgroups."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'top_cpgs_per_group.png'))"),
    ("code", "top = pd.read_csv(TAB / 'top_cpgs_per_group.csv')\n"
             "top.groupby('group').head(10)[['group', 'cpg', 'gene', 'region', 'cpg_island', 'direction', 'mean_attribution', 'delta_beta_vs_rest']]"),
    ("md", """The full list, 50 CpGs per subgroup, is in `results/tables/top_cpgs_per_group.csv`.
Two things stand out. First, most top CpGs are hypomethylated in their subgroup. Second, many top CpGs sit in genes of neuronal and developmental identity rather than in
the known driver genes. This is expected. Drivers such as CTNNB1, PTCH1 or MYC are defined by mutation
or amplification. Methylation records lineage, and lineage is what separates the subgroups.

Whether these sites are linked to expression is tested on page 3."""),
]

# ----------------------------------------------------------------------------------------------
A4 = [
    ("md", f"""> **Read with page 3.** This page compares all tumours together. Such a comparison cannot tell a gene
> regulated by its promoter from one that merely differs between subgroups. "Concordant" below means that both
> layers differ between subgroups. The [fair test]({PAGES_URL}03_fair_test.html) shows which genes are linked."""),
    ("md", """This page is what the matched expression data makes possible. A CpG can be highly discriminative
without doing anything. This page is the usual check, made across all tumours.

**Method.** For every gene, promoter methylation is the mean beta over its promoter probes (TSS200,
TSS1500, 5'UTR, first exon). The Spearman correlation (rho) between promoter methylation and expression
across all 763 tumours is computed for every gene with both measurements. A negative rho means that
more methylation goes with less expression, the expected direction for a promoter. The distribution
over all genes is the background. The genes under the model's top promoter CpGs are compared with it."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'methylation_vs_expression_rho.png'))\njson.load(open(TAB / 'integration_summary.json'))"),
    ("code", "top = pd.read_csv(TAB / 'top_cpgs_with_expression_correlation.csv')\n"
             "top[top['promoter_cpg']].drop_duplicates('gene').sort_values('spearman_rho')[['group', 'gene', 'cpg', 'region', 'direction', 'spearman_rho']].head(15)"),
    ("md", """Across all genes the correlation is centred near zero: for most genes, promoter methylation on this
array does not track expression. For the genes under the model's top promoter CpGs it is clearly
negative, with most below -0.3. Examples with strong anti-correlation include VRK2 (WNT), RBM24 and POU2F1 (Group 4)
and AIPL1 (Group 3). Within subtypes the median falls from -0.49 to -0.19, and the model's top CpGs
are not more often linked to expression than its other inputs (page 3).

## Differential analysis per subgroup

The next step asks the same question subgroup by subgroup, for all genes rather than only the model's.
For each subgroup against the rest, a Mann-Whitney test is run on promoter methylation and on
expression for every gene. P-values are corrected for multiple testing with the Benjamini-Hochberg
false discovery rate (**FDR**); a gene with FDR below 0.05 is called significant. A gene is called
**concordant** when both tests are significant, the change in beta is above 0.10, the change in log2
expression is above 1 (a two-fold change), and the two changes point in opposite directions: promoter
hypomethylated with expression up, or promoter hypermethylated with expression down."""),
    ("code", "display(Image(FIG / 'differential_meth_vs_expr.png'))\n"
             "conc = pd.read_csv(TAB / 'concordant_genes_per_group.csv')\n"
             "conc['direction'] = conc['meth_delta'].lt(0).map({True: 'hypomethylated, expression up', False: 'hypermethylated, expression down'})\n"
             "pd.crosstab(conc['group'], conc['direction'], margins=True)"),
    ("md", """Each subgroup has tens to a few hundred concordant genes. Driver genes are circled in the figure.
GLI2 in SHH and OTX2 in Group 3 and Group 4 are concordant: their promoter is hypomethylated and they
are strongly expressed in their subgroup. Most other drivers are strongly over-expressed without a
promoter methylation change, which again says that drivers are switched by mutation or copy number,
not by methylation. The concordant genes are the input to appendix A5.

## The expression layer on its own

Concordant genes are a minority. Every gene and subgroup falls into one of five categories:
concordant; **expression only** (expression changed, promoter not); **methylation only** (promoter
changed, expression not); both changed in the same direction; neither. The counts show how much each
layer carries."""),
    ("code", "pd.read_csv(TAB / 'expression_layer_counts.csv', index_col=0)"),
    ("code", "display(Image(FIG / 'expression_layer_scatter.png'))"),
    ("md", """**Expression-only genes outnumber concordant genes five to seven times.** They are the genes a
subgroup switches on or off without touching the promoter: through a mutated or amplified driver,
through enhancers, or through transcription factors.
The drivers sit here, as expected: MYCN, PTCH1 and TP53 up in SHH, MYC up in Group 3, SNCAIP up
in Group 4. So do the classic diagnostic markers. The 22-gene NanoString signature of Northcott et
al. 2012, the assay used to subgroup clinical FFPE samples, is labelled in the figure: 15 of its
genes are expression-only, 5 are concordant (EYA1, IMPG2, NRL, EOMES, RBM24), and only OAS1 is not
differential here. The pipeline recovers the clinical signature without being told, and the split
says which signature genes also differ in promoter methylation."""),
    ("code", "pd.read_csv(TAB / 'nanostring_signature_check.csv')"),
    ("code", "display(Image(FIG / 'expression_only_top_genes.png'))"),
    ("md", """**Methylation-only genes are the largest group and mostly silent.** Over a thousand genes per
subgroup change promoter methylation without a change in expression. Their enrichment is the same in
every subgroup: olfactory receptors and other "detection of chemical stimulus" genes. These genes
are not expressed in the cerebellum in any case. They lie in the large partially methylated domains
whose subgroup-specific hypomethylation Hovestadt et al. 2014 described from whole-genome bisulfite
sequencing. Their methylation reports genome organisation, not gene regulation, and a promoter change
there should not be read as a switch.

**What expression-only genes are enriched for.** Developmental and neurogenesis terms in WNT, SHH and
Group 3; synaptic signalling in Group 4, which fits the neuronal lineage proposed for Group 4."""),
    ("code", "enr = pd.read_csv(TAB / 'expression_layer_enrichment.csv')\n"
             "enr.groupby('query').head(4)[['query', 'source', 'name', 'p_value', 'intersection_size', 'term_size']]"),
    ("md", """The division of labour is now explicit. Methylation identifies the lineage and is linked to the
expression of a limited set of genes. Expression carries the driver output and the diagnostic markers. A classifier can
be built on either; the biology needs both."""),
]

# ----------------------------------------------------------------------------------------------
A5 = [
    ("md", f"""> **Read with page 3.** This page compares all tumours together. Such a comparison cannot tell a gene
> regulated by its promoter from one that merely differs between subgroups. "Concordant" below means that both
> layers differ between subgroups. The [fair test]({PAGES_URL}03_fair_test.html) shows which genes are linked."""),
    ("md", """## 1. Pathways

A single gene rarely explains a tumour. Pathway enrichment asks whether the concordant genes of a
subgroup cluster in a known biological process more often than chance. g:Profiler was queried with the
concordant genes per subgroup against a custom background of all genes that had both measurements,
with GO biological process, KEGG and Reactome as sources. Using the tested genes as background is
important: otherwise every list of brain tumour genes looks enriched for brain development."""),
    ("code", SETUP),
    ("code", "import os\nif os.path.exists(FIG / 'pathway_enrichment.png'):\n    display(Image(FIG / 'pathway_enrichment.png'))\n"
             "enr = pd.read_csv(TAB / 'pathway_enrichment_concordant_genes.csv')\n"
             "enr.groupby('query').head(6)[['query', 'source', 'name', 'p_value', 'intersection_size', 'term_size']]"),
    ("md", """Group 3 is dominated by a photoreceptor program: detection of light stimulus, visual perception,
phototransduction, with NRL, RCVRN, AIPL1, GNAT1 and IMPG2 among the genes. A photoreceptor identity
driven by the transcription factors NRL and CRX is a known and targetable feature of Group 3
medulloblastoma (Garancher et al. 2018). The analysis recovers it from methylation and expression
without being told. WNT returns the KEGG Wnt signalling pathway, the pathway that defines the
subgroup. SHH returns cell fate commitment. Group 4 returns no significant term, consistent with
Group 4 being the least understood subgroup.

## 2. From genes to drugs

Why methylation matters for therapy: a promoter that is hypomethylated in one subgroup may switch a gene
on in that subgroup only. If the gene product can be blocked by a drug, the drug would act on those
tumours and spare the others. This is the logic behind subgroup-specific therapy. The reverse case,
a gene silenced by hypermethylation, can in principle be reactivated by demethylating agents such as
decitabine, which are approved in leukaemia.

The **Open Targets Platform** collects, for every human gene, whether an approved drug or a clinical
compound exists against its protein (**tractability**), the drugs and their highest clinical stage,
and an evidence score linking the gene to each disease. Every concordant gene and every curated
driver gene was queried through its public API. Genes were placed in four tiers: approved drug,
clinical compound, druggable (a binding pocket or a druggable protein family, but no compound yet),
or no tractability data.

This is hypothesis generation. A drug against a gene that is on in a subgroup is a lead to read about,
not a treatment. Most of the drugs below were developed for other diseases."""),
    ("code", "display(Image(FIG / 'therapy_druggability.png'))\n"
             "summ = json.load(open(TAB / 'therapy_summary.json'))\n"
             "pd.DataFrame(summ['per_group_tier_counts']).fillna(0).astype(int)"),
    ("code", "cand = pd.read_csv(TAB / 'therapy_candidates.csv')\n"
             "cand = cand[cand['direction'].str.contains('expression up')]\n"
             "cand.sort_values(['group', 'druggability_tier'])[['group', 'gene', 'druggability_tier', 'highest_clinical_stage', 'mb_association_score', 'example_drugs']].reset_index(drop=True)"),
    ("md", """**Reading the result.** Most concordant genes have no drug and no known pocket. The genes that do
have drugs are mostly ion channels, phosphodiesterases and extracellular matrix proteins, with drugs
developed for heart, nerve or fibrotic disease. Only one concordant gene, ZFHX3 in WNT, has an
Open Targets association with medulloblastoma above 0.3. A few leads are worth noting:

- **SYK** and **EPHA3** are switched on in WNT tumours. Both are kinases with clinical inhibitors
  (fostamatinib is approved; KB-004 targets EPHA3 in leukaemia and glioblastoma). WNT tumours already
  have an excellent outcome, so the clinical question there is de-escalation, not new drugs.
- **IGF1** is switched on in Group 3. IGF signalling has clinical antibodies (xentuzumab) and is a
  known growth signal in medulloblastoma models.
- **FZD7**, **FAP**, **LGALS1** and **COL1A2** are switched on in SHH. FZD7 is a Wnt receptor with a
  phase 1 antibody. FAP, LGALS1 and collagens mark the tumour stroma and the SHH subgroup is known to
  carry a desmoplastic stroma. These are markers of the microenvironment, not of the tumour cell.
- **MAPK10** (JNK3), switched on in SHH, has clinical JNK inhibitors.

The curated driver genes tell the complementary story."""),
    ("code", "drv = pd.read_csv(TAB / 'therapy_driver_genes.csv')\n"
             "drv[['group', 'driver_gene' if 'driver_gene' in drv.columns else 'gene', 'druggability_tier', 'highest_clinical_stage', 'mb_association_score', 'example_drugs']].rename(columns={'gene': 'driver_gene'})"),
    ("md", """Two drivers have approved drugs. **SMO**, the Hedgehog pathway receptor, is the target of vismodegib
and sonidegib, the one subgroup-specific therapy that has reached clinical trials in SHH medulloblastoma.
**CDK6**, amplified in a subset of Group 4, is the target of palbociclib and related inhibitors.
Neither driver is concordant: their promoters do not change. The two layers of the analysis therefore
point at different things. Mutated and amplified drivers are where approved drugs act today.
Concordant genes mark the lineage program and the microenvironment of each subgroup.
They are candidates for biomarkers and for drug repurposing, and, for Group 3, they recover the
photoreceptor dependency that is already under preclinical study."""),
]

# ----------------------------------------------------------------------------------------------
A6 = [
    ("md", f"""> **Read with page 3.** This page compares all tumours together. Such a comparison cannot tell a gene
> regulated by its promoter from one that merely differs between subgroups. "Concordant" below means that both
> layers differ between subgroups. The [fair test]({PAGES_URL}03_fair_test.html) shows which genes are linked."""),
    ("md", """Appendices A4 and A5 treat genes one at a time. This page asks how the concordant genes behave together,
and where the changed genes sit inside the pathways that define the subgroups. Four parts: clustering,
a network, pathway flow, and pathway activity per tumour.

## 1. Gene clusters

The concordant genes with both measurements were clustered by their promoter methylation across all
763 tumours (hierarchical clustering, average linkage, correlation distance, six clusters). The
expression panel uses the same gene order, so a block that is red (methylated) on the left should be
blue (silent) on the right if methylation controls expression."""),
    ("code", SETUP),
    ("code", "display(Image(FIG / 'gene_clusters_heatmap.png'))\n"
             "cl = pd.read_csv(TAB / 'gene_clusters.csv', index_col=0)\n"
             "pd.crosstab(cl['cluster'], cl['hypomethylated_in'])[['WNT', 'SHH', 'Group3', 'Group4']]"),
    ("code", "enr = pd.read_csv(TAB / 'gene_cluster_enrichment.csv')\n"
             "enr.groupby('query').head(6)[['query', 'source', 'name', 'p_value', 'intersection_size', 'term_size']]"),
    ("md", """The genes fall into subgroup blocks. One large cluster is hypomethylated in SHH and WNT tumours and
methylated in Group 3 and Group 4. Another is hypomethylated in Group 4, and a third in Group 3 and WNT.
The expression panel is the mirror image: where a block is unmethylated, the genes are expressed.
Methylation of these genes is organised by lineage, not gene by gene. Only one cluster returns
enriched terms, the Group 3 block, and the terms are visual perception and phototransduction: the
photoreceptor program again, now as a co-methylated block rather than a list.

## 2. Co-methylation network

A network makes the same point with less structure imposed. Nodes are concordant genes. An edge
joins two genes whose promoter methylation correlates across the 763 tumours with Spearman rho of
at least 0.6; red dashed edges mark anti-correlation of -0.6 or stronger. Communities were found by
greedy modularity. Node colour is the subgroup in which the gene is most hypomethylated; node size is
the number of edges. The five most connected genes per community are labelled."""),
    ("code", "display(Image(FIG / 'comethylation_network.png'))\n"
             "net = pd.read_csv(TAB / 'network_communities.csv')\n"
             "pd.crosstab(net['community'], net['hypomethylated_in'])[['WNT', 'SHH', 'Group3', 'Group4']]"),
    ("code", "pd.read_csv(TAB / 'network_hubs.csv')"),
    ("md", """Three large communities appear: two dominated by SHH genes and one by Group 3 and Group 4 genes.
The anti-correlated edges run between the SHH community and the Group 3 and Group 4 community: the
same gene is unmethylated in one lineage and methylated in the other. Hubs such as BOC (a Hedgehog
co-receptor), SEMA6A and KCNIP1 on the SHH side, and RBM24, CER1 and SAG on the Group 3 and 4 side,
are the genes whose methylation best summarises each block. These are candidate marker CpGs.

## 3. Pathway flow

A pathway is a chain: ligand, receptor, transducer, transcription factor, target genes. Where in the
chain a subgroup changes tells how the pathway is switched on. Three pathways were examined: Hedgehog
(the SHH subgroup), Wnt (the WNT subgroup), and the photoreceptor program (Group 3). Membership comes
from KEGG through its public API. The table counts, per pathway and subgroup, members with increased
or decreased expression, promoter changes, and concordant genes."""),
    ("code", "ms = pd.read_csv(TAB / 'pathway_membership_summary.csv')\n"
             "ms.set_index(['pathway', 'members', 'with_both_measurements', 'group'])"),
    ("md", """The figure places a curated core of each pathway in signalling order. Left block: change in promoter
beta per subgroup; right block: change in log2 expression. Numbers appear where the change passes
FDR 0.05 and the threshold used in appendix A4; a box marks a concordant gene."""),
    ("code", "display(Image(FIG / 'pathway_flow.png'))"),
    ("code", "flow = pd.read_csv(TAB / 'pathway_flow.csv')\n"
             "flow[flow['concordant']][['pathway', 'stage', 'gene', 'group', 'delta_promoter_beta', 'delta_log2_expression']].reset_index(drop=True)"),
    ("md", """**Hedgehog in SHH tumours.** The output of the pathway is on: PTCH1, PTCH2, HHIP, GLI1, GLI2, MYCN,
CCND1 and SFRP1 are all over-expressed. Almost none of their promoters change; only BOC and GLI2 are
concordant. The ligand SHH, the transducers SMO, SUFU and KIF7 show nothing at either level. This is
the signature of a pathway switched on by mutation (PTCH1, SMO or SUFU loss, upstream of the targets):
the signal appears as target gene output, and methylation is silent.

**Wnt in WNT tumours.** The same pattern. AXIN2, LEF1, NKD1, DKK1, DKK2, WIF1, SP5, NOTUM and MYC are
strongly over-expressed, the classic beta-catenin target set, while the promoters of CTNNB1, APC and
the destruction complex do not move. CTNNB1 mutation drives the subgroup, and the targets respond at
the expression level. Only SP5 is concordant.

**Photoreceptor program in Group 3.** Here the chain changes at every level and in both measurements.
The transcription factors OTX2, NRL and NR2E3 are hypomethylated and expressed; the phototransduction
genes RHO, GNAT1, GNGT1, PDE6H, SAG and RCVRN follow; the structural genes AIPL1, IMPG2 and PRPH2
follow too. Seven of the 26 measured members are concordant in Group 3. The mirror image holds in SHH
tumours, where OTX2, SAG, AIPL1, IMPG2 and PRPH2 are hypermethylated and silent. Between
subgroups the two layers move together. Within subtypes they do so for some members only: IMPG2, AIPL1 and
CRX are linked, RCVRN and GNAT1 are not (page 4). Promoter methylation does not explain the program
as a whole.

## 4. Pathway activity per tumour

The same contrast, reduced to one number per tumour: the mean expression of each pathway's target
genes, and the mean promoter methylation of the same genes."""),
    ("code", "display(Image(FIG / 'pathway_activity.png'))\n"
             "act = pd.read_csv(TAB / 'pathway_activity_scores.csv', index_col=0)\n"
             "act.groupby('group')[[c for c in act.columns if '|' in c]].median().round(3).T"),
    ("md", """Hedgehog and Wnt target expression is specific to SHH and WNT tumours, and the promoter methylation
of those targets is flat across subgroups. The photoreceptor program is high in Group 3 and its
promoters are clearly less methylated there than in every other subgroup.

**What this means for therapy.** A pathway switched on by mutation is targeted at the mutated node.
That is why SMO inhibitors work in SHH tumours and why the methylation state of Hedgehog targets adds
nothing to that decision. The photoreceptor
program is a different case. Its promoter methylation separates Group 3 from the other subgroups, but reads
out expression in a single tumour for some genes only. The program itself, the NRL and CRX photoreceptor
identity of Group 3, is a dependency that has been proposed as a
therapeutic entry point. Which Group 3 tumours carry the program, and how strongly, is visible in the
top right panel. This is as far as array data can go; it does not test any drug."""),
]

# ----------------------------------------------------------------------------------------------
A7 = [
    ("md", f"""> **Read with page 3.** This page compares all tumours together. Such a comparison cannot tell a gene
> regulated by its promoter from one that merely differs between subgroups. "Concordant" below means that both
> layers differ between subgroups. The [fair test]({PAGES_URL}03_fair_test.html) shows which genes are linked."""),
    ("md", """The other pages name genes by symbol. This page says what each gene is, whether it is a known
cancer gene, what the literature says about it in medulloblastoma, and which signalling pathways it
belongs to. It then reads every concordant change against that knowledge.

**Sources, all public.** Full names and the NCBI gene summary come from MyGene.info. Oncogene and tumour
suppressor status comes from two curated lists: the OncoKB cancer gene list (gene type: oncogene,
tumour suppressor, both, or neither) and the COSMIC Cancer Gene Census "role in cancer", read through
the Open Targets Platform together with the COSMIC cancer hallmarks. Pathway membership is Reactome,
also through Open Targets. Literature is a PubMed count of papers that mention the gene together with
medulloblastoma in title or abstract, and the three most relevant of those papers.

**The reading.** If the promoter controls the gene, losing methylation switches it on and gaining
methylation switches it off. Page 3 shows this holds for a minority of marks. Two combinations fit a causal story in cancer: an **oncogene switched
on** by hypomethylation, and a **tumour suppressor silenced** by hypermethylation. The other two, an
oncogene silenced or a tumour suppressor switched on, do not, and are more likely lineage markers
that happen to carry a cancer label from another tissue. Most concordant genes have no cancer role in
either list; for them the methylation change reports cell identity, not transformation."""),
    ("code", SETUP),
    ("code", "ann = pd.read_csv(TAB / 'gene_annotation.csv', index_col=0)\n"
             "summ = json.load(open(TAB / 'gene_annotation_summary.json'))\n"
             "print('genes annotated:', summ['genes_annotated'], '| with a cancer role:', summ['with_cancer_role'])\n"
             "pd.Series(summ['cancer_role_counts'], name='genes').to_frame()"),
    ("md", """## 1. The reading per subgroup"""),
    ("code", "display(Image(FIG / 'gene_roles_by_group.png'))\n"
             "reg = pd.read_csv(TAB / 'gene_regulation_concordant.csv')\n"
             "pd.crosstab(reg['group'], reg['reading']).reindex(['WNT', 'SHH', 'Group3', 'Group4'])"),
    ("md", """The genes that fit the causal story, per subgroup, with their names, the evidence source and the
number of medulloblastoma papers."""),
    ("code", "cols = ['group', 'gene', 'gene_name', 'direction', 'oncokb_gene_type', 'cgc_role_in_cancer', 'pubmed_medulloblastoma', 'reading']\n"
             "fits = reg[reg['reading'].isin(['oncogene switched on', 'tumour suppressor silenced'])]\n"
             "fits.sort_values(['group', 'pubmed_medulloblastoma'], ascending=[True, False])[cols].reset_index(drop=True)"),
    ("md", """And the genes that carry a cancer label but change in the other direction. These are the ones to be
careful with: a label from leukaemia or breast cancer does not transfer to a cerebellar tumour."""),
    ("code", "against = reg[reg['reading'].isin(['oncogene silenced', 'tumour suppressor switched on', 'dual role gene changed'])]\n"
             "against.sort_values(['group', 'pubmed_medulloblastoma'], ascending=[True, False])[cols].reset_index(drop=True)"),
    ("md", """## 2. Signalling map

Concordant genes that have a cancer role or sit in a Reactome signal transduction pathway, per
subgroup. Position is the expression change, colour the direction of the methylation change, dot size
the number of medulloblastoma papers. Genes without any paper are the unexplored part of each list."""),
    ("code", "display(Image(FIG / 'signalling_map.png'))"),
    ("md", """## 3. The most studied genes in each subgroup

Literature count is a crude measure of what is known. A concordant gene with many medulloblastoma
papers is a known marker and the methylation result confirms it. A concordant gene with none is either
new or unimportant; the table of all genes at the end lets the reader decide."""),
    ("code", "pd.DataFrame({g: [f\"{x[0]} ({int(x[1])})\" for x in summ['most_cited_in_medulloblastoma_per_group'][g]] for g in ['WNT', 'SHH', 'Group3', 'Group4']})"),
    ("code", "lit = pd.read_csv(TAB / 'gene_literature_top.csv')\n"
             "topg = reg.sort_values('pubmed_medulloblastoma', ascending=False).drop_duplicates('gene').head(12)['gene']\n"
             "lit[lit['gene'].isin(topg) & (lit['rank'] == 1)].merge(reg.drop_duplicates('gene')[['gene', 'group', 'direction']], on='gene')[['group', 'gene', 'direction', 'year', 'title']].reset_index(drop=True)"),
    ("md", """## 4. The driver genes, annotated

The curated driver genes of each subgroup with the same annotation, for comparison. They are the
mutated or amplified genes; their methylation does not change (appendix A4), but their roles and literature
anchor the subgroup biology."""),
    ("code", "drv = pd.read_csv(TAB / 'therapy_driver_genes.csv')[['group', 'gene']]\n"
             "drv.merge(ann[['gene_name', 'cancer_role', 'oncokb_gene_type', 'cgc_role_in_cancer', 'pubmed_medulloblastoma', 'reactome_top_level']], left_on='gene', right_index=True)"),
    ("md", """## 5. Reading the biology, subgroup by subgroup

**First, the overall count.** Of 464 annotated genes, 46 carry a curated cancer role. Of the 325
concordant genes, 262 have never been mentioned together with medulloblastoma on PubMed. Both numbers
say the same thing as appendix A6: the genes whose methylation defines a subgroup are mostly lineage genes,
not cancer genes. That is expected for a tumour classified by cell of origin, and it is the reason the
classifier works on FFPE blocks from another laboratory.

**WNT.** This is the subgroup where the reading has the most content, and the most instructive case
is the one that looks wrong. Six tumour suppressors are switched on: RNF43, ZNRF3, APCDD1, ZFHX3,
EPHA3 and SLFN11. RNF43 and ZNRF3 are E3 ubiquitin ligases that remove Frizzled receptors from the
cell surface; APCDD1 is a membrane Wnt inhibitor. All three are transcriptional targets of
beta-catenin, as are AXIN2, NKD1, NOTUM and DKK1 from appendix A6. They form the negative feedback
loop of the pathway: when Wnt signalling fires, the cell induces its own brakes. In WNT
medulloblastoma, CTNNB1 carries a mutation in the degradation motif, so beta-catenin is stable no
matter what happens at the receptor. The brakes are induced and have nothing to act on. The
methylation layer splits them in two: RNF43, ZNRF3, APCDD1 and SP5 are hypomethylated as well as
expressed, while AXIN2, NKD1, NOTUM and DKK1 are expressed with no promoter change. "Tumour
suppressor switched on" is here the signature of a pathway stuck on downstream of the point where
the suppressor acts. The one tumour suppressor silenced, SFRP1, a
secreted Wnt antagonist, is the classic promoter hypermethylation event of Wnt-driven cancers, and
has ten medulloblastoma papers. The oncogenes switched on, SYK and STAT4, are immune signalling
kinases and transcription factors with no medulloblastoma literature; they may reflect the immune
and stromal content of WNT tumours rather than the tumour cell, and are leads at most.

**SHH.** Almost nothing with a cancer label is concordant. GLI2 and BOC are the pathway-level hits
and carry the most literature (70 and 3 papers). APCDD1 silenced and NDRG1 switched on are the only
labelled genes; NDRG1 is a hypoxia and differentiation gene. The SHH concordant list is dominated by
genes of the desmoplastic stroma and of neuronal differentiation. The Hedgehog pathway itself is
activated by mutation, as appendix A6 shows, and the methylation layer adds the context of the lineage,
not the driver.

**Group 3.** IGF1 is the one oncogene switched on, with 15 medulloblastoma papers; insulin-like
growth factor signalling is an established growth signal in Group 3 models and a candidate target.
The rest of the labelled list is the photoreceptor program (RHO, GNAT1, GNGT1, GNGT2 in the
signalling map), which is lineage identity, and GLI2 and OTX2 silenced or switched on as the mirror
image of SHH and Group 4.

**Group 4.** No cancer-role gene fits the causal story. DDR2 and SCG5 are silenced, which reads as
lineage again. The most cited concordant genes, OTX2, EYA1, EOMES and RBM24, are developmental
transcription factors and RNA-binding proteins of the cerebellar lineage. Group 4 stays what the
literature says it is: the subgroup defined by its cell of origin rather than by a driver pathway,
with KDM6A, PRDM6 and SNCAIP as mutated or rearranged genes whose promoters do not change.

**Caveats on the counts.** PubMed counts use the gene symbol in title or abstract, so symbols that are
also common abbreviations are inflated: FAP (familial adenomatous polyposis, itself linked to
medulloblastoma), SAG (sagittal), SST, TF and RHO. Those counts should be read as upper bounds.
Twenty-nine symbols come from the 2011 Illumina manifest and are no longer current (C1orf61,
HIST1H3E, SEPP1 and others); they have no name in the table. Oncogene and tumour suppressor labels
come from pan-cancer curation and do not transfer automatically to a cerebellar tumour of childhood;
the WNT feedback genes are the proof."""),
    ("md", """## 5b. Cancer genes in the expression-only layer

Appendix A4 showed that most differential expression happens without a promoter change. The cancer genes in
that layer are the ones a methylation-only view would miss. They are listed per subgroup with their
OncoKB type; the curated drivers among them are flagged. This is where MYC, MYCN, GLI1, PTCH1 and the
beta-catenin targets AXIN2, LEF1 and LGR5 sit."""),
    ("code", "eo = pd.read_csv(TAB / 'expression_only_genes.csv')\n"
             "eo = eo[eo['oncokb_gene_type'].notna() & (eo['oncokb_gene_type'] != '')]\n"
             "eo.sort_values(['group', 'expr_delta'], ascending=[True, False])[['group', 'gene', 'direction', 'expr_delta', 'oncokb_gene_type', 'curated_driver', 'nanostring_2012']].reset_index(drop=True)"),
    ("md", """## 6. Every annotated gene

The full table, one row per gene: name, which analyses it appears in, cancer role and sources,
hallmarks, Reactome pathways, PubMed counts, the Open Targets medulloblastoma association score and
the NCBI summary. Also in `results/tables/gene_annotation.csv`."""),
    ("code", "pd.set_option('display.max_rows', 500)\n"
             "ann.sort_values('pubmed_medulloblastoma', ascending=False)[['gene_name', 'in_sets', 'cancer_role', 'oncokb_gene_type', 'cgc_role_in_cancer', 'pubmed_medulloblastoma', 'pubmed_cancer', 'reactome_top_level']]"),
]

# ----------------------------------------------------------------------------------------------
A8 = [
    ("md", """This page keeps two records from the first version of the project: a literature check and a comparison of two
computers.

## Literature check on three earlier observations

Three observations looked as if they might be new. Each was checked against PubMed on 2026-10-18.
The verdicts are limited to what the searches returned.

1. **Two modes of pathway activation.** Hedgehog and Wnt targets are over-expressed in SHH and WNT
   tumours with flat promoter methylation; the Group 3 photoreceptor program is hypomethylated and
   expressed along the chain when subgroups are compared. **Update:** within subtypes only part of the program is linked
   to its promoters (page 4), so the second mode is not supported as first stated. The Group 3 half is anticipated. Hovestadt et al. 2014 showed
   from whole-genome bisulfite sequencing that hypomethylation tracks expression in medulloblastoma
   and that focal low-methylation regions mark subgroup-specific transcription factor networks
   (https://doi.org/10.1038/nature13268). Chen et al. 2025 showed that enhancer hypomethylation,
   in particular of the OTX2 super-enhancer through TET3, sustains Group 3 tumours
   (https://doi.org/10.1016/j.xcrm.2025.102474). Gudenas et al. 2026 described a tumour-associated
   photoreceptor signature shared by Group 3 medulloblastoma, pineoblastoma and retinoblastoma,
   whose constituents are selective dependencies (https://doi.org/10.1016/j.ccell.2026.02.010).
   What the searches did not return is the side-by-side contrast: the same tumours, promoter
   level, three pathways, mutation-driven targets with flat promoters against a
   program with hypomethylated promoters. That contrast is consistent with the literature and, as far as
   these searches go, not described in it. An independent check supports the approach: Lindsey et
   al. 2014 reported regional hypomethylation of VAV1 with elevated expression as a conserved
   feature of SHH tumours (https://doi.org/10.1038/onc.2014.405). In this cohort VAV1 promoter beta
   is 0.50 lower in SHH tumours with expression modestly up, below the two-fold threshold used
   here, so the event is present in the data and was missed only by the threshold.
2. **Explanations landing on functional sites.** **Update:** the fair test on page 3 does not support this
   observation. No paper was found that validates the attributions
   of a methylation classifier against expression in the same tumours. The search was narrow and
   this is a methods observation; it is reported here without a novelty claim.
3. **The WNT feedback genes.** The expression half is known. Vriend et al. 2019 and 2020 found that
   ZNRF3 over-expression alone predicts the WNT subgroup in the Pfister and Cavalli cohorts
   (https://doi.org/10.1007/s12311-019-1009-y, https://doi.org/10.1016/j.bbadis.2020.165839), and
   Desterke et al. 2025 listed Wnt pathway regulators among the LEF1 targets active in WNT
   medulloblastoma (https://doi.org/10.3390/curroncol32010035). The promoter methylation state of
   these genes, RNF43, ZNRF3, APCDD1 and SP5 hypomethylated in WNT tumours while AXIN2, NKD1, NOTUM
   and DKK1 are expressed with no promoter change, was not found in the searched literature. It is
   a small observation. **Update:** within subtypes ZNRF3 shows no link and the other three are unclear. It would need an independent cohort
   before it is more than that.

One directly related study appeared in the search: Tuerxun et al. 2026 integrated the same two
GEO series, GSE85212 and GSE85217, for a prognostic model with limma and ChAMP
(https://doi.org/10.1177/20503121251386139). Its focus is survival, which this project does not
analyse, and it is cited as related work.

## Reproducibility

Seeds are fixed. The pipeline was run twice from the same code and GEO files, on Linux and on
Windows. Every result from scikit-learn, scipy and statsmodels was identical. Every result that
passes through PyTorch (the MLP, the autoencoder, the integrated gradients) differed, because the two
CPU builds sum floating point numbers in a different order and 80 training epochs amplify that.
The largest shift was the twelve-subtype MLP, 0.859 against 0.816 balanced accuracy. The README
lists every difference. A stronger version would train several seeds and report the spread."""),
    ("code", SETUP),
    ("code", "pd.read_csv(TAB / 'test_metrics.csv')"),
]


def main():
    for i, cells in enumerate([P1, P2, P3, P4, P5, A1, A2, A3, A4, A5, A6, A7, A8]):
        build(i, cells)
    blurbs = [
        "Are the marks that identify a subgroup linked to gene activity, and why the usual check misleads.",
        "Four subgroups at about 0.97 balanced accuracy, in two cohorts.",
        "Methylation against expression within subtypes: 9 percent linked, 69 percent labels.",
        "Which genes hold up, which do not, and the known medulloblastoma genes.",
        "Labels alone make the diagnosis. Answer, limits and next step.",
        "Probe filtering, beta distributions, failed probes, sex check and PCA.",
        "Three models, two tasks, calibration, external cohort and sparse coverage.",
        "Integrated gradients and the top CpGs per subgroup.",
        "The usual check, differential genes and the expression layer.",
        "Pathway enrichment and Open Targets.",
        "Gene clusters, co-methylation network and pathway flow.",
        "Every gene annotated.",
        "Earlier observations checked against PubMed, and Linux against Windows.",
    ]
    lines = ["# Medulloblastoma methylation: regulation or label?", "",
             "When DNA methylation identifies a medulloblastoma subgroup, are the marks it relies on still linked to",
             "gene activity, or are they mostly labels? Five pages on public data, with an appendix. Code and tables:",
             "[github.com/robinson-vidva/mb-methylation-xai](https://github.com/robinson-vidva/mb-methylation-xai).", ""]
    for i, ((stem, title), blurb) in enumerate(zip(PAGES, blurbs)):
        if i == N_MAIN:
            lines += ["", "## Appendix", ""]
        lines.append(f"- [{title}]({stem}.html): {blurb}")
    lines += ["", "Data: GSE85212, GSE85217 (Cavalli et al. 2017), GSE54880 (Hovestadt et al. 2013), GPL13534.", ""]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "index.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("wrote", ROOT / "docs" / "index.md")


if __name__ == "__main__":
    main()
