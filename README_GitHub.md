# GH1 β-Glucosidase Thermal Dynamics and NRI Analysis

This repository contains the source code used to analyze the structural dynamics, Neural Relational Inference (NRI) networks, and family-level coevolutionary patterns of three GH1 β-glucosidases: BsBgl1A, 9UPT, and LQBG8.

The code accompanies the study:

> **[Evolutionary and dynamic constraints converge on a conserved coupling sector in thermally adapted GH1 β-glucosidases]**

> The corresponding archived data are distributed across two linked Zenodo records:
>
> - **Primary data and code record:** [10.5281/zenodo.21441624]
> - **Additional 9UPT and LQBG8 molecular dynamics trajectories:** [10.5281/zenodo.21441686]
>
> The primary record contains structural models, alignments, coevolutionary data, NRI outputs, analysis results, and BsBgl1A molecular dynamics data. The additional record contains the processed molecular dynamics trajectories and associated files for 9UPT and LQBG8.

## Repository scope

This GitHub repository primarily hosts executable analysis code, configuration files, environment specifications, documentation, and small example datasets. Large molecular dynamics trajectories, GROMACS topology files, trained NRI model parameters, complete probability matrices, and final archived outputs are deposited in Zenodo because of GitHub file-size limitations.

## Repository structure

```text
.
├── md_analysis/
│   ├── rmsd_rg_convergence_analysis.py
│   ├── rmsf.py
│   ├── direct_trajectory_dssp_analysis.py
│   ├── contact_survival_replica_1us.py
│   ├── contact_survival_reviewer_complete.py
│   ├── contact_survival_v2.py
│   ├── analyze_catalytic_distances.py
│   └── rmsd_q_analysis.py
│
├── nri/
│   ├── convert_dataset.py
│   ├── main.py
│   ├── main_modified.py
│   ├── main_test_only.py
│   ├── modules.py
│   ├── compare_train_test_nri.py
│   ├── interaction_matrix_optimized_fixed.py
│   ├── network_to_cytoscape.py
│   └── postanalysis_visual.py
│
├── coevolution/
│   ├── coevolution_analyzer.py
│   ├── example.py
│   ├── main.py
│   ├── README.md
│   └── secondary_structure_analyzer.py
│
└── README.md
```

## Main analysis modules

### 1. Molecular dynamics analyses

The `md_analysis/` directory contains scripts for:

- backbone RMSD calculation and block-based convergence analysis;
- radius-of-gyration analysis;
- residue-level RMSF quantification;
- DSSP-based secondary-structure analysis;
- native-contact and contact-survival analysis;
- RMSD–Q conformational landscape construction;
- catalytic-residue distance analysis;
- summary statistics and figure generation.

### 2. Neural Relational Inference

The `nri/` directory contains code for:

- conversion of processed molecular dynamics trajectories into NRI-compatible datasets;
- normalization of positional and velocity features;
- NRI model training;
- frozen-model inference on held-out data;
- extraction of directed edge probabilities;
- threshold-sensitivity analysis;
- calculation of network density, total degree, and weighted node strength;
- residue-to-βα-module aggregation;
- train–test network comparison;
- GraphML export;
- Cytoscape-compatible network visualization.

### 3. Coevolutionary analysis

The `coevolution/` directory contains scripts for:

- preparation and quality control of the GH1 multiple sequence alignment;
- sequence-length and structural-similarity filtering;
- execution of ESM-MSA-1b;
- extraction and processing of residue-pair coupling scores;
- generation of coupling matrices;
- mapping of coevolutionary scores onto protein structures;
- comparison of coevolutionary and NRI-derived coupling patterns.



## Principal dependencies

The analyses were performed using combinations of the following software and libraries:

```text
Python 
PyTorch
NumPy
SciPy
pandas
Matplotlib
MDTraj
MDAnalysis
Biopython
ProDy
NetworkX
PyYAML
Cytoscape
Py4Cytoscape
ESM
GROMACS 
```

The exact versions used for the archived manuscript analysis should be listed in  `requirements.txt`.

## Input data

The complete input dataset is distributed across the two linked Zenodo records. BsBgl1A trajectory data and the principal processed analysis outputs are provided in the primary record, whereas the complete processed 9UPT and LQBG8 trajectory datasets are provided in the additional molecular dynamics record.

```text
data/
├── BsBgl1A/
│   ├── 300/
│   │   ├── fit1.xtc
│   │   ├── fit2.xtc
│   │   ├── fit3.xtc
│   │   ├── md1.tpr
│   │   ├── md2.tpr
│   │   └── md3.tpr
│   ├── 325/
│   └── 350/
├── 9UPT/
└── LQBG8/
```

The complete input dataset is available from Zenodo. 



## Reproducibility

The code in this repository reproduces the principal analysis workflow. Exact manuscript-associated inputs and outputs are versioned in the corresponding Zenodo release.

For full reproduction, users should download both linked Zenodo archives and organize the files according to the directory structure described above. The GitHub repository provides the executable code and configuration files, while the Zenodo records provide the archived inputs, trained-model outputs, intermediate results, and manuscript-associated numerical data.

## Data availability

Large files are not stored in this GitHub repository. The archived data are distributed across two linked Zenodo records:

### Primary data and code record

> **Zenodo DOI:** [10.5281/zenodo.21441624]

This record includes:

- initial and prepared structural models;
- sequence and multiple sequence alignment files;
- structural-filtering and coevolutionary analysis data;
- BsBgl1A processed molecular dynamics trajectories and associated files;
- RMSD, radius of gyration, RMSF, DSSP, contact, RMSD–Q, catalytic-distance, and convergence results;
- NRI datasets and trained parameters;
- edge-probability matrices;
- held-out inference outputs;
- network metrics;
- GraphML and adjacency-matrix files;
- ESM-MSA-1b coupling matrices;
- numerical results underlying the figures.

### Additional molecular dynamics record

> **Zenodo DOI:** [10.5281/zenodo.21441686]

This record includes:

- complete processed 9UPT molecular dynamics trajectories at 300, 325, and 350 K;
- complete processed LQBG8 molecular dynamics trajectories at 300, 325, and 350 K;
- three independent 1-μs replicas for each protein–temperature condition;
- corresponding TPR and prepared structure files;
- condition-specific trajectory-analysis outputs required to reproduce the 9UPT and LQBG8 results.

Both Zenodo records are required for complete reproduction of the study.

## License

The source code is released under the MIT License. Data licensing is specified in the associated Zenodo record.

