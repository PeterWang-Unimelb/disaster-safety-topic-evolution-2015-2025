# Mapping a Decade of Disaster and Safety Research

This repository contains the public statistical-reproducibility materials for:

> Liu, L., and Wang, Q. *Mapping a Decade of Disaster and Safety Research: A Robustness-First Topic-Model Analysis of Thematic Evolution (2015–2025).*

## Contents

- `code/Disaster_Safety_Topic_Project_20260620.ipynb`: archived modelling notebook with outputs cleared for public release.
- `code/reproduce_statistics.py`: independent deterministic validation script.
- `data/`: public-safe document-topic assignments and the final topic map.
- `baseline/`: archived workbooks used as comparison baselines.
- `validation/`: independently reproduced statistics, input hashes, and validation report.
- `requirements-validation.txt`: frozen packages for the later statistical-validation environment.

The public assignment tables contain OpenAlex IDs, years, row identifiers, and topic assignments only. Abstract text, modelling text, titles, and DOI fields are intentionally excluded from the public release. This is sufficient to reproduce the statistical layer reported in the manuscript while avoiding redistribution of full abstract text.

## Reproduce the reported statistics

Create an environment with Python 3.14 and install the validation requirements:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-validation.txt
```

Run:

```bash
python code/reproduce_statistics.py
```

The script recalculates annual topic shares, Theil–Sen slopes, Kendall tests, Benjamini–Hochberg FDR correction, Jensen–Shannon distances, outlier-reassignment robustness, and M2-versus-M4 cross-model robustness. It then compares 55 structural, categorical, and numerical fields with the archived baselines at an absolute tolerance of `1e-10`.

The verified run produced 55 successful comparisons and zero failures.

## Reproducibility scope

This release establishes deterministic reproducibility of the reported statistical layer from preserved document-topic assignments. It does not claim byte-identical regeneration of transformer embeddings or stochastic UMAP/HDBSCAN fitting because the original versions of sentence-transformers, pandas, and matplotlib were not frozen.

Inspection of the archived notebook confirms that the BERTopic framework was implemented directly using sentence-transformer embeddings, UMAP, HDBSCAN, and class-based TF-IDF. The notebook did not import the `bertopic` package, so there is no BERTopic package version to report.

## Confirmed original modelling environment

- Python 3.12.13
- NumPy 1.26.4
- SciPy 1.11.4
- scikit-learn 1.4.2
- umap-learn 0.5.6
- hdbscan 0.8.40
- embedding model: `sentence-transformers/all-mpnet-base-v2`

## Authors

- Lijun Liu, School of Public Administration (Emergency Management School), Northwest University, Xi'an, China
- Qingzheng Wang, School of Political Science and Public Administration, Shandong University, Qingdao, China

Correspondence: Qingzheng Wang (`qingzhengw@mail.sdu.edu.cn`)

## Citation

The version-of-record reproducibility package is archived at
[https://doi.org/10.5281/zenodo.21614991](https://doi.org/10.5281/zenodo.21614991).
The public source repository is available at
[https://github.com/PeterWang-Unimelb/disaster-safety-topic-evolution-2015-2025](https://github.com/PeterWang-Unimelb/disaster-safety-topic-evolution-2015-2025).

## Data source

Bibliographic records were retrieved from [OpenAlex](https://openalex.org/). The public tables contain OpenAlex work identifiers that can be used to retrieve current public metadata under OpenAlex terms.

## License

Code is released under the MIT License (`LICENSE-CODE`). Data tables,
validation outputs, reports, and documentation are released under the
Creative Commons Attribution 4.0 International License (`LICENSE-DATA`).
See `LICENSE` for the mixed-license notice.
