# Data leakage through shared electrode contacts inflates the apparent accuracy of models predicting brain stimulation responses

Models that predict how the brain responds to electrical stimulation are naturally tested by holding out one stimulation site and predicting it from the patient's other sites. Each site is a pair of electrode contacts, and neighboring sites often share one. In 89 patients with epilepsy, training sites that shared a contact with the held-out site inflated the scores of both models tested, whereas equally many nearby sites without a shared contact barely changed them. This leakage and the choice of tuning objective also affected which model looked better. With contact-sharing sites and every site within 20 mm removed, and both models tuned on the contacts scored, a network propagation model and a spatial interpolation differed by only 0.02 in correlation, and both beat simple baselines. Benchmarks should remove contact-sharing sites from training, tune every model on the contacts used for scoring, and report simple spatial baselines.

## Data

- [OpenNeuro ds004080](https://openneuro.org/datasets/ds004080)
- [OpenNeuro ds004774](https://openneuro.org/datasets/ds004774)
- [OpenNeuro ds004696](https://openneuro.org/datasets/ds004696)
- [OpenNeuro ds004457](https://openneuro.org/datasets/ds004457)
- [OpenNeuro ds003708](https://openneuro.org/datasets/ds003708)

`reproduce.sh` downloads the recordings and runs every analysis, summary and figure in order (Python 3.9; dependencies in `pyproject.toml`).

## Citation

Mandal, R., Puli, R., Eckstein, M. K. & Alterovitz, G. Data leakage through shared electrode contacts inflates the apparent accuracy of models predicting brain stimulation responses (2026).

## License

Code is released under the [MIT License](LICENSE).
