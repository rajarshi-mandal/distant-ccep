# Reproducible distant cortical responses identify stimulation sites and reveal biases in connectivity prediction

Responses to single-pulse cortical stimulation far from the stimulated site are often excluded by detection thresholds. In 89 patients from two centers (74 from one), maps at contacts ≥40 mm away were reproducible after removing each contact's general responsiveness and distance (median split-half reliability 0.72; identically processed pre-stimulus maps, 0.07), largely persisted under artifact controls, and, so residualized, identified the stimulated site (median normalized rank 0.15; chance 0.5). In leave-one-site-out prediction, training sites sharing a stimulating contact with the held-out pair inflated scores, whereas similarly near sites without a shared contact barely did, and under all-contact tuning made neighbor interpolation appear better than our network propagation operator. Tuned on the contacts scored, the two were equivalent within a pre-set margin, and both beat site-invariant and distance-only baselines even with every site within 20 mm withheld. Benchmarks should exclude contact-sharing sites and tune models on the contacts scored.

## Data

- [OpenNeuro ds004080](https://openneuro.org/datasets/ds004080)
- [OpenNeuro ds004774](https://openneuro.org/datasets/ds004774)
- [OpenNeuro ds004696](https://openneuro.org/datasets/ds004696)
- [OpenNeuro ds004457](https://openneuro.org/datasets/ds004457)
- [OpenNeuro ds003708](https://openneuro.org/datasets/ds003708)

`reproduce.sh` downloads the recordings and runs every analysis, summary and figure in order (Python 3.9; dependencies in `pyproject.toml`).

## Citation

Mandal, R., Puli, R., Eckstein, M. K. & Alterovitz, G. Reproducible distant cortical responses identify stimulation sites and reveal biases in connectivity prediction (2026).

## License

Code is released under the [MIT License](LICENSE).
