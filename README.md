# Federated Learning for IoT Intrusion Detection

Can three simulated IoT gateways train a shared detector without pooling their records during model updates? This offline experiment compares sample-weighted federated averaging (FedAvg), class-balanced FedAvg and pooled logistic regression.

## Results

The test set contains 42,041 attack records and 2,607 benign records. A classifier that flags every record already scores 97% F1, so false alarms matter.

| Method | Attack recall | False positive rate | Missed attacks | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Always flag | 100% | 100% | 0 | 2,607 |
| Centralized | 99.00% | 58.69% | 422 | 1,530 |
| FedAvg | 99.07% | 59.38% | 392 | 1,548 |
| Balanced FedAvg | 97.48% | 10.40% | 1,059 | 271 |

Balancing prevented 1,277 false alarms compared with standard FedAvg while missing 667 additional attacks. We added balancing after reviewing the first results. These comparisons are exploratory and require independent validation.

[Metrics](results/metrics.csv) · [Client sizes](results/split.csv) · [FedAvg updates](results/training.csv)

## Reproduce

Use Python 3.11+ from the repository root. The first run downloads a checksum-verified tabular archive from UCI.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python train.py

## Design

1. Treat Thing_Speak, MQTT_Publish and Wipro_bulb as benign. Use 12 flow measurements, excluding identifiers, ports and labels.
2. Keep identical feature vectors together using a deterministic hash. One of five hash buckets is reserved for testing. Repeated inputs make bucket sizes unequal.
3. Simulate three clients with different class proportions using a seeded Dirichlet allocation. Each uses the same fixed bounded log transform.
4. Run 40 rounds with three full-batch gradient steps per client and average models by client sample count. Balanced loss uses global training class counts. Compare against 120 pooled steps at the same learning rate of 0.8. All classifiers use a 0.5 threshold.

This is a single-process simulation. The client split is artificial. The separate centralized reference uses pooled data. There is no secure aggregation, differential privacy or live traffic collection. Model updates may reveal information. No deployment claims are made.

## Project roles

- **Romina Shokouhyniaky ([@romina-sh](https://github.com/romina-sh))** — Data analysis, federated learning and model evaluation.
- **[Matin Haghpazhouh](https://github.com/Matin1hpz)** — IoT devices, network traffic analysis and intrusion detection context.

[Two-person workflow](CONTRIBUTING.md) · [Experiment code](train.py)

## Data credit

S., B. & Nagapadma, R. (2023). [RT-IoT2022](https://doi.org/10.24432/C5P338), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived results use binary labels, selected features and simulated partitions.

## Copyright

Copyright © 2026 Romina Shokouhyniaky and Matin Haghpazhouh. All rights reserved.

[Scope and third-party materials](COPYRIGHT.md)
