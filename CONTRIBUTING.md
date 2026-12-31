# Two-person workflow

## Responsibilities

### Romina Shokouhyniaky — Data analysis and federated learning

Prepare the training and test splits, implement FedAvg and the centralized baseline, and compare precision, recall and false positive rates. Document how class imbalance affects the results.

### [Matin Haghpazhouh](https://github.com/Matin1hpz) — IoT and network security

Document the devices and normal traffic represented in RT-IoT2022. Explain the flow features and verify the benign and attack labels against the dataset documentation. Review the simulated gateway assumptions and interpret false alarms and missed detections in the context of IoT device behavior.

### Joint review

Review the feature and label definitions together before training. Compare the model errors with the traffic analysis and agree on the limitations to report. Keep simulated gateways distinct from physical devices.

## Review process

Each contributor works from their own GitHub account on a separate branch. Open a pull request describing the hypothesis, data split, tests and metric changes. Ask the other contributor to review before merging. Record credit for work actually completed.

Keep source datasets out of Git. Use separate validation data for future tuning. Report missed attacks alongside false positives.
