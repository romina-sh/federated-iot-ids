"""Offline FedAvg simulation on tabular RT-IoT2022 records."""
from pathlib import Path
import hashlib
from urllib.request import urlretrieve
import numpy as np
import pandas as pd

ARCHIVE = Path("data/rt.zip")
URL = "https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip"
SHA = "bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e"
BENIGN = {"Thing_Speak", "MQTT_Publish", "Wipro_bulb"}
FEATURES = ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "fwd_data_pkts_tot",
            "bwd_data_pkts_tot", "fwd_header_size_tot", "bwd_header_size_tot",
            "flow_FIN_flag_count", "flow_SYN_flag_count", "flow_RST_flag_count",
            "flow_ACK_flag_count", "down_up_ratio"]


def load():
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        urlretrieve(URL, ARCHIVE)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive. Check the upstream version.")
    df = pd.read_csv(ARCHIVE, usecols=FEATURES + ["Attack_type"])
    y = (~df.Attack_type.isin(BENIGN)).to_numpy(dtype=float)
    raw = df[FEATURES]
    # Group identical inputs before splitting, independently of labels.
    group = pd.util.hash_pandas_object(raw, index=False).to_numpy()
    hold = group % 5 == 0
    assert not np.intersect1d(group[hold], group[~hold]).size
    # Fixed bounded transform, without global training statistics.
    x = np.column_stack([np.ones(len(df)), np.tanh(np.log1p(raw.clip(lower=0))/3)])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    rng = np.random.default_rng(42)
    client = np.zeros(len(df), dtype=int)
    for label in sorted(df.Attack_type.unique()):
        mask = df.Attack_type == label
        client[mask] = rng.choice(3, size=mask.sum(), p=rng.dirichlet([.7]*3))
    parts = [(x[m], y[m]) for k in range(3) for m in [(client == k) & ~hold]]
    return parts, (x[hold], y[hold])


def local_update(w, x, y, steps=3, weights=(1., 1.)):
    model = w.copy()
    for _ in range(steps):
        p = 1/(1+np.exp(-np.clip(x @ model, -35, 35)))
        model -= .8 * (x.T @ ((p-y)*np.where(y == 1, weights[1], weights[0]))) / len(y)
    return model


def aggregate(updates, sizes):
    return np.average(updates, axis=0, weights=sizes)


def evaluate(w, x, y):
    pred = x @ w >= 0
    tp, fp, tn, fn = [int(((pred == a) & (y == b)).sum())
                      for a,b in [(1,1),(1,0),(0,0),(0,1)]]
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=tp/max(tp+fp,1),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), false_positive_rate=fp/(tn+fp))


def main():
    clients, test = load()
    out = Path("results")
    out.mkdir(exist_ok=True)
    summary = pd.DataFrame([dict(part=name, records=len(y), attacks=int(y.sum()))
                            for name, (_, y) in zip(["A","B","C","Test"], clients+[test])])
    print(summary)
    summary.to_csv(out/"split.csv", index=False)
    sizes = [len(y) for _, y in clients]
    w = np.zeros(test[0].shape[1])
    n = sum(sizes)
    positives = sum(y.sum() for _, y in clients)
    weights = (n/(2*(n-positives)), n/(2*positives))
    balanced = w.copy()
    changes = []
    for r in range(1, 41):
        updated = aggregate([local_update(w, x, y) for x,y in clients], sizes)
        changes.append(dict(round=r, update_norm=np.linalg.norm(updated-w)))
        w = updated
        balanced = aggregate([local_update(balanced, x, y, weights=weights)
                              for x,y in clients], sizes)
    pd.DataFrame(changes).to_csv(out/"training.csv", index=False)
    # Pooled reference is separate from the federated training loop.
    pooled = [np.concatenate(a) for a in zip(*clients)]
    models = {"Always positive":np.zeros_like(w), "FedAvg":w, "Balanced FedAvg":balanced,
              "Centralized":local_update(np.zeros_like(w), *pooled, steps=120)}
    scores = pd.DataFrame({name:evaluate(model,*test) for name,model in models.items()}).T
    scores.to_csv(out/"metrics.csv", index_label="model")
    print(scores.to_string())


if __name__ == "__main__":
    main()

