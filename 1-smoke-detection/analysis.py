"""Can a model trained on some recordings spot smoke in a new one?

Run with: python 1-smoke-detection/analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
RESULTS = HERE / "results"
TARGET = "Fire Alarm"
NOT_SENSORS = ["Unnamed: 0", "UTC", "CNT", TARGET, "recording"]

MODELS = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                            n_jobs=-1, random_state=0),
    # Same two hidden layers as the 2023 notebook
    "Neural Network": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(50, 30), early_stopping=True, random_state=0)),
}


def load_data():
    """Read the file and number the recordings: CNT restarts at 0 in each one."""
    data = pd.read_csv(HERE / "smoke_detection_iot.csv")
    data["recording"] = (data["CNT"].diff() < 0).cumsum() + 1
    return data


def find_copies(data):
    """Return {recording: the earlier recording it repeats}, ignoring temperature."""
    sensors = [c for c in data.columns if c not in NOT_SENSORS + ["Temperature[C]"]]
    seen, copies = {}, {}
    for number, rows in data.groupby("recording"):
        readings = rows[sensors + [TARGET]].reset_index(drop=True)
        for earlier, other in seen.items():
            if readings.equals(other):
                copies[number] = earlier
        if number not in copies:
            seen[number] = readings
    return copies


def score(model, train, test, sensors):
    """Train on one set of rows, test on another, and count right and wrong answers."""
    model.fit(train[sensors], train[TARGET])
    quiet_ok, false_alarms, missed, found = confusion_matrix(
        test[TARGET], model.predict(test[sensors]), labels=[0, 1]).ravel()
    return {"accuracy": round((quiet_ok + found) / len(test), 3), "alarms_found": found,
            "alarms_missed": missed, "false_alarms": false_alarms, "no_alarm_correct": quiet_ok}


def compare_tests(data, sensors):
    """Test each model on random rows, then on a whole recording it never saw."""
    train, test = train_test_split(data, test_size=0.2, random_state=0, stratify=data[TARGET])
    rows = []
    for name, model in MODELS.items():
        rows.append({"model": name, "test": "Random rows", **score(model, train, test, sensors)})
        for number in data["recording"].unique():
            unseen = data["recording"] == number
            rows.append({"model": name, "test": f"Unseen recording {number}",
                         **score(model, data[~unseen], data[unseen], sensors)})
    return pd.DataFrame(rows)


def chart(results):
    table = results.pivot(index="test", columns="model", values="accuracy")[list(MODELS)] * 100
    fig, ax = plt.subplots(figsize=(9, 4.8))
    table.plot.bar(ax=ax, color=["#2a78d6", "#eb6834", "#1baf7a"], width=0.75, rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
    ax.set_title("Random rows make the models look far better than they are",
                 loc="left", fontweight="bold", pad=34)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_by_test.png", dpi=180)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    data = load_data()
    print(data.groupby("recording")[TARGET].agg(readings="size", alarms="sum"))

    copies = find_copies(data)
    print("Recordings that repeat an earlier one:", copies)
    data = data[~data["recording"].isin(copies)]
    print(f"{len(data):,} readings left\n")

    # Temperature is left out: it is the only value that differs between the copies
    sensors = [c for c in data.columns if c not in NOT_SENSORS + ["Temperature[C]"]]
    results = compare_tests(data, sensors)
    print(results.to_string(index=False))
    results.to_csv(RESULTS / "model_results.csv", index=False)
    chart(results)
