"""What decides the rent of a home in six Indian cities, and can we predict it?

Run with: python 2-house-rent/analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

HERE = Path(__file__).parent
RESULTS = HERE / "results"
CATEGORIES = ["City", "Furnishing Status", "Tenant Preferred", "Area Type"]
FEATURES = CATEGORIES + ["Size", "BHK", "Bathroom"]


def load_data():
    """Read the listings and drop the ones whose numbers look like typing mistakes."""
    homes = pd.read_csv(HERE / "House_Rent_Dataset.csv")
    too_small = homes["Size"] < 100
    too_expensive = homes["Rent"] > 3_000_000
    print(f"{len(homes):,} listings. Dropped {too_small.sum()} under 100 sq ft "
          f"and {too_expensive.sum()} with a rent of 3.5 million")
    return homes[~too_small & ~too_expensive].copy()


def rent_by(homes, column):
    """Typical rent and typical rent per square foot for each group."""
    per_foot = homes["Rent"] / homes["Size"]
    return homes.assign(per_foot=per_foot).groupby(column).agg(
        listings=("Rent", "size"), median_rent=("Rent", "median"),
        median_rent_per_sq_ft=("per_foot", "median")).round(1)


def build(model):
    """Prepare the columns, then predict the logarithm of the rent.

    Rents are very uneven: a few are 50 times the typical one. The logarithm
    stops those few from controlling the model.
    """
    columns = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        (FunctionTransformer(np.log), ["Size"]),
        ("passthrough", ["BHK", "Bathroom"]))
    return TransformedTargetRegressor(make_pipeline(columns, model),
                                      func=np.log, inverse_func=np.exp)


MODELS = {
    "Always the median rent": DummyRegressor(strategy="median"),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                           n_jobs=-1, random_state=0),
}


def test_models(homes):
    """Predict each home's rent with a model that did not see that home."""
    folds = KFold(n_splits=5, shuffle=True, random_state=0)
    rows, predictions = [], {}
    for name, model in MODELS.items():
        predicted = cross_val_predict(build(model), homes[FEATURES], homes["Rent"], cv=folds)
        error = (predicted - homes["Rent"]).abs()
        rows.append({"model": name, "typical_error": round(error.median()),
                     "average_error": round(error.mean()),
                     "typical_error_pct": round((error / homes["Rent"]).median() * 100, 1),
                     "within_25_pct": round((error / homes["Rent"] <= 0.25).mean() * 100, 1)})
        predictions[name] = predicted
    return pd.DataFrame(rows), predictions


def predict_rent(model, **home):
    """Estimate the rent of one home from its details."""
    return round(model.predict(pd.DataFrame([home])[FEATURES])[0], -2)


def chart_cities(table):
    table = table.sort_values("median_rent_per_sq_ft")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(table.index, table["median_rent_per_sq_ft"], color="#2a78d6", height=0.6)
    ax.bar_label(bars, fmt="%.0f", padding=4)
    ax.set_title("Mumbai costs about three times as much per square foot as Delhi",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Median monthly rent per square foot, in rupees")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(RESULTS / "rent_by_city.png", dpi=180)


def chart_predictions(homes, predicted):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(homes["Rent"], predicted, s=10, alpha=0.25, color="#2a78d6", linewidths=0)
    limits = [2_000, 1_000_000]
    ax.plot(limits, limits, color="#52514e", lw=1)
    ax.text(300_000, 420_000, "perfect prediction", rotation=45, ha="center", va="center", fontsize=9)
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits,
           xlabel="Real rent (rupees, log scale)", ylabel="Predicted rent (rupees, log scale)")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_title("Too high for cheap homes, too low for expensive ones", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "predicted_vs_real.png", dpi=180)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    homes = load_data()

    for column in ["City", "BHK", "Furnishing Status", "Tenant Preferred"]:
        table = rent_by(homes, column)
        print(f"\n{table}")
        table.to_csv(RESULTS / f"rent_by_{column.lower().replace(' ', '_')}.csv")
    chart_cities(rent_by(homes, "City"))

    results, predictions = test_models(homes)
    print(f"\n{results.to_string(index=False)}")
    results.to_csv(RESULTS / "model_results.csv", index=False)
    best = predictions["Random Forest"]
    chart_predictions(homes, best)

    bands = pd.qcut(homes["Rent"], 4, labels=["Cheapest quarter", "2nd", "3rd", "Most expensive quarter"])
    gap = pd.Series(best, homes.index) / homes["Rent"] - 1
    print("\nTypical gap between predicted and real rent, %")
    print((gap.groupby(bands).median() * 100).round(1).to_string())

    model = build(MODELS["Random Forest"]).fit(homes[FEATURES], homes["Rent"])
    for city in ["Kolkata", "Mumbai"]:
        rent = predict_rent(model, City=city, BHK=2, Size=900, Bathroom=2,
                            **{"Furnishing Status": "Semi-Furnished", "Area Type": "Carpet Area",
                               "Tenant Preferred": "Bachelors/Family"})
        print(f"2 bedrooms, 900 sq ft in {city}: about {rent:,.0f} rupees a month")
