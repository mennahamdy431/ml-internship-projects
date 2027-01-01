# Machine Learning Internship Projects

Two machine learning projects that started in an internship I did while at university in 2022. Both use public practice datasets, not company data. The Python analyses and the model tests were added in 2027.

| Project | Main finding | Tools |
| --- | --- | --- |
| [1. Smoke detection](1-smoke-detection) | Models that score up to 100% on random rows fail on a recording they have not seen | Python, scikit-learn, Keras |
| [2. House rent](2-house-rent) | City and size explain most of the rent. Half of the predictions are within 24% of the real rent | Python, pandas, scikit-learn |

![Accuracy on random rows and on unseen recordings](1-smoke-detection/results/accuracy_by_test.png)

## Run the analyses

Tested with Python 3.11. Each takes under a minute.

```
pip install -r requirements.txt
python 1-smoke-detection/analysis.py
python 2-house-rent/analysis.py
```

Each script prints its tables and saves them, with the charts, in a `results` folder.
