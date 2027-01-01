# Smoke Detection

**Question:** can sensor readings tell us when a fire alarm should go off?

**Data:** 62,630 readings, one per second, from a device that measures gases, particles, humidity, pressure and temperature.

## What I found

**The 2022 result looked better than it was.** My first notebook trained a neural network and reported 98.4% accuracy, but on the same rows it was trained on. In 2027 I came back to test it properly.

**Half of the data is a copy.** The file holds 5 recordings. Recording 2 repeats recording 1, and recording 5 repeats recording 4. Only the temperature differs. I removed the copies, which left 31,892 readings.

**Random test rows give the answer away.** Readings one second apart are almost the same. If one is in training and the next is in the test, the model has nearly seen the answer. A fairer test hides a whole recording.

| Accuracy | Random rows | Unseen recording 1 | Unseen recording 3 | Unseen recording 4 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 90% | 13% | 17% | 0% |
| Random Forest | 100% | 13% | 3% | 0% |
| Neural Network | 100% | 13% | 3% | 59% |

![Accuracy by test](results/accuracy_by_test.png)

## Conclusion

None of these models is ready to use. They learned what each recording looks like, not what smoke looks like. Three separate recordings are too few, and recording 4 has only 2 alarm readings. The next step would be more recordings, made in different places, with and without fire.

## How it works

`analysis.py` does the following:

1. `load_data()` splits the file into recordings. The `CNT` counter restarts at 0 in each one.
2. `find_copies()` finds recordings that repeat an earlier one.
3. `compare_tests()` tests three models on random rows, then on each recording they have not seen.

## Files

- `analysis.py` and [results](results): the 2027 analysis
- `SmokeDetection.ipynb`: my original notebook from 2022
- `smoke_detection_iot.csv`: the data
