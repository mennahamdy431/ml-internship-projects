# House Rent

**Question:** what decides the rent of a home, and can we predict it?

**Data:** 4,746 homes listed for rent in six Indian cities, April to July 2022. I removed 91 listings under 100 sq ft and one with a rent of 3.5 million, because they look like typing mistakes.

## What I found

- **City matters most.** Mumbai costs 71 rupees per square foot a month, against 25 in Delhi and 13 in Kolkata.
- **Larger homes cost much more.** The median rent is 9,000 rupees for 1 bedroom, 15,000 for 2 and 32,000 for 3.
- **Furnished homes cost more.** Their median is 28,000 rupees, against 12,000 for unfurnished ones. Some of that gap comes from city and size.

![Rent per square foot by city](results/rent_by_city.png)

## Can we predict the rent?

Each home's rent was predicted by a model that had not seen that home (5-fold cross-validation).

| Model | Typical error (rupees) | Typical error (%) | Within 25% of the real rent |
| --- | --- | --- | --- |
| **Random Forest** | 3,965 | 24% | 52% |
| Linear Regression | 4,295 | 26% | 49% |
| Always the median rent | 8,000 | 56% | 25% |

The Random Forest halves the error of a simple guess. It is good enough for a rough range, not for setting a price. It guesses about 23% too high for the cheapest quarter of homes and 15% too low for the most expensive quarter.

![Predicted and real rent](results/predicted_vs_real.png)

The model does not use the neighbourhood, which probably explains part of the error. The data has 2,209 different neighbourhood names for 4,654 homes, too many to learn from directly.

## How it works

`analysis.py` does the following:

1. `load_data()` removes the listings that look wrong.
2. `rent_by()` compares rents by city, bedrooms, furnishing and tenant type.
3. `test_models()` compares two models with a simple guess.
4. `predict_rent()` estimates the rent of one home from its details.

## Files

- `analysis.py` and [results](results): the analysis, added in 2027
- `House_Rent_Dataset.csv`: the data from the 2022 internship
