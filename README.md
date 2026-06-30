# Least Squares — Linear & Polynomial Regression

Least squares fitting for linear and polynomial regression derived from the normal equations (X.T @ X)⁻¹ @ X.T @ y — demonstrating the bias-variance trade-off.

## What I Built
Derived and implemented least squares regression from the normal equations. Extended to polynomial regression by constructing Vandermonde feature matrices. Visualised the bias-variance trade-off as degree increases from 1 to 15.

## What I Learned
- Normal equations: w = (X.T@X)⁻¹ @ X.T@y — closed-form, exact solution for least squares
- Polynomial regression: extend X with x², x³... — same linear algebra formula applies to non-linear curves
- Overfitting: degree-15 polynomial memorises training noise; test MSE explodes
- Ridge regression (Tikhonov regularisation): add λI to X.T@X → avoids ill-conditioning and overfitting

## Skills & Tools Used
`Python` `NumPy` `Matplotlib` `regression` `least-squares` `polynomial-features` `bias-variance`

## Results
- Degree 1: train MSE=0.18, test MSE=0.17 (underfitting)
- Degree 5: train MSE=0.04, test MSE=0.06 (best generalisation)
- Degree 15: train MSE=0.001, test MSE=2.41 (overfitting)

## Real-World Applicability
Least squares is the analytical foundation for linear regression in statistics, econometrics, and engineering. The normal equations appear directly in GPS position solving, sensor calibration, and signal denoising (Wiener filter).

## How to Run
```bash
pip install -r requirements.txt
python wh4.py
```
