# Out-of-bag prediction balls for random forests in metric spaces

## Overview

This repository contains the code and the saved results to reproduce the figures and tables of the article *Out-of-bag prediction balls for random forests in metric spaces* (Serrano and García-Portugués, 2026) and its Supplementary Material (SM).

Given a sample $`\mathcal{L}_n=\lbrace(X_i,Y_i)\rbrace_{i=1}^n`$ with responses in a metric space $`(\mathcal{Y}, d_\mathcal{Y})`$, the out-of-bag (OOB) prediction ball for predictors $`x`$ with significance level $`\alpha`$ is

$$\mathrm{PB}^{\mathrm{oob}}_{1-\alpha}(x,\mathcal{L}_n)=\lbrace y\in\mathcal{Y}: d_\mathcal{Y}(\widehat{m}(x),y)\leq \widehat{R}_{[1-\alpha,n]}\rbrace,$$

where $`\widehat{m}`$ is a random forest (RF) and $`\widehat{R}_{[1-\alpha,n]}`$ is the $`(1-\alpha)`$-quantile of the OOB errors $`\widehat{R}^{\mathrm{oob}}_i=d_\mathcal{Y}(Y_i,\widehat{Y}_{(i)})`$, $`i=1,\ldots,n`$.

The code builds on [pyfrechet](https://github.com/matthieubulte/pyfrechet) (commit `3e02448261f47f95649693b968a47c9a95be3e6e`), the implementation of RFs in metric spaces by [Bulté and Sørensen (2024)](https://doi.org/10.1016/j.csda.2024.107995). The copy in `pyfrechet/` adds OOB predictions, new metric spaces, and other features required in the paper.

## Installation

The code was run with Python 3.9.9. The modified `pyfrechet` is not installed as a package, so scripts and notebooks are run from the repository root.

```sh
git clone https://github.com/dieseor/oob_balls.git
cd oob_balls
conda create -n pballs python=3.9.9
conda activate pballs
pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.3.1 geomstats==2.8.0 \
  geopy==2.4.1 kmedoids==0.5.3.1 joblib==1.4.0 tqdm==4.67.1 pandas==2.2.2 \
  matplotlib==3.9.4 seaborn==0.13.2 statsmodels==0.14.4 notebook
```

`requirements.txt` lists the complete environment used for the paper.

## Usage

### Example on the sphere

```python
import numpy as np
from pyfrechet.metric_spaces import MetricData, Sphere
from pyfrechet.regression.bagged_regressor import BaggedRegressor
from pyfrechet.regression.trees import Tree

# Simulate data: scalar covariate X and noisy responses Y on the sphere S^2
rng = np.random.default_rng(0)
X = rng.uniform(-0.5, 0.5, size=(50, 1))
Y = np.column_stack((np.cos(X[:, 0]), np.sin(X[:, 0]), np.zeros(50)))
Y += 0.05 * rng.normal(size=Y.shape)
Y /= np.linalg.norm(Y, axis=1, keepdims=True)

# Train the random forest
forest = BaggedRegressor(
    estimator=Tree(split_type="2means", impurity_method="cart", min_split_size=5),
    n_estimators=200, bootstrap_fraction=1, bootstrap_replace=True, seed=5)
forest.fit(X, MetricData(Sphere(2), Y))

# OOB prediction ball at x = 0 with level 1 - alpha = 0.9
radius = np.quantile(forest.oob_errors(), 0.9, method="inverted_cdf")
center = forest.predict(np.array([[0.0]]))
print("center:", center.round(3))
print("radius:", radius.round(3))
```

```
center: [ 1.     0.018 -0.007]
radius: 0.121
```

### Example with SPD matrices

```python
import numpy as np
import matplotlib.pyplot as plt
from pyfrechet.metric_spaces import MetricData, CustomAffineInvariant
from pyfrechet.metric_spaces.utils import vectorize
from pyfrechet.regression.bagged_regressor import BaggedRegressor
from pyfrechet.regression.trees import Tree

# Simulate data: scalar covariate X and 2x2 SPD responses Y = A A^T, with A = [[1, X], [0, 1]] + noise
rng = np.random.default_rng(0)
X = rng.uniform(0, 1, size=(50, 1))
A = np.eye(2) + X[:, :, None] * np.array([[0, 1], [0, 0]]) + 0.1 * rng.normal(size=(50, 2, 2))
Y = A @ A.transpose(0, 2, 1)

# Train the random forest with the affine-invariant metric
M = CustomAffineInvariant(dim=2)
forest = BaggedRegressor(
    estimator=Tree(split_type="2means", impurity_method="cart", min_split_size=5),
    n_estimators=200, bootstrap_fraction=1, bootstrap_replace=True, seed=5)
forest.fit(X, MetricData(M, vectorize(Y)))

# OOB prediction ball at x = 0.5 with level 1 - alpha = 0.9
radius = np.quantile(forest.oob_errors(), 0.9, method="inverted_cdf")
center = forest.predict(np.array([[0.5]]))  # Stored as (a, c, b) for [[a, b], [b, c]]
C = center[[0, 2, 2, 1]].reshape(2, 2)

# Plot each SPD matrix S = L L^T as the ellipse L (cos t, sin t). Random matrices
# around the center are drawn if their distance to the center is at most the radius
B = np.linalg.cholesky(C) + 0.2 * rng.normal(size=(1000, 2, 2))
S = B @ B.transpose(0, 2, 1)
S_ball = S[M.d(MetricData(M, vectorize(S)), center) <= radius]
t = np.linspace(0, 2 * np.pi, 100)
for L in np.linalg.cholesky(S_ball[:100]):
    plt.plot(*L @ [np.cos(t), np.sin(t)], color="deepskyblue", alpha=0.2)
plt.plot(*np.linalg.cholesky(C) @ [np.cos(t), np.sin(t)], color="black", linewidth=2)
plt.axis("equal")
plt.axis("off")
plt.show()
```

<p align="center">
  <img src="README/spd_example.png" width="420" alt="OOB ball of SPD matrices">
</p>

## Data application: sunspot dynamics

Section 7 of Serrano and García-Portugués (2026) predicts the death locations of sunspot groups from their birth locations, with data from the R package [`rotasym`](https://CRAN.R-project.org/package=rotasym). OOB balls with the geodesic distance on $`\mathbb{S}^2`$ (green) are isotropic. Mapping the data onto the spheroid $`S^2_{0.5,1}`$ induces an anisotropic distance on $`\mathbb{S}^2`$, whose OOB balls (blue) capture the predominantly longitudinal motion of sunspots.

<p align="center">
  <img src="README/sunspot_trajectories.png" width="380" alt="Sunspot trajectories">
  <img src="README/sunspots_spheroid_balls.png" width="380" alt="OOB balls for sunspot death locations">
</p>

Left: displacements of sunspot groups from birth to death in the test sets of cycles 21–23, with positive (green) and negative (red) longitudinal increments. Right: 90% OOB balls for selected test points of cycle 23; red crosses and yellow dots denote predicted and true death locations. Only the frontal hemisphere is shown (Figure 6 in the paper).

## Reproducibility

Run `main_results.ipynb` from the repository root to generate the figures and tables of the paper and the SM from the saved results.

The simulation scripts are in the `simulations_*/` folders. They were run on a cluster in blocks of 25 data sets, for example:

```sh
python simulations_sphere/sphere_results.py 1
```

## References

Bulté, M. and Sørensen, H. (2024). Medoid splits for efficient random forests in metric spaces. *Computational Statistics & Data Analysis*, 198:107995. [doi:10.1016/j.csda.2024.107995](https://doi.org/10.1016/j.csda.2024.107995).

Serrano, D. and García-Portugués, E. (2026). Out-of-bag prediction balls for random forests in metric spaces. *arXiv:2510.04299*. [doi:10.48550/arXiv.2510.04299](https://doi.org/10.48550/arXiv.2510.04299).
