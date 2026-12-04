# Example of the README and figure README/sphere_example.png.
# Run from the repository root: PYTHONPATH=. python README/sphere_example.py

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

# Figure: the OOB ball is the spherical cap {y in S^2 : arccos(<center, y>) <= radius},
# parametrized as cos(s) * center + sin(s) * (cos(t) * u + sin(t) * v), 0 <= s <= radius
import matplotlib.pyplot as plt

u = np.cross(center, [0.0, 0.0, 1.0])
u /= np.linalg.norm(u)
v = np.cross(center, u)
s, t = np.meshgrid(np.linspace(0, radius, 30), np.linspace(0, 2 * np.pi, 120))
cap = (np.cos(s)[..., None] * center
       + np.sin(s)[..., None] * (np.cos(t)[..., None] * u + np.sin(t)[..., None] * v))
assert np.allclose(np.arccos(np.clip(cap @ center, -1, 1)), s)  # Geodesic distance to center

fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d", computed_zorder=False)
ph, th = np.meshgrid(np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 80))
ax.plot_wireframe(np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph),
                  color="lightblue", alpha=0.3, linewidth=0.8)
x = np.linspace(-0.5, 0.5, 100)
ax.plot(np.cos(x), np.sin(x), 0 * x, color="black", linewidth=1)  # Regression function
ax.scatter(*Y.T, color="#ee6100", s=6)
ax.plot_surface(*(1.002 * cap).transpose(2, 0, 1), color="#A534BC", alpha=0.5, linewidth=0)
ax.scatter(*(1.004 * center), color="black", s=20)
ax.set_proj_type("ortho")
ax.view_init(elev=15, azim=0)
ax.set_box_aspect((1, 1, 1), zoom=1.45)
ax.set_axis_off()
fig.savefig("README/sphere_example.png", dpi=150, bbox_inches="tight")
