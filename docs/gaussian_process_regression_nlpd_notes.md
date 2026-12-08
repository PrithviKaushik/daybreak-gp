# Gaussian Process Regression & Probabilistic Evaluation Notes

**Reference:** C. E. Rasmussen & C. K. I. Williams, *Gaussian Processes for Machine Learning* (GPML), Chapter 2 (Sections 2.2–2.5).  
**Project Context:** `daybreak-gp` — Hourly SOLETE Solar PV Forecasting.

---

## 1. Function-Space View (GPML Section 2.2)

In standard parametric regression (such as linear regression), we learn a fixed set of weights $w$ to draw a single curve through the data. A **Gaussian Process (GP)** flips this approach by placing a probability distribution directly over **all possible functions**.

### Core Building Blocks
* **The Prior (before seeing data):** An infinite collection of smooth curves specified by a **mean function** $m(x)$ (usually $0$ after target standardization) and a **covariance function (kernel)** $k(x, x')$.
* **The Kernel $k(x, x')$:** Measures similarity between two inputs (e.g., two timestamps). For a stationary RBF (Squared Exponential) kernel:
  $$k(x, x') = \sigma_f^2 \exp\left(-\frac{(x - x')^2}{2\ell^2}\right)$$
  When two hours are close together, $k(x, x')$ is high (their solar power values covary strongly). When they are far apart, $k(x, x') \to 0$.
* **The Posterior (after seeing data):** Conditioning the GP prior on observed training data $\mathcal{D} = (X, y)$ filters out curves that disagree with the observations.
  * Near training points, surviving curves pinch together $\rightarrow$ **low uncertainty**.
  * In gaps (interpolation) or beyond the last observation (extrapolation), curves fan out $\rightarrow$ **high uncertainty**.

### Predictive Equations (GPML Eq. 2.25 & 2.26)
For a new test input $x_*$, the GP posterior over the latent (noise-free) function value $f_* = f(x_*)$ is a Gaussian distribution with:

1. **Predictive Mean ($\bar{f}_*$):**
   $$\bar{f}_* = k_*^\top (K + \sigma_n^2 I)^{-1} y$$
   *Intuition:* A weighted average of the training targets $y$, where training points closer to $x_*$ (higher kernel similarity) receive larger weights.

2. **Latent Predictive Variance ($\mathbb{V}[f_*]$):**
   $$\mathbb{V}[f_*] = k(x_*, x_*) - k_*^\top (K + \sigma_n^2 I)^{-1} k_*$$
   *Intuition:* **Prior variance** minus the **variance reduction** gained from observing the training data. Notice that the variance depends only on the input locations $X$ and $x_*$, not on the target values $y$.

### Latent vs. Noisy Predictive Variance (Critical for Code)
Real solar sensors contain measurement noise $\epsilon \sim \mathcal{N}(0, \sigma_n^2)$, so $y = f(x) + \epsilon$.
* $\mathbb{V}[f_*]$ only captures uncertainty in the *true underlying signal*.
* To predict an actual noisy observation $y_*$, we must add the observation noise variance back in:
  $$\sigma_*^2 = \mathbb{V}[f_*] + \sigma_n^2$$
* **In GPyTorch:** `model(X_test)` returns the latent distribution $f_*$. Wrapping it as `likelihood(model(X_test))` adds $\sigma_n^2$ to give the predictive distribution over $y_*$.

---

## 2. Hyperparameters: The Three Knobs (GPML Section 2.3)

A stationary RBF GP with Gaussian observation noise is governed by three hyperparameters $\theta = (\ell, \sigma_f^2, \sigma_n^2)$:

| Hyperparameter | Role | Too Small | Too Large |
| :--- | :--- | :--- | :--- |
| **Length-scale ($\ell$)** | How quickly the function can vary over time | Hyper-wiggly fit; interpolates noise; error bars blow up immediately away from training points | Over-smoothed, stiff curve; blames real solar peaks/clouds on random noise |
| **Signal variance ($\sigma_f^2$)** | Overall vertical amplitude of the function | Underestimates peak daylight swings | Overly wide prior uncertainty far from data |
| **Noise variance ($\sigma_n^2$)** | Expected sensor/weather jitter around the signal | Overfits individual hourly fluctuations | Ignores real local structure |

During training, we optimize $\theta$ by maximizing the **Exact Marginal Log-Likelihood (MLL)** (GPML Eq. 2.30), which automatically balances **data fit** against **model complexity** (Bayesian Occam's razor) without requiring manual regularization weights.

---

## 3. Decision Theory for Point Predictions (GPML Section 2.4)

A GP outputs a full predictive distribution $\mathcal{N}(\bar{f}_*, \sigma_*^2)$ rather than a single number. When a downstream task requires a single point estimate $\hat{y}$, decision theory selects the value that minimizes expected loss:
* **Squared Error Loss** $(y - \hat{y})^2$ (RMSE/MSE) $\rightarrow$ optimal guess is the **mean**.
* **Absolute Error Loss** $|y - \hat{y}|$ (MAE) $\rightarrow$ optimal guess is the **median**.

Because a Gaussian distribution is perfectly symmetric, its mean and median are identical. Therefore, $\bar{f}_*$ is the optimal point prediction for both RMSE and MAE.

---

## 4. Deep Dive: Negative Log Predictive Density (GPML Section 2.5)

Point metrics like RMSE and MAE only evaluate $\bar{f}_*$ and completely ignore whether the model's uncertainty $\sigma_*$ is calibrated. **Negative Log Predictive Density (NLPD)**—called *negative log probability* in GPML Eq. 2.34—evaluates the entire predictive distribution.

### Step-by-Step Derivation
Start from the 1D Gaussian probability density function for a true test target $y_i$ under the model's predictive distribution $\mathcal{N}(\mu_i, \sigma_i^2)$:
$$p(y_i \mid \mu_i, \sigma_i^2) = \frac{1}{\sqrt{2\pi\sigma_i^2}} \exp\left(-\frac{(y_i - \mu_i)^2}{2\sigma_i^2}\right)$$

Take the natural logarithm:
$$\log p(y_i \mid \mu_i, \sigma_i^2) = -\frac{1}{2}\log(2\pi\sigma_i^2) - \frac{(y_i - \mu_i)^2}{2\sigma_i^2}$$

Negate it to convert probability into a **loss** (so lower is better) and average over all $N$ test points:
$$\text{NLPD} = \frac{1}{N}\sum_{i=1}^{N} \left[ \underbrace{\frac{1}{2}\log(2\pi\sigma_i^2)}_{\text{Spread Penalty}} + \underbrace{\frac{(y_i - \mu_i)^2}{2\sigma_i^2}}_{\text{Overconfidence Penalty}} \right]$$

### Anatomy of the Two Terms
1. **Spread Penalty** $\frac{1}{2}\log(2\pi\sigma_i^2)$: Grows logarithmically as $\sigma_i$ increases. Prevents a model from "cheating" by predicting absurdly wide uncertainty intervals.
2. **Overconfidence Penalty** $\frac{(y_i - \mu_i)^2}{2\sigma_i^2}$: Scales the squared error by the inverse variance. If a model is wrong *and* claims to be very confident ($\sigma_i \to 0$), this term explodes quadratically.

### Worked Numerical Example
Suppose true solar generation is $y_* = 4.0\text{ kW}$, and three models all predict $\mu_* = 3.0\text{ kW}$ (same $1.0\text{ kW}$ point error, identical RMSE/MAE):

| Model | Predicted $\sigma_*$ | Spread Penalty $\frac{1}{2}\log(2\pi\sigma_*^2)$ | Overconfidence Penalty $\frac{(1.0)^2}{2\sigma_*^2}$ | Total NLPD (Lower = Better) |
| :--- | :---: | :---: | :---: | :---: |
| **A (Overconfident)** | $0.1\text{ kW}$ | $-1.38$ | $50.00$ | **$48.62$** (catastrophic) |
| **B (Overly Vague)** | $10.0\text{ kW}$ | $3.22$ | $0.005$ | **$3.23$** (poor) |
| **C (Well-Calibrated)** | $1.0\text{ kW}$ | $0.92$ | $0.50$ | **$1.42$** (best) |

### Why NLPD Matters for `daybreak-gp`
* **Proper Scoring Rule:** NLPD is a *strictly proper scoring rule*—its expected value is uniquely minimized when the model's predictive distribution matches the true data-generating distribution.
* **Complements PICP and MPIW:**
  * **95% PICP (Coverage)** checks what fraction of true values fall inside $[\mu_i - 1.96\sigma_i, \mu_i + 1.96\sigma_i]$ (target $\approx 0.95$).
  * **95% MPIW (Sharpness)** measures the average width $2 \times 1.96\sigma_i$.
  * **NLPD** combines accuracy, calibration, and sharpness into a single smooth scalar.
* **Non-Stationarity Story:** Stratifying NLPD by `night`, `ramp`, and `daylight` exposes where a stationary RBF kernel fails—typically assigning unnecessary variance at `night` (hurting the spread penalty) or underfitting rapid sunrise/sunset `ramp` transitions (hurting the overconfidence penalty).

---

## 5. Implementation Guardrails for `daybreak-gp`

1. **Always include observation noise:** Pass `likelihood(model(X_test)).stddev`, never `model(X_test).stddev`, into NLPD and PICP.
2. **Guard against invalid standard deviations:** In `gaussian_nlpd`, explicitly raise a `ValueError` if any $\sigma_i \le 0$. Never silently clamp $\sigma_i$ to a tiny epsilon.
3. **Unscale before evaluating:** If targets were standardized using training statistics $(m_y, s_y)$, convert predictions back to kilowatts before computing metrics:
   $$\mu_{\text{kW}} = \mu_{\text{scaled}} \cdot s_y + m_y, \qquad \sigma_{\text{kW}} = \sigma_{\text{scaled}} \cdot s_y$$
4. **Do not clip negative predictions before NLPD:** A Gaussian likelihood can predict slightly negative solar power at night. Log `negative_prediction_count` separately, but keep raw predictions for NLPD so the Gaussian density assumptions remain valid.
5. **Unit-test anchor:** For $y = [1, 2, 3]$, $\mu = [1, 2, 3]$, $\sigma = [1, 1, 1]$, the squared-error term is $0$, so NLPD must equal $\frac{1}{2}\log(2\pi) \approx 0.9189385$.