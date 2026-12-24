"""Fusion comparisons trained on the inner out-of-fold probabilities."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HIDDEN = 8
MLP_L2 = 0.01
MLP_PRIOR_BETA = 0.45
LOGISTIC_C = 1.0


def _inputs(t, v):
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    if t.ndim != 2 or t.shape[1] != 3 or t.shape != v.shape:
        raise ValueError('Text and image probabilities must have the same (n, 3) shape')
    for values in (t, v):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError('Text and image probabilities must be finite and nonnegative')
        if not np.allclose(values.sum(axis=1), 1):
            raise ValueError('Text and image probability rows must sum to one')
    return t, v


def _features(t, v):
    text_entropy = -(t * np.log(t.clip(1e-12))).sum(axis=1) / np.log(3)
    image_entropy = -(v * np.log(v.clip(1e-12))).sum(axis=1) / np.log(3)
    disagreement = 0.5 * np.abs(t - v).sum(axis=1)
    return np.column_stack((t, v, text_entropy, image_entropy, disagreement))


def _fit_mlp(x, text_true, image_true):
    # The last input row stores the hidden bias, and the last output weight stores the scalar bias.
    x_bias = np.column_stack((x, np.ones(len(x))))
    split = x_bias.shape[1] * HIDDEN
    difference = image_true - text_true

    def objective(theta):
        weights = theta[:split].reshape(-1, HIDDEN)
        output = theta[split:]
        hidden = np.tanh(x_bias @ weights)
        w = expit(hidden @ output[:-1] + output[-1])
        probability = (1 - w) * text_true + w * image_true + 1e-12
        loss = -np.log(probability).mean() + 0.5 * MLP_L2 * (theta @ theta)

        d_output = -(difference / probability) * w * (1 - w) / len(x)
        d_hidden = d_output[:, None] * output[:-1] * (1 - hidden**2)
        gradient = np.r_[(x_bias.T @ d_hidden).ravel(), hidden.T @ d_output, d_output.sum()]
        return loss, gradient + MLP_L2 * theta

    initial = np.random.default_rng(43).normal(0, 0.1, split + HIDDEN + 1)
    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                      options={'maxiter': 500, 'ftol': 1e-10, 'gtol': 1e-7})
    if not result.success:
        raise RuntimeError(f'MLP fusion fit failed: {result.message}')
    return {
        'input': result.x[:split].reshape(-1, HIDDEN).tolist(),
        'output': result.x[split:].tolist(),
    }


def _fit_logistic(x, y, class_weight=None):
    model = LogisticRegression(C=LOGISTIC_C, class_weight=class_weight, solver='lbfgs',
                               max_iter=500, tol=1e-6)
    model.fit(x, y)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError('Logistic fusion fit reached the iteration limit')
    return {'coef': model.coef_.tolist(), 'intercept': model.intercept_.tolist()}


def _gentle_weights(y):
    counts = np.bincount(y, minlength=2)
    weights = 1 / np.sqrt(counts)
    return dict(enumerate(weights / np.average(weights, weights=counts)))


def fit_models(t, v, y):
    """Fit the fixed comparisons and return JSON-serializable coefficients."""
    t, v = _inputs(t, v)
    y = np.asarray(y)
    if y.shape != (len(t),) or not np.array_equal(np.unique(y), [0, 1, 2]):
        raise ValueError('The training labels must include all of 0, 1 and 2')
    y = y.astype(int)
    scaler = StandardScaler()
    x = scaler.fit_transform(_features(t, v))
    rows = np.arange(len(y))
    neutral = (y == 1).astype(int)
    nonneutral = y != 1
    positive = y[nonneutral] // 2
    return {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'mlp': _fit_mlp(x, t[rows, y], v[rows, y]),
        'plain': _fit_logistic(x, y),
        'balanced': _fit_logistic(x, y, 'balanced'),
        'cascade': {
            'neutral': _fit_logistic(x, neutral, _gentle_weights(neutral)),
            'positive': _fit_logistic(x[nonneutral], positive, _gentle_weights(positive)),
        },
    }


def _standardize(params, t, v):
    return (_features(t, v) - params['mean']) / params['scale']


def _image_weights(params, x):
    weights = np.asarray(params['input'])
    output = np.asarray(params['output'])
    hidden = np.tanh(x @ weights[:-1] + weights[-1])
    return expit(hidden @ output[:-1] + output[-1])


def gate_weights(params, t, v):
    """Return the gate's image weights before adjusting for class priors."""
    t, v = _inputs(t, v)
    return _image_weights(params['mlp'], _standardize(params, t, v))


def _logits(params, x):
    return x @ np.asarray(params['coef']).T + params['intercept']


def predict_models(params, t, v, prior):
    """Return probabilities in negative, neutral, positive order for every comparison."""
    t, v = _inputs(t, v)
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (3,) or not np.all(np.isfinite(prior) & (prior > 0)):
        raise ValueError('The class prior must contain three finite, positive values')
    x = _standardize(params, t, v)

    w = _image_weights(params['mlp'], x)[:, None]
    mixture = ((1 - w) * t + w * v) / prior**MLP_PRIOR_BETA
    neutral = expit(_logits(params['cascade']['neutral'], x).ravel())
    positive = expit(_logits(params['cascade']['positive'], x).ravel())
    return {
        'mlp': mixture / mixture.sum(axis=1, keepdims=True),
        'plain': softmax(_logits(params['plain'], x), axis=1),
        'balanced': softmax(_logits(params['balanced'], x), axis=1),
        'cascade': np.column_stack(((1 - neutral) * (1 - positive), neutral,
                                    (1 - neutral) * positive)),
    }
