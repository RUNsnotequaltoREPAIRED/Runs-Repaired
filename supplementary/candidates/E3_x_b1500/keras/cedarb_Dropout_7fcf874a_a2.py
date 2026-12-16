import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))


def _sanitize_rate(rate):
    # Unwrap list/tuple/ndarray containers
    if isinstance(rate, (list, tuple, np.ndarray)):
        if isinstance(rate, np.ndarray):
            if rate.size == 0:
                return 0.5
            rate = rate.flatten()[0]
        else:
            if len(rate) == 0:
                return 0.5
            rate = rate[0]
    # Coerce to float
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        return 0.5
    # Validate range and finiteness
    if np.isnan(rate) or np.isinf(rate):
        return 0.5
    if not (0.0 <= rate <= 1.0):
        return 0.5
    return rate


def sanitize_dropout_kwargs(kwargs):
    sanitized = dict(kwargs)
    sanitized['rate'] = _sanitize_rate(sanitized.get('rate', 0.5))
    # Sanitize optional noise_shape if present
    if 'noise_shape' in sanitized and sanitized['noise_shape'] is not None:
        ns = sanitized['noise_shape']
        if isinstance(ns, (list, tuple)):
            try:
                sanitized['noise_shape'] = [int(d) for d in ns if int(d) > 0] or None
            except (TypeError, ValueError):
                sanitized['noise_shape'] = None
        elif isinstance(ns, np.ndarray):
            sanitized['noise_shape'] = tuple(int(d) for d in ns.flatten() if int(d) > 0) or None
        else:
            sanitized['noise_shape'] = None
    # Sanitize optional seed
    if 'seed' in sanitized:
        try:
            sanitized['seed'] = int(sanitized['seed'])
        except (TypeError, ValueError):
            sanitized.pop('seed', None)
    return sanitized


data = sanitize_dropout_kwargs(data)
tensorflow.keras.layers.Dropout(**data)