import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/8cf8ec36add1a5d7eb5f60a671f9330cc41859c1.p', 'rb'))

if not isinstance(data, dict):
    data = {}


def scalar(value, default=None):
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return default
        return arr.reshape(-1)[0]
    except Exception:
        return default


kwargs = {}

# ---- rate: must be a scalar float in [0, 1] ----
rate_val = scalar(data.get('rate'), default=0.5)
try:
    rate_val = float(rate_val)
except (TypeError, ValueError):
    rate_val = 0.5
if not np.isfinite(rate_val):
    rate_val = 0.5
kwargs['rate'] = min(max(rate_val, 0.0), 1.0)

# ---- noise_shape: 1D tuple of positive ints (or None) ----
ns = data.get('noise_shape')
if ns is not None:
    try:
        ns_arr = np.asarray(ns).astype(np.int64).reshape(-1)
        if ns_arr.size:
            kwargs['noise_shape'] = tuple(max(int(d), 1) for d in ns_arr)
    except Exception:
        pass

# ---- seed: int or None ----
seed_val = scalar(data.get('seed'))
if seed_val is not None:
    try:
        kwargs['seed'] = int(seed_val)
    except (TypeError, ValueError):
        pass

# ---- standard layer kwargs ----
for key in ('batch_input_shape', 'input_shape'):
    val = data.get(key)
    if val is not None:
        try:
            kwargs[key] = tuple(int(d) for d in np.asarray(val).reshape(-1))
        except Exception:
            pass

name_val = data.get('name')
if isinstance(name_val, str) and name_val:
    kwargs['name'] = name_val

trainable_val = scalar(data.get('trainable'))
if trainable_val is not None:
    kwargs['trainable'] = bool(trainable_val)

dtype_val = data.get('dtype')
if dtype_val is not None:
    try:
        tensorflow.as_dtype(dtype_val)
        kwargs['dtype'] = dtype_val
    except (TypeError, ValueError):
        pass

tensorflow.keras.layers.AlphaDropout(**kwargs)