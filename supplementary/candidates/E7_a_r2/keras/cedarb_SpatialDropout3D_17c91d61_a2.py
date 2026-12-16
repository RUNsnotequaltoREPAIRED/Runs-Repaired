import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))

# Sanitize the loaded arguments so the layer can be constructed
if not isinstance(data, dict):
    data = {}

# Keep only the arguments SpatialDropout3D actually accepts
allowed_keys = {'rate', 'seed', 'name', 'dtype'}
data = {k: v for k, v in data.items() if k in allowed_keys}

# Validate/clamp `rate` into the valid range [0, 1)
rate = data.get('rate', 0.5)
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.5
if rate < 0.0 or rate >= 1.0:
    rate = min(max(rate, 0.0), 0.999)
data['rate'] = rate

# Ensure `seed` is an int or None
if 'seed' in data and data['seed'] is not None:
    try:
        data['seed'] = int(data['seed'])
    except (TypeError, ValueError):
        data['seed'] = None

tensorflow.keras.layers.SpatialDropout3D(**data)