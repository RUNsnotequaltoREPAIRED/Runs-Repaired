import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))

# Sanitize the `rate` argument: Dropout requires a float in [0, 1)
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if (not np.isfinite(rate)) or (rate < 0) or (rate >= 1):
        # Remap invalid values into the valid range instead of failing
        rate = float(np.clip(rate, 0.0, 1.0 - 1e-7)) if np.isfinite(rate) else 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)