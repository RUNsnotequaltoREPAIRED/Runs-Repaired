import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))

# Sanitize the `rate` argument so it is a valid float in [0, 1]
if 'rate' in data:
    rate = data['rate']
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    if not np.isfinite(rate):
        rate = 0.0
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)