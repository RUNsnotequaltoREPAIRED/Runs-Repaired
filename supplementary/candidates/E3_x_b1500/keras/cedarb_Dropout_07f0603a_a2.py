import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))

# Sanitize the 'rate' argument so it is a valid float between 0 and 1.
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)