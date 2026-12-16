import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cbaf20a4386f7ee729a0fd18f35a122f45187590.p', 'rb'))

# Sanitize the `rate` argument so it is a valid float between 0 and 1
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.0
    if not np.isfinite(rate):
        rate = 0.0
    data['rate'] = float(np.clip(rate, 0.0, 1.0))
else:
    data['rate'] = 0.0

tensorflow.keras.layers.Dropout(**data)