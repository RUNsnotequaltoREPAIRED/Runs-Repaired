import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9f617a0b47dde941946504093804d19d2d34f802.p', 'rb'))

# Sanitize the `rate` argument: Dropout requires a float in [0, 1].
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if (not np.isfinite(rate)) or rate < 0.0 or rate > 1.0:
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)