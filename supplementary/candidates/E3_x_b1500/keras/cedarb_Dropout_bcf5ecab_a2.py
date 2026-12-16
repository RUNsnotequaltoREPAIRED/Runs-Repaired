import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb'))

# Sanitize arguments: Dropout requires a scalar float 'rate' within [0, 1].
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray) or isinstance(rate, (list, tuple)):
        rate = np.asarray(rate, dtype=float).flatten()
        rate = float(rate[0]) if rate.size else 0.0
    else:
        rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)