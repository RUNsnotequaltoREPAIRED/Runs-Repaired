import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(np.asarray(rate).reshape(-1)[0])
    rate = float(rate)
    if not (0.0 <= rate < 1.0):
        rate = abs(rate)
        if rate >= 1.0:
            rate = rate % 1.0 if rate % 1.0 != 0.0 else 0.5
        if rate >= 1.0:
            rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)