import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        arr = np.asarray(rate, dtype=float).ravel()
        rate = float(arr[0]) if arr.size > 0 else 0.0
    data['rate'] = min(max(float(rate), 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)