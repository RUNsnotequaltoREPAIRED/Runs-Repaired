import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        arr = np.asarray(rate, dtype=float).ravel()
        rate = float(arr[0]) if arr.size > 0 else 0.0
    rate = float(rate)
    data['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.Dropout(**data)