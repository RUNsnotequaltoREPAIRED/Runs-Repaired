import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        rate = np.asarray(rate).ravel()
        rate = float(rate.flat[0]) if rate.size > 0 else 0.0
    else:
        rate = float(rate)
    if not (0.0 <= rate <= 1.0):
        rate = float(np.clip(rate, 0.0, 1.0))
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)