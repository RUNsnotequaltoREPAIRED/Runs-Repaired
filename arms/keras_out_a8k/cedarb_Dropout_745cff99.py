import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = rate.flatten()[0] if rate.size > 0 else 0.0
    elif isinstance(rate, (list, tuple)):
        rate = rate[0] if len(rate) > 0 else 0.0
    if isinstance(rate, np.generic):
        rate = rate.item()
    rate = float(rate)
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)