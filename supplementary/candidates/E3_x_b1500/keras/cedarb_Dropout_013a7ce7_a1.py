import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = rate[0] if len(rate) > 0 else 0.5
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    if not (0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)