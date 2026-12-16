import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))

rate = data.get('rate', 0.0)
if isinstance(rate, (list, tuple, np.ndarray)):
    if isinstance(rate, np.ndarray):
        rate = rate.flatten().tolist()
    rate = rate[0] if len(rate) > 0 else 0.0
if rate is None:
    rate = 0.0
data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)