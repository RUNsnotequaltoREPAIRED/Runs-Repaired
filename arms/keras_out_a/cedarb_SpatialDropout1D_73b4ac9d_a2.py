import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(rate[0]) if len(rate) > 0 else 0.5
    if not isinstance(rate, (int, float)) or not (0 <= float(rate) <= 1):
        rate = 0.5
    data['rate'] = float(rate)
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)