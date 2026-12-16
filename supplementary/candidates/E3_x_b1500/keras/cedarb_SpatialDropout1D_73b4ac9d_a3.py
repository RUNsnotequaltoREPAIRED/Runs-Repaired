import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

rate = data.get('rate', None)
if not isinstance(rate, (int, float, np.integer, np.floating)) or not (0.0 <= float(rate) <= 1.0):
    data['rate'] = 0.5
else:
    data['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**data)