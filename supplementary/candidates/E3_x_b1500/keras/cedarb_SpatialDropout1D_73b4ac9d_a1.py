import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate_arr = np.asarray(rate).flatten()
    rate = float(rate_arr[0]) if rate_arr.size > 0 else 0.5
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)