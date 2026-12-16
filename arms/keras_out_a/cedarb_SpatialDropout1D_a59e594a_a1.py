import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a59e594ad2e5501af5fdd85721c2cc3e53bde044.p', 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = np.asarray(rate).ravel()[0]
rate = float(rate)
if rate < 0.0:
    rate = 0.0
elif rate > 1.0:
    rate = 1.0
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)