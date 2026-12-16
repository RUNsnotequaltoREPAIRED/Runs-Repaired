import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))
rate = data.get('rate')
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = np.asarray(rate, dtype=float).ravel()[0]
data['rate'] = float(rate)
tensorflow.keras.layers.SpatialDropout2D(**data)