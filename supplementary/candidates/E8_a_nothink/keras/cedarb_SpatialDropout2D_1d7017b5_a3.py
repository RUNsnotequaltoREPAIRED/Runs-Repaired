import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))
rate = data['rate']
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = float(np.asarray(rate).ravel()[0])
else:
    rate = float(rate)
data['rate'] = min(max(rate, 0.0), 0.5)
tensorflow.keras.layers.SpatialDropout2D(**data)