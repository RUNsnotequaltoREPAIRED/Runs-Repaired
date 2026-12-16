import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    vals = list(np.asarray(data['rate']).ravel())
    data['rate'] = float(vals[0]) if len(vals) > 0 else 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)