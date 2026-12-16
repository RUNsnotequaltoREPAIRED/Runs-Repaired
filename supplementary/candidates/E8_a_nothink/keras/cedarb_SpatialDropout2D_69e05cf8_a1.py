import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))
if 'rate' in data:
    r = data['rate']
    if isinstance(r, np.ndarray):
        r = float(np.asarray(r).ravel()[0])
    elif isinstance(r, (list, tuple)):
        r = float(r[0])
    data['rate'] = r
tensorflow.keras.layers.SpatialDropout2D(**data)