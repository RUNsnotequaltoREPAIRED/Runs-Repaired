import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))

# Convert array-like arguments (e.g., rate) to scalars so Keras' range check works.
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        rate = np.asarray(rate).ravel()
        if rate.size > 0:
            data['rate'] = float(rate.flat[0])

tensorflow.keras.layers.SpatialDropout2D(**data)