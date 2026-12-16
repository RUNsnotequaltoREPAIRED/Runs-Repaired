import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))
if 'negative_slope' in data:
    if data['negative_slope'] is None or data['negative_slope'] < 0 or not np.isfinite(data['negative_slope']):
        data['negative_slope'] = 0.3
if 'alpha' in data:
    if data['alpha'] is None or data['alpha'] < 0 or not np.isfinite(data['alpha']):
        data['alpha'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)