import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))

# Sanitize invalid arguments
if 'negative_slope' in data:
    val = data['negative_slope']
    if val is None or (isinstance(val, (int, float)) and (np.isnan(val) or val < 0)):
        data['negative_slope'] = 0.3
if 'alpha' in data:
    val = data['alpha']
    if val is None or (isinstance(val, (int, float)) and (np.isnan(val) or val < 0)):
        data.pop('alpha', None)

tensorflow.keras.layers.LeakyReLU(**data)