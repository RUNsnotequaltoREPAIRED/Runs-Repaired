import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9423aa891b2797e806c94048102671b63dddf40f.p', 'rb'))

if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

negative_slope = data.get('negative_slope')
if negative_slope is None or (isinstance(negative_slope, float) and (np.isnan(negative_slope) or negative_slope < 0 or not np.isfinite(negative_slope))):
    data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)