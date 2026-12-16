import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))

if 'rate' in data and data['rate'] is not None and not np.isscalar(data['rate']):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])

tensorflow.keras.layers.SpatialDropout2D(**data)