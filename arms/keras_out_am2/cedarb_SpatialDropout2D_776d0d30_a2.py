import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/776d0d303a8dc39c72333a7f80f551ac7242b122.p', 'rb'))
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (int, float, np.floating, np.integer)):
        if rate < 0 or rate > 1 or np.isnan(rate) or np.isinf(rate):
            data['rate'] = 0.5
    else:
        data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout2D(**data)