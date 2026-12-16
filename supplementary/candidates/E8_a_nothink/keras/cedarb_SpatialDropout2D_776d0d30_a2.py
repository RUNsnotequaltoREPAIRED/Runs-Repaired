import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/776d0d303a8dc39c72333a7f80f551ac7242b122.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not (0 <= rate <= 1):
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)