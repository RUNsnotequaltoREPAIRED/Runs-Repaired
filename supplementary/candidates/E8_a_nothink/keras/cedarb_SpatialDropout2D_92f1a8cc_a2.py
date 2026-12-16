import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not (0.0 <= rate <= 1.0):
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)