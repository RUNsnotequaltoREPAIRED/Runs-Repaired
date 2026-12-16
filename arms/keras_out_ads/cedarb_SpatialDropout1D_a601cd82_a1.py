import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))

if not isinstance(data, dict):
    data = {}

rate = data.get('rate', 0.5)
if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not (0 <= rate < 1):
    rate = 0.5
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)