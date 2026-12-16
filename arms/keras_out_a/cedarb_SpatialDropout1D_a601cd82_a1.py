import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))
rate = data.get('rate')
if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not (0.0 <= float(rate) <= 1.0):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)