import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/088b23b2e4aec1e1747b92f352623416638e376d.p', 'rb'))
if 'rate' in data:
    data['rate'] = max(0.0, min(1.0, float(data['rate'])))
tensorflow.keras.layers.SpatialDropout1D(**data)