import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/088b23b2e4aec1e1747b92f352623416638e376d.p', 'rb'))
if 'rate' in data:
    data['rate'] = float(np.clip(float(data['rate']), 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout1D(**data)