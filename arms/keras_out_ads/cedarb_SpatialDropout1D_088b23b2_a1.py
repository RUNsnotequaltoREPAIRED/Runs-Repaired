import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/088b23b2e4aec1e1747b92f352623416638e376d.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if not isinstance(rate, (int, float)) or not (0.0 <= float(rate) <= 1.0):
        data['rate'] = float(np.clip(abs(float(rate)) % 1.0, 0.0, 1.0))

tensorflow.keras.layers.SpatialDropout1D(**data)