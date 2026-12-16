import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/69e52655bd026325b1cb01c004dfbd6cf0b5c400.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (float, int)) or not (0 <= data['rate'] <= 1)):
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)