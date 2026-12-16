import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e57b97729b45490a72886f4000637dbef0e936b9.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or not (0 <= data['rate'] < 1)):
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)