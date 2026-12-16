import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (float, int)) or data['rate'] < 0 or data['rate'] >= 1):
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)