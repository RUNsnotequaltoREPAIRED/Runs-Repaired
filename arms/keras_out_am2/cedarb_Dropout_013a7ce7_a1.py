import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or isinstance(data['rate'], bool)):
    data['rate'] = 0.5
elif 'rate' in data and (data['rate'] < 0 or data['rate'] >= 1):
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)