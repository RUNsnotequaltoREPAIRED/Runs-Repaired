import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))
if 'rate' in data:
    if not isinstance(data['rate'], (int, float)) or isinstance(data['rate'], bool):
        data['rate'] = 0.5
    elif data['rate'] < 0 or data['rate'] >= 1:
        data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)