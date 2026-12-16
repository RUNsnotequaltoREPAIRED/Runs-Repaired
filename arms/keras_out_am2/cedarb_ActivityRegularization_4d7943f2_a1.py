import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))
if 'l1' in data and isinstance(data['l1'], (int, float)):
    data['l1'] = max(0.0, float(data['l1']))
if 'l2' in data and isinstance(data['l2'], (int, float)):
    data['l2'] = max(0.0, float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)