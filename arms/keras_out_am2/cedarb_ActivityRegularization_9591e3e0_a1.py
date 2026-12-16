import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))
if 'l1' in data and isinstance(data['l1'], (int, float)) and data['l1'] < 0:
    data['l1'] = abs(data['l1'])
if 'l2' in data and isinstance(data['l2'], (int, float)) and data['l2'] < 0:
    data['l2'] = abs(data['l2'])
tensorflow.keras.layers.ActivityRegularization(**data)