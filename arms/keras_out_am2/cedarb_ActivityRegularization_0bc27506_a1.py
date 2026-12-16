import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))
if 'l1' in data:
    data['l1'] = max(0.0, float(data['l1']))
if 'l2' in data:
    data['l2'] = max(0.0, float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)