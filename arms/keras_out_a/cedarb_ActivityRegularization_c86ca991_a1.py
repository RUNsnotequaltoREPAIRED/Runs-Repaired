import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))
if 'l1' in data and data['l1'] is not None and float(data['l1']) < 0:
    data['l1'] = 0.0
if 'l2' in data and data['l2'] is not None and float(data['l2']) < 0:
    data['l2'] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)