import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))
if 'l1' in data and data['l1'] is not None and data['l1'] < 0:
    data['l1'] = abs(float(data['l1']))
if 'l2' in data and data['l2'] is not None and data['l2'] < 0:
    data['l2'] = abs(float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)