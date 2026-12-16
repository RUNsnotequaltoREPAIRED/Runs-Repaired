import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))
if 'l1' in data and data['l1'] is not None:
    data['l1'] = max(0.0, float(data['l1']))
if 'l2' in data and data['l2'] is not None:
    data['l2'] = max(0.0, float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)