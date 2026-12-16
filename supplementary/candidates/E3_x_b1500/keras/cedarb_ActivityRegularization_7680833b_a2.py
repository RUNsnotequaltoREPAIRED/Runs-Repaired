import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))
if 'l1' in data and data['l1'] is not None:
    data['l1'] = max(0.0, float(data['l1']))
if 'l2' in data and data['l2'] is not None:
    data['l2'] = max(0.0, float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)