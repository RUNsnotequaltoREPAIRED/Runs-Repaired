import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))
data = {k: v for k, v in data.items() if k in ('l1', 'l2')}
if 'l1' in data and data['l1'] is not None and (not isinstance(data['l1'], (int, float)) or data['l1'] < 0):
    data['l1'] = 0.0
if 'l2' in data and data['l2'] is not None and (not isinstance(data['l2'], (int, float)) or data['l2'] < 0):
    data['l2'] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)