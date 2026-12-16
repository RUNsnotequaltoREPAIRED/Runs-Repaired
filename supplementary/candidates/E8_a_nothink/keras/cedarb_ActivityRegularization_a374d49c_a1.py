import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))
if 'l2' in data and data['l2'] is not None and data['l2'] < 0:
    data['l2'] = abs(float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)