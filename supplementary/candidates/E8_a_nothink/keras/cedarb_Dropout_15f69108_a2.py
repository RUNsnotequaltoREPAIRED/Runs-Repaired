import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))
if 'rate' in data and (not isinstance(data['rate'], (int, float)) or isinstance(data['rate'], bool) or data['rate'] < 0 or data['rate'] > 1):
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)