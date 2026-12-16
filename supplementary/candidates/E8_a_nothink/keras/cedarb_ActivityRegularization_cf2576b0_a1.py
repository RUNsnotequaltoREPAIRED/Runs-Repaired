import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))

if 'l2' in data and data['l2'] is not None and data['l2'] < 0:
    data['l2'] = abs(data['l2'])
if 'l1' in data and data['l1'] is not None and data['l1'] < 0:
    data['l1'] = abs(data['l1'])

tensorflow.keras.layers.ActivityRegularization(**data)