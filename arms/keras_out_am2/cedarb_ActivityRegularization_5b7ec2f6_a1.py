import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))
if 'l1' in data and data['l1'] is not None:
    data['l1'] = abs(data['l1'])
if 'l2' in data and data['l2'] is not None:
    data['l2'] = abs(data['l2'])
tensorflow.keras.layers.ActivityRegularization(**data)