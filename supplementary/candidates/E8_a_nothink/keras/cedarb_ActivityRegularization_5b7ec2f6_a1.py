import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None}
if 'l1' in data and isinstance(data['l1'], (int, float)) and data['l1'] < 0:
    data['l1'] = 0.0
if 'l2' in data and isinstance(data['l2'], (int, float)) and data['l2'] < 0:
    data['l2'] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)