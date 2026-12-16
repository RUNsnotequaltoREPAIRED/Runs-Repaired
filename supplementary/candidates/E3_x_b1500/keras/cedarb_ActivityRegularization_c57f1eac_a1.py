import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
if data.get('l1') is not None:
    data['l1'] = max(0.0, float(data['l1']))
if data.get('l2') is not None:
    data['l2'] = max(0.0, float(data['l2']))
tensorflow.keras.layers.ActivityRegularization(**data)