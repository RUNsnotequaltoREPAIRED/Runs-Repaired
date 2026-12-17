import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))
if 'l1' in data:
    del data['l1']
tf.keras.layers.ActivityRegularization(**data)