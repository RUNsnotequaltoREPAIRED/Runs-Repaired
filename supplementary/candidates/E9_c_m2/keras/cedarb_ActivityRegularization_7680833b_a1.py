import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)