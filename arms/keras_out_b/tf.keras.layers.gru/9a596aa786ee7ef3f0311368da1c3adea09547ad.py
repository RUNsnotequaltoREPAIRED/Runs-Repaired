import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/9a596aa786ee7ef3f0311368da1c3adea09547ad.p', 'rb'))
data.pop('time_major', None)  # R-arg: kwarg removed in K3; False == K3 default (batch-major), semantics preserved
tensorflow.keras.layers.GRU(**data)
