import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/63a07e895d063cf5bd9310eb9e0a566bb03d1d95.p', 'rb'))
data.pop('time_major', None)  # R-arg: kwarg removed in K3; False == K3 default (batch-major), semantics preserved
tensorflow.keras.layers.GRU(**data)
