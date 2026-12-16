import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/c818f7043b99e090cc8497d68db8dd142de32ee3.p', 'rb'))
data.pop('time_major', None)  # R-arg: kwarg removed in K3; False == K3 default (batch-major), semantics preserved
tensorflow.keras.layers.LSTM(**data)
