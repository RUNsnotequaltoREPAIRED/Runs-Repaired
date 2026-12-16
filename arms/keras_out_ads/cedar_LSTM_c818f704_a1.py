import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/c818f7043b99e090cc8497d68db8dd142de32ee3.p', 'rb'))
if isinstance(data, dict):
    data = {k: v for k, v in data.items() if k != 'time_major'}
tensorflow.keras.layers.LSTM(**data)