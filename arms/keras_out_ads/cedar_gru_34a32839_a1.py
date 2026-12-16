import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/34a328391fa6146dbad45866859bef388185bca4.p', 'rb'))

if isinstance(data, dict):
    data.pop('time_major', None)

tensorflow.keras.layers.GRU(**data)