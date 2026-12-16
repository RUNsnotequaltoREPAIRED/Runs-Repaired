import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/93b653d8f4510150165c9bd2dcdc1d3df334e711.p', 'rb'))
if 'time_major' in data:
    data = dict(data)
    data.pop('time_major')
tensorflow.keras.layers.GRU(**data)