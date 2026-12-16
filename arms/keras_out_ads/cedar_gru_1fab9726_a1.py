import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/1fab97266d2857c59acb37a8ddf9efde36cafa3f.p', 'rb'))
if isinstance(data, dict) and 'time_major' in data:
    data = dict(data)
    data.pop('time_major')
tensorflow.keras.layers.GRU(**data)