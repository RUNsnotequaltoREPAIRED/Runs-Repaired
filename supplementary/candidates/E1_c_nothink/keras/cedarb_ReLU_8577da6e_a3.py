import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))
# Removed 'threshold' argument: an array threshold caused an ambiguous truth value in ReLU's internal check; default scalar threshold=0.0 is used instead.
if 'threshold' in data:
    del data['threshold']
tensorflow.keras.layers.ReLU(**data)