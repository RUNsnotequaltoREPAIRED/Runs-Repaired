import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))
data.pop('threshold', None)
# NOTE: 'threshold' removed; array threshold is unsupported, ReLU uses default scalar threshold=0.0
tensorflow.keras.layers.ReLU(**data)