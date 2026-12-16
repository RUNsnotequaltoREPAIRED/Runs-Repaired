import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))
# removed invalid negative_slope (negative value rejected by LeakyReLU); layer falls back to default slope, no layout semantics affected
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)