import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
data.pop('rate', None)  # removed invalid rate=[]; Dropout falls back to its default rate
tensorflow.keras.layers.Dropout(**data)