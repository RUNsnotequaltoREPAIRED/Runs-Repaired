import pickle
import numpy as np
import tensorflow

path = ('tools/cedar_corpus/generated_input/args/'
        'tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/'
        '24d72ba43727b10e0c0150524285cbaebc4cfb8d.p')
data = pickle.load(open(path, 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)