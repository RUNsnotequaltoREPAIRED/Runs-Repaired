import pickle
import numpy as np
import tensorflow

path = ('./tools/cedar_corpus/generated_input/'
        'args/tensorflow/2.1.0/tf.keras.layers.Dropout/'
        '15f6910860fdf59aaa210b0d24d1f579b8202a32.p')
data = pickle.load(open(path, 'rb'))
tensorflow.keras.layers.Dropout(**data)