import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/f0af127715bc158611d45bd800e7dea3b13d7303.p', 'rb'))
if 'seed' in data and data['seed'] is not None:
    data['seed'] = int(data['seed']) % (2**31)
tensorflow.keras.layers.AlphaDropout(**data)