import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b7e5de765231679a1a630732ecffd7b1942bfaef.p', 'rb'))
if 'seed' in data and not isinstance(data['seed'], (int, np.integer, type(None))):
    data['seed'] = None
tensorflow.keras.layers.AlphaDropout(**data)