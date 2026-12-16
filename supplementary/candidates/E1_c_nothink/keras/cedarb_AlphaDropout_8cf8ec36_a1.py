import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/8cf8ec36add1a5d7eb5f60a671f9330cc41859c1.p', 'rb'))
# NOTE: 'training' argument removed; AlphaDropout infers training mode at call time, so any runtime layout behavior previously forced by it is now determined by the call context instead.
data.pop('training', None)
tensorflow.keras.layers.AlphaDropout(**data)