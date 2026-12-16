import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a69f8ff566ee46c556d8a790dc86539f92be28bb.p', 'rb'))

valid_keys = {'rate', 'seed', 'name', 'trainable', 'dtype'}
filtered = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AlphaDropout(**filtered)