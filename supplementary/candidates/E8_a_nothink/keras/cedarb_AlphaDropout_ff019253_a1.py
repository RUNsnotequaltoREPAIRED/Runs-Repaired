import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ff0192533cc6dd005bde4ff8453a2a7f58387384.p', 'rb'))

valid_kwargs = {'rate', 'seed', 'name', 'trainable', 'dtype'}
filtered = {k: v for k, v in data.items() if k in valid_kwargs}
tensorflow.keras.layers.AlphaDropout(**filtered)