import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2d7c3a95fb2ee5c05b2693b1aef88a5133a8ba1f.p', 'rb'))
valid_keys = {'rate', 'noise_shape', 'seed'}
filtered_data = {k: v for k, v in data.items() if k in valid_keys}
tensorflow.keras.layers.AlphaDropout(**filtered_data)