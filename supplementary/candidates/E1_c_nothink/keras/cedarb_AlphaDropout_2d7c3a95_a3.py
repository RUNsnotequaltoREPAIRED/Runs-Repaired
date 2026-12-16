import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2d7c3a95fb2ee5c05b2693b1aef88a5133a8ba1f.p', 'rb'))
# noise_shape removed: it overrides the broadcast layout of the dropout mask across feature dimensions; downstream code assuming per-element dropout must be updated.
if 'noise_shape' in data:
    del data['noise_shape']
tensorflow.keras.layers.AlphaDropout(**data)