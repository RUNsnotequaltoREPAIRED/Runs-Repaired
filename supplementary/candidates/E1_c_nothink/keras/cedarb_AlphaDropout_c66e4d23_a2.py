import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/c66e4d23d6b6b3f5bd2c6e4b4ad1ae79c9a206b0.p', 'rb'))
# `seed` was removed: AlphaDropout received a non-integer array-like seed; layer will now use nondeterministic/random seed behavior.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)