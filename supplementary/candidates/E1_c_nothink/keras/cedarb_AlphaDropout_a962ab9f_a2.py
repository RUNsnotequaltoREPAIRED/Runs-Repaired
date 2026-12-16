import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a962ab9f4e0b56ee6c76376186d950dcdc0aad21.p', 'rb'))
# Removed invalid `seed` argument: it contained a non-integer array, so dropout layer now uses nondeterministic seeding.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)