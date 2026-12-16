import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a962ab9f4e0b56ee6c76376186d950dcdc0aad21.p', 'rb'))
# Note: `seed` was removed; any downstream code relying on a fixed random seed sequence will no longer be reproducible.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)