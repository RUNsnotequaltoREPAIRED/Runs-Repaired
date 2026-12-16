import pickle
import numpy
as np
import tensorflow
# Removing argument 'seed' altered dropout seeding behavior; downstream users must not assume a fixed dropout pattern.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)