import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
# Removed invalid argument rate=[]; the layer now falls back to its default rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)