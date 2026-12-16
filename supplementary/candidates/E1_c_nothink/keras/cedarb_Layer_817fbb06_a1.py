import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/817fbb06937116de9f676f39620ebe2c6f878ffe.p', 'rb'))

# Removed the unrecognized string-valued argument: it is not a valid Layer kwarg
# (it does not affect runtime layout semantics such as time_major).
import inspect
valid_keys = set(inspect.signature(tensorflow.keras.layers.Layer.__init__).parameters)
for key in list(data.keys()):
    if key not in valid_keys:
        del data[key]

tensorflow.keras.layers.Layer(**data)