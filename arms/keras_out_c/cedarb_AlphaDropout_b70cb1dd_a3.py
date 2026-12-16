import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))
# Removed `seed` (an invalid array value); this affects only random reproducibility, not layer layout semantics.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)