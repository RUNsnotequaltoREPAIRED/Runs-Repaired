import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))
# l2 was removed because its negative value is invalid (must be non-negative); no layout semantics are affected.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)