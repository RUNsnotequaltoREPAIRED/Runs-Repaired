import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/a082adccf2f19e3f4ba362404e3bdf7a792bcff9.p', 'rb'))
# `name` removed: invalid value contained '/' and non-string-safe characters; layer will use auto-generated naming instead
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)