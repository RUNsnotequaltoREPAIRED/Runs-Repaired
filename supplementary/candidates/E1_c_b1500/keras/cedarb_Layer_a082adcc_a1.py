import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/a082adccf2f19e3f4ba362404e3bdf7a792bcff9.p', 'rb'))
# Removed invalid `name` argument (contained '/' character, which Keras forbids in layer names); layer will use an auto-generated name
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)