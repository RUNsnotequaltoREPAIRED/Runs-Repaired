import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/ba1ec64571103d4146888aae8da37fe5c8ff6932.p', 'rb'))
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)