import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))
# Removed invalid `size`; default upsampling factor (2, 2) applies to output spatial layout.
data.pop('size', None)
tensorflow.keras.layers.UpSampling2D(**data)