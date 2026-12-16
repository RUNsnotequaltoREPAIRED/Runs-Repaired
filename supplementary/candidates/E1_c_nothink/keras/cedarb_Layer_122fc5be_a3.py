import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/122fc5bec36db4ba8fd1eb70c527097cba7c4740.p', 'rb'))
# Removed unexpected keyword argument (string 'name'-like); downstream users relying on custom layer naming should note the default name is now used.
tensorflow.keras.layers.Layer(**data)