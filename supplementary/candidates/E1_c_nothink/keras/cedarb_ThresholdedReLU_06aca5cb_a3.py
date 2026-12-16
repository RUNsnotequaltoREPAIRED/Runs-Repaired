import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/06aca5cb179dd8d777bb156bb769cc5a72da6d0d.p', 'rb'))
# theta removed: original negative theta value was invalid; default theta=0 changes the activation threshold from the invalid value to 0.
data.pop('theta', None)
tensorflow.keras.layers.ThresholdedReLU(**data)