import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a69f8ff566ee46c556d8a790dc86539f92be28bb.p', 'rb'))
# noise_shape removed: AlphaDropout does not support noise_shape; dropout noise applies uniformly across all input dimensions.
data.pop('noise_shape', None)
tensorflow.keras.layers.AlphaDropout(**data)