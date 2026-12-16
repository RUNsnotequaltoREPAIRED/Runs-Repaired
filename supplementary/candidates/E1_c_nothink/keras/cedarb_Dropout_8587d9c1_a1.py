import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))
# rate was removed: it was passed as an array, causing ambiguous truth-value evaluation in rate validation
tensorflow.keras.layers.Dropout(**data)