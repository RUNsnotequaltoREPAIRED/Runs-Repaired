import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))
# Removed invalid negative `cropping` argument; layer falls back to default cropping=(1, 1)
data.pop('cropping', None)
tensorflow.keras.layers.Cropping1D(**data)