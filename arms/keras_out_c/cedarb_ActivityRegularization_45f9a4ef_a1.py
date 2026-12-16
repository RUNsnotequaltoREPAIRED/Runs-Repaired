import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))
# Removed invalid negative 'l2' from data; the layer now uses the default l2=0.0, meaning no L2 activity penalty is applied downstream.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)