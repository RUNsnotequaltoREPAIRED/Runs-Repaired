import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee360a924a8cb3dd6c3eae1dd1c28de8d594f18b.p', 'rb'))
# Removed 'dynamic': False; downstream users should note the layer now uses default execution mode rather than explicitly static graph execution
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)