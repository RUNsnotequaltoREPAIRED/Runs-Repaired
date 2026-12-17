import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ee360a924a8cb3dd6c3eae1dd1c28de8d594f18b.p', 'rb'))
# Removed `dynamic`: it toggled dynamic-graph execution semantics (not layout); layer now relies on default eager/tf.function behavior.
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)