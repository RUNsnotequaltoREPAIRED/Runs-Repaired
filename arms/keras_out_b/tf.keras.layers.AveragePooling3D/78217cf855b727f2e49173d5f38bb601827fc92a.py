import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/78217cf855b727f2e49173d5f38bb601827fc92a.p', 'rb'))
data.setdefault('pool_size', (2, 2, 2))  # R-default: K2.3 default, required in K3
tensorflow.keras.layers.AveragePooling3D(**data)
