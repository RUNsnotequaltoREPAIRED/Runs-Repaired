import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/817fbb06937116de9f676f39620ebe2c6f878ffe.p', 'rb'))
# Removed 'batch_size' argument: it changed batch layout semantics for downstream users
tensorflow.keras.layers.Layer(**{k: v for k, v in data.items() if k != 'batch_size'})