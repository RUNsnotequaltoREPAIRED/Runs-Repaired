import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.Dropout(**data)