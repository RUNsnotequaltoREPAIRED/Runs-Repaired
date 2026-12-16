import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/f0357ab53f864f1f6a4a806e94651d6b59f86734.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.UpSampling2D(**data)