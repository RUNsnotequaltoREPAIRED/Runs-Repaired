import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ThresholdedReLU/0b4c77544058df9ac19b74cd6f26bd409638ab4b.p', 'rb'))
data.pop('theta', None)
# theta removed: negative threshold value not allowed by ThresholdedReLU; layer uses default theta=1.0
tensorflow.keras.layers.ThresholdedReLU(**data)