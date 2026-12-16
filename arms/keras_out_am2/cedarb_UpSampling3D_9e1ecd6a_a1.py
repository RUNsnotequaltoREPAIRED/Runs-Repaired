import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9e1ecd6a56bcc4f17aa29d31f505275cca12ad98.p', 'rb'))
if 'size' in data:
    data['size'] = tuple(max(1, int(abs(v))) for v in data['size'])
tensorflow.keras.layers.UpSampling3D(**data)