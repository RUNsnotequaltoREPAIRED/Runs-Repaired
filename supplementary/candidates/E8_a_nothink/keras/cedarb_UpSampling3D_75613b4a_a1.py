import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))
data = {k: (tuple(int(v) for v in v) if k == 'size' and not isinstance(v, int) else int(v) if k == 'size' else v) for k, v in data.items()}
tensorflow.keras.layers.UpSampling3D(**data)