import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))
data = {k: (float(np.asarray(v).ravel()[0]) if k == 'rate' else v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)