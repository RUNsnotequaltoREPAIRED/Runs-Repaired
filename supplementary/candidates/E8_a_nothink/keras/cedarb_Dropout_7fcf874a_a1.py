import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))
data = {k: (float(v) if k == 'rate' and not np.isscalar(v) and len(np.asarray(v).shape) == 0 else (0.5 if k == 'rate' and isinstance(v, (list, tuple, np.ndarray)) and len(v) == 0 else v)) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)